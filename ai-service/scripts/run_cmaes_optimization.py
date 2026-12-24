#!/usr/bin/env python
"""CMA-ES optimization for HeuristicAI weights.

This script uses CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
to optimize heuristic weights through competitive self-play. The fitness
function evaluates candidate weights by playing games against a baseline
and measuring win rate, reusing the same `evaluate_fitness(...)` harness
that is also called from `run_genetic_heuristic_search.py`.

Usage examples
--------------

From the ``ai-service`` root::

    # Basic run with default hyperparameters
    python scripts/run_cmaes_optimization.py \
        --generations 50 \
        --population-size 20 \
        --games-per-eval 10 \
        --output logs/cmaes/optimized_weights.json

    # Quick test run
    python scripts/run_cmaes_optimization.py \
        --generations 3 \
        --population-size 4 \
        --games-per-eval 2 \
        --output logs/cmaes/test_weights.json

    # With custom baseline weights file
    python scripts/run_cmaes_optimization.py \
        --generations 50 \
        --population-size 20 \
        --games-per-eval 10 \
        --baseline logs/cmaes/previous_best.json \
        --output logs/cmaes/optimized_weights.json

    # Using multi-start evaluation from a state pool
    python scripts/run_cmaes_optimization.py \
        --generations 4 \
        --population-size 16 \
        --games-per-eval 32 \
        --board square8 \
        --eval-mode multi-start \
        --state-pool-id v1 \
        --output logs/cmaes/optimized_weights.multistart.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, cast

import numpy as np

# Allow imports from app/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import cma
except ImportError:  # pragma: no cover - handled via CLI guard
    # For library consumers (tests, helper scripts) we keep the module
    # importable even when `cma` is not installed, since core helpers like
    # `evaluate_fitness` and `evaluate_fitness_over_boards` do not depend on
    # the CMA-ES library. The CLI entrypoint will perform a runtime check and
    # emit a clear error message if CMA-ES is actually required.
    cma = None  # type: ignore[assignment]

from app.ai.heuristic_ai import HeuristicAI  # type: ignore
from app.ai.heuristic_weights import (  # type: ignore
    BASE_V1_BALANCED_WEIGHTS,
    HEURISTIC_WEIGHT_KEYS,
    HeuristicWeights,
)
from app.db import (
    GameReplayDB,
    ParityValidationError,
)
from app.db.unified_recording import (
    get_or_create_db,
    record_completed_game_with_parity_check,
    should_record_games,
)
from app.models import (  # type: ignore
    AIConfig,
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    TimeControl,
)
from app.rules.core import BOARD_CONFIGS, infer_total_rings_in_play  # type: ignore
from app.rules.default_engine import (  # type: ignore
    DefaultRulesEngine,
)
from app.training.env import (  # type: ignore
    TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD,
)
from app.training.eval_pools import (  # type: ignore
    load_state_pool,
)
from app.utils.progress_reporter import (
    OptimizationProgressReporter,
    ProgressReporter,
)

# GPU evaluation imports (optional - only needed for --gpu mode)
try:
    import torch

    from app.ai.gpu_batch import clear_gpu_memory, get_device
    from app.ai.gpu_parallel_games import ParallelGameRunner
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    torch = None  # type: ignore

# Distributed evaluation imports (optional - only needed for --distributed mode)
try:
    from app.config.cluster_auth import require_cluster_auth_token
    from app.distributed.client import (
        DistributedEvaluator,
        QueueDistributedEvaluator,
    )
    from app.distributed.discovery import (
        discover_workers,
        filter_healthy_workers,
        parse_manual_workers,
        wait_for_workers,
    )
    from app.distributed.game_collector import write_games_to_db
    from app.distributed.hosts import (
        HostConfig,
        load_remote_hosts,
    )

    DISTRIBUTED_AVAILABLE = True
except ImportError:
    DISTRIBUTED_AVAILABLE = False

# Model registry integration (optional - for tracking CMA-ES runs)
try:
    from app.training.cmaes_registry_integration import register_cmaes_result
    REGISTRY_AVAILABLE = True
except ImportError:
    REGISTRY_AVAILABLE = False
    register_cmaes_result = None  # type: ignore

# Deployment modes for host selection
VALID_MODES = ["local", "lan", "aws", "hybrid"]


def get_hosts_for_mode(mode: str, hosts_config: dict[str, HostConfig]) -> list[str]:
    """Get list of host names based on deployment mode.

    Args:
        mode: Deployment mode ('local', 'lan', 'aws', 'hybrid')
        hosts_config: Dict of host name to HostConfig from load_remote_hosts()

    Returns:
        List of host names to use for this mode
    """
    if mode == "local":
        return []

    lan_hosts: list[str] = []
    aws_hosts: list[str] = []

    for name, host in hosts_config.items():
        # Classify host as AWS or LAN based on config hints
        is_aws = (
            host.ssh_user == "ubuntu"
            or (host.work_directory and "/home/" in host.work_directory)
            or "aws" in name.lower()
        )
        if is_aws:
            aws_hosts.append(name)
        else:
            lan_hosts.append(name)

    if mode == "lan":
        return lan_hosts
    elif mode == "aws":
        return aws_hosts
    elif mode == "hybrid":
        return lan_hosts + aws_hosts
    return []


def get_worker_urls_from_hosts(host_names: list[str]) -> list[str]:
    """Get worker HTTP URLs for the specified hosts.

    Args:
        host_names: List of host names from config

    Returns:
        List of worker HTTP URLs (e.g., 'http://192.168.1.10:8765')
    """
    if not DISTRIBUTED_AVAILABLE:
        return []

    hosts_config = load_remote_hosts()
    urls = []
    for name in host_names:
        if name in hosts_config:
            urls.append(hosts_config[name].http_worker_url)
    return urls


QUEUE_DISTRIBUTED_AVAILABLE = DISTRIBUTED_AVAILABLE


FitnessDebugCallback = Callable[
    [HeuristicWeights, HeuristicWeights, BoardType, dict[str, Any]],
    None,
]


# Canonical order of weight keys for flattening/unflattening.
# This list is kept in lockstep with HEURISTIC_WEIGHT_KEYS defined in
# app.ai.heuristic_weights so that all optimisation tooling shares a single
# source of truth for the weight vector layout.
WEIGHT_KEYS: list[str] = list(HEURISTIC_WEIGHT_KEYS)

# Map CLI board names to BoardType enums for evaluation wiring.
# Use the central mapping from scripts.lib.cli
from scripts.lib.cli import BOARD_TYPE_MAP

# Backward-compatible alias for scripts that import BOARD_NAME_TO_TYPE from here
BOARD_NAME_TO_TYPE = BOARD_TYPE_MAP

# Lightweight diagnostic counter for pie-rule usage during a single
# evaluate_fitness() run. This is reset at the start of each evaluation
# and incremented whenever either AI selects a SWAP_SIDES move.
SWAP_SIDES_MOVE_COUNTER: int = 0


def weights_to_array(weights: HeuristicWeights) -> np.ndarray:
    """Flatten HeuristicWeights dict to a 1D numpy array.

    Parameters
    ----------
    weights:
        Dictionary of weight name -> value.

    Returns
    -------
    np.ndarray
        1D array of weight values in canonical order (WEIGHT_KEYS).
    """
    return np.array([weights[key] for key in WEIGHT_KEYS], dtype=np.float64)


def array_to_weights(arr: np.ndarray) -> HeuristicWeights:
    """Reconstruct HeuristicWeights dict from a 1D numpy array.

    Parameters
    ----------
    arr:
        1D array of weight values in canonical order (WEIGHT_KEYS).

    Returns
    -------
    HeuristicWeights
        Dictionary mapping weight names to values.
    """
    return {key: float(arr[i]) for i, key in enumerate(WEIGHT_KEYS)}


def create_heuristic_ai_with_weights(
    player_number: int,
    weights: HeuristicWeights,
    *,
    difficulty: int = 5,
    randomness: float = 0.0,
    rng_seed: int | None = None,
    heuristic_eval_mode: str | None = None,
) -> HeuristicAI:
    """Create a HeuristicAI instance with custom weights applied.

    Parameters
    ----------
    player_number:
        Player number (1 or 2).
    weights:
        Custom weights to apply to the AI.
    difficulty:
        AI difficulty level.
    randomness:
        Randomness parameter used for move selection (e.g. tie-breaking).
    rng_seed:
        Optional deterministic RNG seed for this AI instance.
    heuristic_eval_mode:
        Optional evaluation mode forwarded to HeuristicAI via
        ``AIConfig.heuristic_eval_mode``. Training harnesses use this to
        select between ``"full"`` and ``"light"`` heuristic evaluation
        based on board type.

    Returns
    -------
    HeuristicAI
        AI instance with the specified weights.
    """
    ai = HeuristicAI(
        player_number,
        AIConfig(
            difficulty=difficulty,
            think_time=0,
            randomness=randomness,
            rngSeed=rng_seed,
            heuristic_profile_id=None,
            heuristic_eval_mode=heuristic_eval_mode,
        ),
    )
    # Override weights on the instance
    for name, value in weights.items():
        setattr(ai, name, value)
    return ai


def create_game_state(
    board_type: BoardType = BoardType.SQUARE8,
) -> GameState:
    """Create an initial game state for self-play.

    Parameters
    ----------
    board_type:
        Type of board to use.

    Returns
    -------
    GameState
        Fresh game state ready for play.
    """
    config = BOARD_CONFIGS.get(board_type, BOARD_CONFIGS[BoardType.SQUARE8])
    size = config.size
    rings_per_player = config.rings_per_player

    now = datetime.now()

    board = BoardState(
        type=board_type,
        size=size,
        stacks={},
        markers={},
        collapsedSpaces={},
        eliminatedRings={},
    )

    players = [
        Player(
            id=f"player{i}",
            username=f"AI {i}",
            type="ai",
            playerNumber=i,
            isReady=True,
            timeRemaining=600000,
            aiDifficulty=5,
            ringsInHand=rings_per_player,
            eliminatedRings=0,
            territorySpaces=0,
        )
        for i in [1, 2]
    ]

    return GameState(
        id="cmaes-optimization",
        boardType=board_type,
        rngSeed=None,
        board=board,
        players=players,
        currentPhase=GamePhase.RING_PLACEMENT,
        currentPlayer=1,
        moveHistory=[],
        timeControl=TimeControl(initialTime=600, increment=5, type="standard"),
        gameStatus=GameStatus.ACTIVE,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=2,
        totalRingsInPlay=infer_total_rings_in_play(players, board),
        totalRingsEliminated=0,
        victoryThreshold=18,  # RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold=33,  # >50% of 64 spaces
        chainCaptureState=None,
        mustMoveFromStackKey=None,
        zobristHash=None,
        lpsRoundIndex=0,
        lpsExclusivePlayerForCompletedRound=None,
    )


def play_single_game_from_state(
    initial_state: GameState,
    candidate_weights: HeuristicWeights,
    opponent_weights: HeuristicWeights,
    candidate_plays_first: bool,
    max_moves: int = 10000,
    *,
    randomness: float = 0.0,
    rng_seed_base: int | None = None,
    heuristic_eval_mode: str | None = None,
    per_move_callback: Callable[[int], None] | None = None,
    game_db: GameReplayDB | None = None,
    game_metadata: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Play a single game from a provided initial :class:`GameState`.

    This helper is shared by both the classic initial-position evaluation
    path and the multi-start evaluation path. It is deliberately free of any
    opponent-scheduling or state-pool concerns so that callers remain in
    control of those policies.
    """
    global SWAP_SIDES_MOVE_COUNTER
    # Derive per-player RNG seeds in a deterministic but side-independent way.
    use_randomness = randomness > 0.0
    if use_randomness and rng_seed_base is not None:
        candidate_seed: int | None = rng_seed_base
        opponent_seed: int | None = rng_seed_base + 1
    else:
        candidate_seed = None
        opponent_seed = None

    if candidate_plays_first:
        candidate_player = 1
        opponent_player = 2
    else:
        candidate_player = 2
        opponent_player = 1

    candidate_ai = create_heuristic_ai_with_weights(
        candidate_player,
        candidate_weights,
        randomness=randomness if use_randomness else 0.0,
        rng_seed=candidate_seed,
        heuristic_eval_mode=heuristic_eval_mode,
    )
    opponent_ai = create_heuristic_ai_with_weights(
        opponent_player,
        opponent_weights,
        randomness=randomness if use_randomness else 0.0,
        rng_seed=opponent_seed,
        heuristic_eval_mode=heuristic_eval_mode,
    )

    game_state = initial_state
    rules_engine = DefaultRulesEngine()
    move_count = 0
    moves_played: list[Move] = []  # Collect moves for recording

    while game_state.game_status == GameStatus.ACTIVE and move_count < max_moves:
        current_player = game_state.current_player
        current_ai = candidate_ai if current_player == candidate_player else opponent_ai
        current_ai.player_number = current_player

        move = current_ai.select_move(game_state)
        if not move:
            # No valid moves - opponent wins
            game_state.game_status = GameStatus.COMPLETED
            game_state.winner = 2 if current_player == 1 else 1
            break

        if move.type == MoveType.SWAP_SIDES:
            SWAP_SIDES_MOVE_COUNTER += 1

        moves_played.append(move)  # Track move for recording
        game_state = rules_engine.apply_move(game_state, move)
        move_count += 1

        # Optional per-move callback for fine-grained progress reporting.
        if per_move_callback is not None:
            per_move_callback(move_count)

    # Record game to database if enabled
    if game_db is not None:
        try:
            record_completed_game_with_parity_check(
                db=game_db,
                initial_state=initial_state,
                final_state=game_state,
                moves=moves_played,
                metadata=game_metadata,
            )
        except ParityValidationError as pve:
            # Parity error is critical - re-raise to halt optimization
            print(
                f"[PARITY ERROR] Game diverged from TS at k={pve.divergence.move_index}:\n"
                f"  Bundle: {pve.divergence.bundle_path or 'N/A'}",
                file=sys.stderr,
            )
            raise
        except Exception as e:
            # Log but don't fail the evaluation if recording fails
            print(f"WARNING: Failed to record game: {e}")

    if game_state.game_status != GameStatus.COMPLETED:
        # Draw due to move limit
        return (0, move_count)

    winner = game_state.winner
    if winner == candidate_player:
        return (1, move_count)
    elif winner is not None:
        return (-1, move_count)
    return (0, move_count)


def play_single_game(
    candidate_weights: HeuristicWeights,
    baseline_weights: HeuristicWeights,
    candidate_plays_first: bool,
    board_type: BoardType = BoardType.SQUARE8,
    max_moves: int = 2000,
    *,
    randomness: float = 0.0,
    rng_seed_base: int | None = None,
    heuristic_eval_mode: str | None = None,
    game_db: GameReplayDB | None = None,
    game_metadata: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Play a single game between candidate and baseline weights.

    This thin wrapper constructs a fresh initial state for the given board
    type and delegates to :func:`play_single_game_from_state`. It preserves
    the historical semantics used by the training harness.
    """
    initial_state = create_game_state(board_type)
    return play_single_game_from_state(
        initial_state=initial_state,
        candidate_weights=candidate_weights,
        opponent_weights=baseline_weights,
        candidate_plays_first=candidate_plays_first,
        max_moves=max_moves,
        randomness=randomness,
        rng_seed_base=rng_seed_base,
        heuristic_eval_mode=heuristic_eval_mode,
        game_db=game_db,
        game_metadata=game_metadata,
    )


def evaluate_fitness(
    candidate_weights: HeuristicWeights,
    baseline_weights: HeuristicWeights,
    games_per_eval: int,
    board_type: BoardType = BoardType.SQUARE8,
    verbose: bool = False,
    *,
    opponent_mode: str = "baseline-only",
    incumbent_weights: HeuristicWeights | None = None,
    max_moves: int = 2000,
    debug_hook: Callable[[dict[str, Any]], None] | None = None,
    eval_mode: str = "initial-only",
    state_pool_id: str | None = None,
    eval_randomness: float = 0.0,
    seed: int | None = None,
    debug_callback: FitnessDebugCallback | None = None,
    progress_reporter: ProgressReporter | None = None,
    game_db: GameReplayDB | None = None,
    recording_context: dict[str, Any] | None = None,
) -> float:
    """Evaluate fitness of candidate weights against one or more opponents.

    Fitness is computed as (wins + 0.5 * draws) / total_games.
    Higher values indicate stronger performance.

    Parameters
    ----------
    candidate_weights:
        Weights for the candidate AI.
    baseline_weights:
        Weights for the baseline AI (B0).
    games_per_eval:
        Total number of games to play per evaluation.
    board_type:
        Type of board to use.
    verbose:
        If True, print game results for debugging.
    opponent_mode:
        - "baseline-only": play all games against B0 (current baseline).
        - "baseline-plus-incumbent": split games between B0 and B1
          (current global best candidate), using an approximate 2:1 ratio
          (e.g. 80 vs B0, 40 vs B1 when games_per_eval=120).
    incumbent_weights:
        Weights for the incumbent opponent (B1). If None and
        opponent_mode == "baseline-plus-incumbent", falls back to B0.
    max_moves:
        Maximum moves per game before declaring a draw.
    eval_mode:
        - "initial-only": evaluate from the empty starting position only
          (historical behaviour; default).
        - "multi-start": evaluate from a fixed pool of mid-game states
          loaded via :mod:`app.training.eval_pools`.
    state_pool_id:
        Logical identifier for the evaluation state pool when using
        ``eval_mode='multi-start'``. If None, defaults to "v1".
    eval_randomness:
        Randomness parameter forwarded to HeuristicAI instances. ``0.0``
        keeps evaluation fully deterministic; small positive values enable
        controlled stochastic tie-breaking.
    seed:
        Optional base seed used to derive per-game RNG seeds when
        ``eval_randomness > 0.0``. When ``None``, a default base seed of 0
        is used.
    debug_hook:
        Optional legacy callback that receives a flat stats dict for this
        evaluation. It is called once per candidate after all games have
        been played. Kept for backward compatibility with existing
        diagnostics.
    debug_callback:
        Optional structured callback invoked once per candidate after
        evaluation. The callback receives:

        - ``candidate_weights``: the candidate weight dict passed in.
        - ``baseline_weights``: the baseline weight dict used for this run.
        - ``board_type``: the board used for evaluation.
        - ``stats``: a dict containing keys such as ``wins``, ``draws``,
          ``losses``, ``games``, ``games_per_eval``, ``fitness``,
          ``avg_moves``, and ``weight_l2_to_baseline``.

    Returns
    -------
    float
        Fitness score in [0, 1].
    """
    global SWAP_SIDES_MOVE_COUNTER

    if games_per_eval <= 0:
        return 0.0

    # Only track timing when progress reporting is enabled to avoid
    # overhead on hot evaluation paths.
    start_time: float | None = None
    if progress_reporter is not None:
        start_time = time.time()

    if eval_mode not in ("initial-only", "multi-start"):
        raise ValueError(f"Unknown eval_mode: {eval_mode!r}")

    # Board-dependent heuristic evaluation mode: Square8 uses the full
    # structural evaluator, while large boards default to the lightweight
    # heuristic mode for faster evaluation.
    heuristic_eval_mode = TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD.get(
        board_type,
        "full",
    )

    wins = 0
    draws = 0
    losses = 0
    total_moves = 0
    SWAP_SIDES_MOVE_COUNTER = 0

    # L2 distance between candidate and baseline weights in the canonical
    # HEURISTIC_WEIGHT_KEYS order. This is used purely for diagnostics and
    # does not affect optimisation behaviour.
    weight_l2 = 0.0
    try:
        candidate_vec = np.array(
            [float(candidate_weights[k]) for k in HEURISTIC_WEIGHT_KEYS],
            dtype=float,
        )
        baseline_vec = np.array(
            [float(baseline_weights[k]) for k in HEURISTIC_WEIGHT_KEYS],
            dtype=float,
        )
        weight_l2 = float(np.linalg.norm(candidate_vec - baseline_vec))
    except (KeyError, TypeError, ValueError):
        # In tests we sometimes use sentinel dicts with non-numeric values;
        # fall back to 0.0 rather than raising so that diagnostics remain
        # best-effort only.
        weight_l2 = 0.0

    # Build opponent schedule
    if opponent_mode == "baseline-only":
        opponents: list[HeuristicWeights] = [baseline_weights] * games_per_eval
    elif opponent_mode == "baseline-plus-incumbent":
        # Use incumbent if provided; otherwise fall back to baseline
        # for early generations.
        if incumbent_weights is None:
            incumbent_weights = baseline_weights

        # 2:1 split between baseline (B0) and incumbent (B1),
        # e.g. 80/40 for 120 games.
        games_vs_baseline = max(1, (2 * games_per_eval) // 3)
        if games_per_eval > 1:
            games_vs_baseline = min(games_vs_baseline, games_per_eval - 1)
        games_vs_incumbent = games_per_eval - games_vs_baseline

        opponents = [baseline_weights] * games_vs_baseline + [incumbent_weights] * games_vs_incumbent
    else:
        raise ValueError(f"Unknown opponent_mode: {opponent_mode!r}")

    pool_states: list[GameState] | None = None
    pool_id = state_pool_id or "v1"
    if eval_mode == "multi-start":
        pool_states = load_state_pool(
            board_type=board_type,
            pool_id=pool_id,
            max_states=games_per_eval,
        )
        if not pool_states:
            raise ValueError(f"State pool is empty for board_type={board_type}, " f"pool_id={pool_id}")

    # Randomness/seeding configuration: keep historical behaviour when
    # eval_randomness == 0.0 (no AI randomness and rng seeds unset), and use
    # a deterministic per-game seed schedule otherwise.
    use_randomness = eval_randomness > 0.0
    base_seed = 0 if seed is None else seed

    for i in range(games_per_eval):
        # Alternate who plays first for fairness across the overall schedule
        candidate_first = i % 2 == 0
        opponent_weights_for_game = opponents[i]
        game_seed = base_seed + i

        if eval_mode == "initial-only":
            # Build game metadata for recording
            game_record_metadata_init: dict[str, Any] | None = None
            if game_db is not None:
                game_record_metadata_init = {
                    "source": "cmaes",
                    "board_type": board_type.value,
                    "num_players": 2,
                    "game_index": i,
                    "eval_mode": eval_mode,
                }
                if recording_context:
                    game_record_metadata_init.update(recording_context)

            result, move_count = play_single_game(
                candidate_weights,
                opponent_weights_for_game,
                candidate_first,
                board_type,
                max_moves,
                randomness=eval_randomness if use_randomness else 0.0,
                rng_seed_base=game_seed if use_randomness else None,
                heuristic_eval_mode=heuristic_eval_mode,
                game_db=game_db,
                game_metadata=game_record_metadata_init,
            )
        else:
            assert pool_states is not None  # for type-checkers
            base_state = pool_states[i % len(pool_states)]
            initial_state = base_state.copy(deep=True)  # Pydantic v1

            move_progress_callback: Callable[[int], None] | None = None
            if progress_reporter is not None and start_time is not None:

                def _per_move_progress_callback(
                    _move_count: int,
                    *,
                    _game_index: int = i,
                    _progress: ProgressReporter = progress_reporter,
                    _start_time: float = start_time,
                ) -> None:
                    # Emit time-based progress during long games (e.g. 19x19),
                    # without changing the completed-games counter.
                    # Note: total_moves, wins, draws, losses are intentionally read from
                    # outer scope to get their CURRENT values at callback time.
                    games_completed = _game_index
                    elapsed = time.time() - _start_time
                    games_so_far = games_completed if games_completed > 0 else 1
                    avg_moves_so_far = total_moves / games_so_far if total_moves > 0 else 0.0  # noqa: B023
                    sec_per_game = elapsed / games_so_far if games_so_far > 0 else 0.0
                    sec_per_move = elapsed / total_moves if total_moves > 0 else 0.0  # noqa: B023
                    _progress.update(
                        completed=games_completed,
                        extra_metrics={
                            "wins": wins,  # noqa: B023
                            "draws": draws,  # noqa: B023
                            "losses": losses,  # noqa: B023
                            "avg_moves": avg_moves_so_far,
                            "sec_per_game": sec_per_game,
                            "sec_per_move": sec_per_move,
                        },
                    )

                move_progress_callback = _per_move_progress_callback

            # Build game metadata for recording
            game_record_metadata: dict[str, Any] | None = None
            if game_db is not None:
                game_record_metadata = {
                    "source": "cmaes",
                    "board_type": board_type.value,
                    "num_players": 2,
                    "game_index": i,
                    "eval_mode": eval_mode,
                    "state_pool_id": pool_id,
                }
                if recording_context:
                    game_record_metadata.update(recording_context)

            result, move_count = play_single_game_from_state(
                initial_state=initial_state,
                candidate_weights=candidate_weights,
                opponent_weights=opponent_weights_for_game,
                candidate_plays_first=candidate_first,
                max_moves=max_moves,
                randomness=eval_randomness if use_randomness else 0.0,
                rng_seed_base=game_seed if use_randomness else None,
                heuristic_eval_mode=heuristic_eval_mode,
                per_move_callback=move_progress_callback,
                game_db=game_db,
                game_metadata=game_record_metadata,
            )

        total_moves += move_count
        if result == 1:
            wins += 1
        elif result == 0:
            draws += 1
        else:
            losses += 1

        # Optional per-game progress reporting. This is only active when a
        # ProgressReporter instance is passed in, so default callers are
        # unaffected. We report games completed along with lightweight
        # diagnostics that help approximate throughput.
        if progress_reporter is not None and start_time is not None:
            games_completed = i + 1
            elapsed = time.time() - start_time
            avg_moves_so_far = total_moves / games_completed if games_completed > 0 else 0.0
            sec_per_game = elapsed / games_completed if games_completed > 0 else 0.0
            sec_per_move = elapsed / total_moves if total_moves > 0 else 0.0

            progress_reporter.update(
                completed=games_completed,
                extra_metrics={
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                    "avg_moves": avg_moves_so_far,
                    "sec_per_game": sec_per_game,
                    "sec_per_move": sec_per_move,
                },
            )

    avg_moves = total_moves / games_per_eval if games_per_eval > 0 else 0
    swap_sides_moves = SWAP_SIDES_MOVE_COUNTER

    if verbose:
        print(
            f"    Games: W={wins}, D={draws}, L={losses}, "
            f"avg_moves={avg_moves:.0f}, "
            f"weight_l2={weight_l2:.3f}, "
            f"swap_sides_moves={swap_sides_moves}"
        )

    fitness = (wins + 0.5 * draws) / games_per_eval

    # Emit a final per-evaluation summary on the reporter when enabled.
    if progress_reporter is not None and start_time is not None:
        elapsed = time.time() - start_time
        sec_per_game = elapsed / games_per_eval if games_per_eval > 0 else 0.0
        sec_per_move = elapsed / total_moves if total_moves > 0 else 0.0

        progress_reporter.finish(
            extra_metrics={
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "avg_moves": avg_moves,
                "sec_per_game": sec_per_game,
                "sec_per_move": sec_per_move,
            }
        )

    # Aggregate per-candidate evaluation statistics for optional diagnostics.
    stats: dict[str, Any] = {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        # Preserve the historical key while also exposing a shorter alias
        # for new instrumentation.
        "games_per_eval": games_per_eval,
        "games": games_per_eval,
        "fitness": fitness,
        "avg_moves": avg_moves,
        # Historical name plus an explicit "to_baseline" alias for clarity.
        "weight_l2": weight_l2,
        "weight_l2_to_baseline": weight_l2,
        "eval_mode": eval_mode,
        "state_pool_id": pool_id,
        "eval_randomness": eval_randomness,
        "seed": seed,
        "opponent_mode": opponent_mode,
        # Pie-rule diagnostics: total SWAP_SIDES selections during this
        # evaluation, plus a per-game average for quick sanity checks.
        "swap_sides_moves": swap_sides_moves,
        "swap_sides_moves_per_game": (swap_sides_moves / games_per_eval if games_per_eval > 0 else 0.0),
    }

    if debug_hook is not None:
        debug_hook(stats)

    if debug_callback is not None:
        debug_callback(candidate_weights, baseline_weights, board_type, stats)

    return fitness


def evaluate_fitness_over_boards(
    candidate_weights: HeuristicWeights,
    baseline_weights: HeuristicWeights,
    games_per_eval: int,
    boards: list[BoardType],
    *,
    opponent_mode: str = "baseline-only",
    max_moves: int = 200,
    verbose: bool = False,
    debug_hook: Callable[[dict[str, Any]], None] | None = None,
    eval_mode: str = "initial-only",
    state_pool_id: str | None = None,
    seed: int | None = None,
    eval_randomness: float = 0.0,
    debug_callback: FitnessDebugCallback | None = None,
    progress_label: str | None = None,
    progress_interval_sec: float | None = None,
    enable_eval_progress: bool = True,
    game_db: GameReplayDB | None = None,
    recording_context: dict[str, Any] | None = None,
) -> tuple[float, dict[BoardType, float]]:
    """Evaluate candidate fitness averaged over multiple board types.

    This helper is a thin wrapper over :func:`evaluate_fitness` that evaluates
    the same candidate weights on a list of boards and returns:

    - the arithmetic mean of the per-board fitness values, and
    - a mapping from BoardType to per-board fitness.

    It is intentionally agnostic to the choice of evaluation mode and state
    pools; callers control those via ``eval_mode`` and ``state_pool_id``.
    """
    if not boards:
        raise ValueError("boards must contain at least one BoardType")

    per_board_fitness: dict[BoardType, float] = {}

    for idx, board_type in enumerate(boards):
        board_seed = None if seed is None else seed + idx * 10_000

        # Optional per-board progress reporter. When enabled, we track
        # progress at the game level for this (candidate, board) pair.
        board_progress: ProgressReporter | None = None
        if progress_label is not None and enable_eval_progress:
            context = f"{progress_label} | board={board_type.value}"
            if progress_interval_sec is None:
                interval = 10.0
            else:
                interval = progress_interval_sec
            board_progress = ProgressReporter(
                total_units=games_per_eval,
                unit_name="games",
                report_interval_sec=interval,
                context_label=context,
            )

        def _tag_stats(
            stats: dict[str, Any],
            *,
            _board_type: BoardType = board_type,
            _board_index: int = idx,
            _board_seed: int | None = board_seed,
        ) -> dict[str, Any]:
            tagged = dict(stats)
            tagged["board_type"] = _board_type
            tagged["board_index"] = _board_index
            tagged["board_seed"] = _board_seed
            return tagged

        if debug_hook is not None:

            def board_debug_hook(
                stats: dict[str, Any],
                *,
                _tag=_tag_stats,
            ) -> None:
                debug_hook(_tag(stats))

        else:
            board_debug_hook = None  # type: ignore[assignment]

        if debug_callback is not None:

            def board_debug_callback(
                candidate_w: HeuristicWeights,
                baseline_w: HeuristicWeights,
                bt: BoardType,
                stats: dict[str, Any],
                *,
                _tag=_tag_stats,
            ) -> None:
                debug_callback(candidate_w, baseline_w, bt, _tag(stats))

        else:
            board_debug_callback = None  # type: ignore[assignment]

        fitness = evaluate_fitness(
            candidate_weights=candidate_weights,
            baseline_weights=baseline_weights,
            games_per_eval=games_per_eval,
            board_type=board_type,
            verbose=verbose,
            opponent_mode=opponent_mode,
            max_moves=max_moves,
            debug_hook=board_debug_hook,
            eval_mode=eval_mode,
            state_pool_id=state_pool_id,
            eval_randomness=eval_randomness,
            seed=board_seed,
            debug_callback=board_debug_callback,
            progress_reporter=board_progress,
            game_db=game_db,
            recording_context=recording_context,
        )
        per_board_fitness[board_type] = fitness

    aggregate = float(sum(per_board_fitness.values()) / float(len(per_board_fitness)))
    return aggregate, per_board_fitness


def evaluate_fitness_multiplayer(
    candidate_weights: HeuristicWeights,
    baseline_weights: HeuristicWeights,
    num_players: int,
    games_per_eval: int,
    boards: list[BoardType],
    state_pool_id: str = "v1",
    seed: int | None = None,
    game_db: GameReplayDB | None = None,
    recording_context: dict[str, Any] | None = None,
) -> float:
    """Minimal rank-based fitness for 3p/4p heuristic evaluation.

    This helper is intentionally lightweight and is **not** wired into any
    CLI entrypoints yet. It exists so that future CMA-ES / GA experiments
    can evaluate candidate weights in genuine multi-player settings without
    redesigning the optimisation loop.

    Behaviour (stub, subject to refinement):

    - For each requested game, choose a board from ``boards`` in round-robin
      order and load the corresponding multi-player state pool via
      :func:`app.training.eval_pools.load_state_pool`, filtering by
      ``num_players``.
    - Sample an initial state from the pool and deep-copy it.
    - Randomly assign the candidate to one of the ``num_players`` seats;
      all other seats use ``baseline_weights``.
    - Play a single game from that state using :class:`DefaultRulesEngine`,
      with all players controlled by :class:`HeuristicAI` instances created
      via :func:`create_heuristic_ai_with_weights`.
    - At the end of the game, assign a score from the candidate's
      perspective:

        * +1 if the candidate is the sole winner.
        *  0 if there is no winner (draw or unresolved).
        * -1 otherwise.

    The function returns the arithmetic mean of these per-game scores in
    the range [-1, 1].

    Notes
    -----
    - This stub deliberately uses a simple win/lose/draw scoring scheme
      rather than a full ordinal ranking over all players. It is sufficient
      to wire multi-player evaluation into future optimisation harnesses
      without committing to a final scoring design.
    - Callers are responsible for selecting appropriate multi-player pools
      (for example, ``square19_3p_pool_v1``; legacy ``hex_4p_pool_v1`` was
      removed with the hex geometry change) via the ``state_pool_id``
      parameter.
    """
    # Uses load_state_pool imported at module level for evaluation pools.

    if num_players <= 2:
        raise ValueError(
            "evaluate_fitness_multiplayer is intended for 3p/4p games; " f"got num_players={num_players!r}"
        )
    if games_per_eval <= 0:
        return 0.0
    if not boards:
        raise ValueError("boards must contain at least one BoardType")

    # Seed numpy RNG for deterministic but reproducible seat assignments.
    rng = np.random.default_rng(seed)

    # Preload pools for each board so that we can reuse them across games.
    pools: dict[BoardType, list[GameState]] = {}
    for board in boards:
        states = load_state_pool(
            board_type=board,
            pool_id=state_pool_id,
            max_states=None,
            num_players=num_players,
        )
        if not states:
            raise ValueError(
                "Multi-player state pool is empty for "
                f"board_type={board}, pool_id={state_pool_id!r}, "
                f"num_players={num_players}"
            )
        pools[board] = states

    rules_engine = DefaultRulesEngine()

    total_score = 0.0
    games_played = 0

    for game_index in range(games_per_eval):
        board = boards[game_index % len(boards)]
        pool_states = pools[board]
        base_state = pool_states[game_index % len(pool_states)]
        game_state = base_state.copy(deep=True)  # Pydantic v1

        # Choose candidate seat uniformly at random.
        candidate_seat_index = int(rng.integers(0, num_players))
        seat_player = game_state.players[candidate_seat_index]
        candidate_player_number = seat_player.player_number

        # Build per-player AIs.
        # For now we use the canonical evaluation mode mapping from the
        # training environment module so that per-board heuristic feature
        # tiers stay consistent with 2-player evaluation runs.
        heuristic_eval_mode = TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD.get(
            board,
            "full",
        )

        ai_by_player: dict[int, HeuristicAI] = {}
        for p in game_state.players:
            weights = candidate_weights if p.player_number == candidate_player_number else baseline_weights
            ai_by_player[p.player_number] = create_heuristic_ai_with_weights(
                p.player_number,
                weights,
                randomness=0.0,
                rng_seed=None,
                heuristic_eval_mode=heuristic_eval_mode,
            )

        # Track initial state and moves for recording
        initial_state = game_state.copy(deep=True)  # Pydantic v1
        moves_list: list[Move] = []

        moves_played = 0
        while game_state.game_status == GameStatus.ACTIVE and moves_played < 500:
            current_player = game_state.current_player
            ai = ai_by_player.get(current_player)
            if ai is None:
                # If we somehow lack an AI for the current player, treat this
                # as a terminal anomaly from the candidate's perspective.
                break

            ai.player_number = current_player
            move = ai.select_move(game_state)
            if not move:
                # No move found; treat as loss for the acting player and
                # end the game.
                game_state.game_status = GameStatus.COMPLETED
                game_state.winner = None
                break

            moves_list.append(move)
            game_state = rules_engine.apply_move(game_state, move)
            moves_played += 1

        # Score from the candidate's perspective.
        winner = getattr(game_state, "winner", None)
        if winner is None:
            score = 0.0
        elif winner == candidate_player_number:
            score = 1.0
        else:
            score = -1.0

        total_score += score
        games_played += 1

        # Record the game if db is provided
        if game_db is not None:
            try:
                metadata = {
                    "source": "cmaes_multiplayer",
                    "num_players": num_players,
                    "candidate_seat": candidate_seat_index,
                    "candidate_player_number": candidate_player_number,
                    "board_type": board.value if hasattr(board, "value") else str(board),
                    "state_pool_id": state_pool_id,
                    "score": score,
                }
                if recording_context:
                    metadata.update(recording_context)
                record_completed_game_with_parity_check(
                    db=game_db,
                    initial_state=initial_state,
                    final_state=game_state,
                    moves=moves_list,
                    metadata=metadata,
                )
            except ParityValidationError as pve:
                # Parity error is critical - re-raise
                print(
                    f"[PARITY ERROR] Multiplayer game diverged at k={pve.divergence.move_index}:\n"
                    f"  Bundle: {pve.divergence.bundle_path or 'N/A'}",
                    file=sys.stderr,
                )
                raise
            except Exception as e:
                # Don't fail evaluation if recording fails
                import logging

                logging.warning(f"Failed to record multiplayer game: {e}")

    return total_score / games_played if games_played > 0 else 0.0


# =============================================================================
# GPU-Accelerated Fitness Evaluation
# =============================================================================

# Board size mapping for GPU runner
BOARD_SIZE_MAP = {
    BoardType.SQUARE8: 8,
    BoardType.SQUARE19: 19,
    BoardType.HEXAGONAL: 25,  # Hex uses different encoding
}


def evaluate_fitness_gpu(
    candidate_weights: HeuristicWeights,
    baseline_weights: HeuristicWeights,
    board_type: BoardType,
    games_per_eval: int,
    batch_size: int = 64,
    max_moves: int = 2000,
    seed: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """GPU-accelerated fitness evaluation using ParallelGameRunner.

    Runs multiple games in parallel on GPU. In each game, both players use
    the same weights (alternating candidate/baseline across games for fairness).

    NOTE: The current GPU runner doesn't support per-player weights within a
    game, so we evaluate by running half the games with candidate weights and
    half with baseline weights, then compare win rates.

    Args:
        candidate_weights: Candidate heuristic weights to evaluate
        baseline_weights: Baseline weights for comparison
        board_type: Board type for games
        games_per_eval: Total number of games to play
        batch_size: Number of games per GPU batch
        max_moves: Maximum moves per game before draw
        seed: Random seed for reproducibility

    Returns:
        Tuple of (fitness, stats_dict) where fitness is in [0, 1]
    """
    if not GPU_AVAILABLE:
        raise RuntimeError(
            "GPU evaluation requested but torch/GPU modules not available. "
            "Install PyTorch with CUDA or MPS support."
        )

    import time as time_module
    start_time = time_module.time()

    device = get_device()
    board_size = BOARD_SIZE_MAP.get(board_type, 8)

    # Set random seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    # Create runner
    runner = ParallelGameRunner(
        batch_size=batch_size,
        board_size=board_size,
        num_players=2,
        device=device,
        swap_enabled=True,
        board_type=board_type,
    )

    # Convert HeuristicWeights to GPU runner format
    # The GPU runner uses a simplified weight dict
    def to_gpu_weights(weights: HeuristicWeights) -> dict[str, float]:
        """Convert HeuristicWeights to GPU runner weight format."""
        return {
            "stack_count": weights.get("stackControlBonus", 1.0),
            "ring_count": weights.get("ringsInHandBonus", 0.5),
            "territory_count": weights.get("territoryBonus", 2.0),
            "center_control": weights.get("centralPositionBonus", 0.3),
            "mobility": weights.get("mobilityBonus", 0.1),
            "no_stacks_penalty": weights.get("noStacksPenalty", -100.0),
        }

    candidate_gpu_weights = to_gpu_weights(candidate_weights)
    baseline_gpu_weights = to_gpu_weights(baseline_weights)

    # Run games in batches
    # Strategy: Run games where both players use candidate weights,
    # then games where both use baseline weights. The fitness is based
    # on relative performance metrics.
    candidate_wins = 0
    candidate_losses = 0
    candidate_draws = 0
    baseline_wins = 0
    baseline_losses = 0
    baseline_draws = 0
    total_moves = 0
    games_completed = 0

    # Half games with candidate weights, half with baseline
    games_per_config = games_per_eval // 2

    # Games with candidate weights
    games_run = 0
    while games_run < games_per_config:
        batch_games = min(batch_size, games_per_config - games_run)

        # Resize runner if needed
        if batch_games != runner.batch_size:
            runner = ParallelGameRunner(
                batch_size=batch_games,
                board_size=board_size,
                num_players=2,
                device=device,
                swap_enabled=True,
                board_type=board_type,
            )

        weights_list = [candidate_gpu_weights] * batch_games
        results = runner.run_games(weights_list=weights_list, max_moves=max_moves)

        for i in range(batch_games):
            winner = results["winners"][i]
            move_count = results["move_counts"][i]
            total_moves += move_count

            if winner == 1:
                candidate_wins += 1
            elif winner == 2:
                candidate_losses += 1
            else:
                candidate_draws += 1

        games_run += batch_games
        games_completed += batch_games

    # Games with baseline weights
    games_run = 0
    while games_run < games_per_config:
        batch_games = min(batch_size, games_per_config - games_run)

        if batch_games != runner.batch_size:
            runner = ParallelGameRunner(
                batch_size=batch_games,
                board_size=board_size,
                num_players=2,
                device=device,
                swap_enabled=True,
                board_type=board_type,
            )

        weights_list = [baseline_gpu_weights] * batch_games
        results = runner.run_games(weights_list=weights_list, max_moves=max_moves)

        for i in range(batch_games):
            winner = results["winners"][i]
            move_count = results["move_counts"][i]
            total_moves += move_count

            if winner == 1:
                baseline_wins += 1
            elif winner == 2:
                baseline_losses += 1
            else:
                baseline_draws += 1

        games_run += batch_games
        games_completed += batch_games

    # Clear GPU memory
    clear_gpu_memory()

    # Calculate fitness
    # Compare win rates: candidate is better if it wins more as P1
    # Fitness = (candidate_win_rate - baseline_win_rate + 1) / 2
    # This maps [-1, 1] difference to [0, 1] fitness
    candidate_win_rate = candidate_wins / games_per_config if games_per_config > 0 else 0.5
    baseline_win_rate = baseline_wins / games_per_config if games_per_config > 0 else 0.5

    # Alternative: direct win rate for candidate games
    # (simpler and more direct measure)
    fitness = candidate_win_rate

    elapsed = time_module.time() - start_time
    avg_moves = total_moves / games_completed if games_completed > 0 else 0

    stats = {
        "candidate_wins": candidate_wins,
        "candidate_losses": candidate_losses,
        "candidate_draws": candidate_draws,
        "baseline_wins": baseline_wins,
        "baseline_losses": baseline_losses,
        "baseline_draws": baseline_draws,
        "candidate_win_rate": candidate_win_rate,
        "baseline_win_rate": baseline_win_rate,
        "games_completed": games_completed,
        "avg_moves": avg_moves,
        "elapsed_seconds": elapsed,
        "games_per_second": games_completed / elapsed if elapsed > 0 else 0,
        "device": str(device),
    }

    return fitness, stats


def run_axis_aligned_multiplayer_eval(
    profiles_dir: str,
    baseline_weights: HeuristicWeights,
    num_players: int,
    boards: list[BoardType],
    state_pool_id: str,
    games_per_eval: int,
    seed: int | None,
    output_path: str,
    include_baseline: bool = True,
) -> None:
    """Evaluate axis-aligned profiles in a 3p/4p setting.

    This helper loads axis-aligned profiles from ``profiles_dir`` and scores
    each profile using :func:`evaluate_fitness_multiplayer` against the
    provided baseline weights. It writes a JSON summary to ``output_path``.
    """
    baseline_keys = set(baseline_weights.keys())
    profiles: list[AxisAlignedProfile] = []

    if not os.path.isdir(profiles_dir):
        raise ValueError("Axis-aligned profiles dir does not exist or is not a directory: " f"{profiles_dir!r}")

    for name in sorted(os.listdir(profiles_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(profiles_dir, name)
        if not os.path.isfile(path):
            continue

        with open(path, encoding="utf-8") as f:
            payload = json.load(f)

        weights_obj = payload.get("weights")
        if not isinstance(weights_obj, dict):
            raise ValueError("Axis-aligned profile " f"{path!r} is missing a 'weights' object or it is not a dict")

        weight_keys = set(weights_obj.keys())
        if weight_keys != baseline_keys:
            missing = sorted(baseline_keys - weight_keys)
            extra = sorted(weight_keys - baseline_keys)
            raise ValueError(
                "Axis-aligned profile "
                f"{path!r} weight keys mismatch baseline schema: "
                f"missing={missing}, extra={extra}"
            )

        weights: HeuristicWeights = {str(k): float(v) for k, v in weights_obj.items()}

        meta = payload.get("meta") or {}
        factor = meta.get("factor")
        sign = meta.get("sign")
        if isinstance(factor, str) and isinstance(sign, str):
            pid = f"{factor}_{sign}"
        else:
            pid = os.path.splitext(name)[0]

        profiles.append(
            AxisAlignedProfile(
                id=pid,
                weights=weights,
                meta=dict(meta),
                is_baseline=False,
            )
        )

    if include_baseline:
        profiles.insert(
            0,
            AxisAlignedProfile(
                id="baseline_v1_balanced",
                weights=dict(baseline_weights),
                meta={"source": "BASE_V1_BALANCED_WEIGHTS"},
                is_baseline=True,
            ),
        )

    results: list[dict[str, Any]] = []
    for profile in profiles:
        raw_score = evaluate_fitness_multiplayer(
            candidate_weights=profile.weights,
            baseline_weights=baseline_weights,
            num_players=num_players,
            games_per_eval=games_per_eval,
            boards=boards,
            state_pool_id=state_pool_id,
            seed=seed,
        )
        fitness = (raw_score + 1.0) / 2.0
        results.append(
            {
                "id": profile.id,
                "is_baseline": profile.is_baseline,
                "raw_score": raw_score,
                "fitness": fitness,
                "meta": profile.meta,
            }
        )

    results.sort(key=lambda r: r["fitness"], reverse=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    payload: dict[str, Any] = {
        "meta": {
            "mode": "axis_aligned_multiplayer",
            "num_players": num_players,
            "boards": [b.value for b in boards],
            "state_pool_id": state_pool_id,
            "games_per_eval": games_per_eval,
            "profiles_dir": profiles_dir,
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    print("Axis-aligned multi-player evaluation written to " f"{output_path}")


def load_weights_from_file(path: str) -> HeuristicWeights:
    """Load weights from a JSON file.

    Parameters
    ----------
    path:
        Path to JSON file containing weights.

    Returns
    -------
    HeuristicWeights
        Loaded weights dictionary.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Handle both flat format and nested "weights" format
    if "weights" in data:
        return data["weights"]
    return data


def save_weights_to_file(
    weights: HeuristicWeights,
    path: str,
    generation: int | None = None,
    fitness: float | None = None,
) -> None:
    """Save weights to a JSON file.

    Parameters
    ----------
    weights:
        Weights dictionary to save.
    path:
        Output file path.
    generation:
        Generation number (optional metadata).
    fitness:
        Fitness score (optional metadata).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    data = {
        "weights": weights,
        "timestamp": datetime.now().isoformat(),
    }
    if generation is not None:
        data["generation"] = generation
    if fitness is not None:
        data["fitness"] = fitness

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


# Path to the canonical trained heuristic profiles config
TRAINED_PROFILES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "trained_heuristic_profiles.json",
)


def update_trained_profiles_config(
    weights: HeuristicWeights,
    num_players: int,
    board_type: str,
    run_id: str,
    fitness: float,
    generation: int,
) -> bool:
    """Update the trained_heuristic_profiles.json with the new best weights.

    This only updates the profile if the new fitness is better than the existing one.

    Parameters
    ----------
    weights:
        Best weights from CMA-ES optimization.
    num_players:
        Number of players (2, 3, or 4).
    board_type:
        Board type used for training.
    run_id:
        CMA-ES run identifier.
    fitness:
        Best fitness achieved.
    generation:
        Final generation number.

    Returns
    -------
    bool:
        True if the profile was updated, False otherwise.
    """
    profile_key = f"heuristic_v1_{num_players}p"

    # Load existing config or create new one
    if os.path.exists(TRAINED_PROFILES_PATH):
        with open(TRAINED_PROFILES_PATH, encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = {
            "version": "1.0.0",
            "created": datetime.now().strftime("%Y-%m-%d"),
            "description": "CMA-ES optimized heuristic weight profiles for different player counts",
            "profiles": {},
            "training_metadata": {},
        }

    # Check if we should update (new fitness is better)
    existing_metadata = config.get("training_metadata", {}).get(profile_key, {})
    existing_fitness = existing_metadata.get("fitness", 0.0)

    if fitness <= existing_fitness:
        print(
            f"[Config] Skipping profile update: new fitness {fitness:.4f} "
            f"<= existing {existing_fitness:.4f}"
        )
        return False

    # Update the profile weights
    config["profiles"][profile_key] = weights

    # Update metadata
    if "training_metadata" not in config:
        config["training_metadata"] = {}

    # Increment iteration if same profile exists
    prev_iteration = existing_metadata.get("iteration", 0)
    config["training_metadata"][profile_key] = {
        "source": "Iterative CMA-ES",
        "iteration": prev_iteration + 1,
        "run_id": run_id,
        "board": board_type,
        "fitness": fitness,
        "generation": generation,
    }

    # Update timestamp
    config["updated"] = datetime.now().strftime("%Y-%m-%d")

    # Write back
    os.makedirs(os.path.dirname(TRAINED_PROFILES_PATH), exist_ok=True)
    with open(TRAINED_PROFILES_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)

    print(f"[Config] Updated {profile_key} in {TRAINED_PROFILES_PATH}")
    print(f"  Fitness: {existing_fitness:.4f} -> {fitness:.4f}")
    return True


@dataclass
class AxisAlignedProfile:
    """Axis-aligned profile wrapper for diagnostics."""

    id: str
    weights: HeuristicWeights
    meta: dict[str, Any]
    is_baseline: bool = False


@dataclass
class CMAESConfig:
    """Configuration for CMA-ES optimization."""

    generations: int
    population_size: int
    games_per_eval: int
    sigma: float
    output_path: str
    baseline_path: str | None
    board_type: BoardType
    checkpoint_dir: str | None
    seed: int | None = None
    max_moves: int = 200
    opponent_mode: str = "baseline-only"
    run_id: str | None = None
    run_dir: str | None = None
    resume_from: str | None = None
    eval_mode: str = "initial-only"
    state_pool_id: str | None = None
    eval_boards: list[BoardType] | None = None
    eval_randomness: float = 0.0
    # Number of players for the evaluation games. 2 uses the standard
    # 2-player evaluation loop; 3 or 4 uses evaluate_fitness_multiplayer().
    num_players: int = 2
    # When enabled, log per-candidate evaluation details (W/D/L, fitness,
    # L2 distance) to help diagnose plateau/0.5 behaviour. Disabled by
    # default to avoid noisy logs in normal runs.
    debug_plateau: bool = False
    # Minimum interval between optimization and evaluation progress log
    # lines (seconds). This remains configurable so callers can tune
    # verbosity while still honouring the "no >60s silence" guideline for
    # long-running jobs.
    progress_interval_sec: float = 10.0
    # When False, suppress per-board evaluation progress reporters and
    # rely solely on the generation-level optimisation reporter.
    enable_eval_progress: bool = True
    # When True (default), record all self-play games to a SQLite database
    # at {run_dir}/games.db. Use --no-record to disable.
    record_games: bool = True
    # Optional list of JSON profile file paths to inject into the initial
    # CMA-ES population. Useful for seeding with known-good weights.
    inject_profiles: list[str] | None = None
    # Distributed evaluation mode settings for local Mac cluster
    distributed: bool = False
    workers: list[str] | None = None  # List of worker URLs (host:port)
    discover_workers: bool = False  # Auto-discover workers via Bonjour
    min_workers: int = 1  # Minimum workers required to start
    # Queue-based distributed evaluation for cloud deployment
    queue_backend: str | None = None  # None, "redis", or "sqs"
    queue_timeout: float = 600.0  # Timeout for collecting queue results
    # Deployment mode for host selection (local, lan, aws, hybrid)
    mode: str = "local"
    # GPU acceleration using ParallelGameRunner from gpu_parallel_games.py
    gpu: bool = False
    # Batch size for GPU evaluation (games per batch)
    gpu_batch_size: int = 64


def run_cmaes_optimization(config: CMAESConfig) -> HeuristicWeights:
    """Run CMA-ES optimization to find optimal heuristic weights.

    This driver supports both single-opponent evaluation against a static
    baseline and multi-opponent evaluation against a pool consisting of
    the baseline (B0) and the current global incumbent (B1).

    Parameters
    ----------
    config:
        CMA-ES configuration.

    Returns
    -------
    HeuristicWeights
        Optimized weights.
    """
    # Load baseline weights (B0)
    if config.baseline_path and os.path.exists(config.baseline_path):
        baseline_weights = load_weights_from_file(config.baseline_path)
        print(f"Loaded baseline weights from: {config.baseline_path}")
    else:
        baseline_weights = dict(BASE_V1_BALANCED_WEIGHTS)
        print("Using default BASE_V1_BALANCED_WEIGHTS as baseline")

    # Resolve run_id and run_dir
    run_id = config.run_id or datetime.now().strftime("cmaes_%Y%m%d_%H%M%S")

    run_dir = config.run_dir
    if not run_dir:
        if config.resume_from:
            # When resuming, treat resume_from as the canonical run directory.
            run_dir = config.resume_from
        else:
            # Derive run directory from the output path.
            output_dir = os.path.dirname(config.output_path) or "logs/cmaes"
            run_dir = os.path.join(output_dir, "runs", run_id)

    os.makedirs(run_dir, exist_ok=True)

    # Resolve checkpoint and generation summary directories
    checkpoint_dir = config.checkpoint_dir or os.path.join(run_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    generation_summaries_dir = os.path.join(run_dir, "generations")
    os.makedirs(generation_summaries_dir, exist_ok=True)

    # Determine the list of boards used for evaluation (defaulting to the
    # primary board_type when no explicit list is provided).
    eval_boards = config.eval_boards or [config.board_type]

    # Persist run metadata (additive JSON; schema is backward-compatible)
    run_meta_path = os.path.join(run_dir, "run_meta.json")
    run_meta: dict[str, object] = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(),
        "generations": config.generations,
        "population_size": config.population_size,
        "games_per_eval": config.games_per_eval,
        "sigma": config.sigma,
        "board": config.board_type.value,
        "eval_boards": [b.value for b in eval_boards],
        "max_moves": config.max_moves,
        "baseline_path": config.baseline_path,
        "seed": config.seed,
        "checkpoint_dir": checkpoint_dir,
        "generation_summaries_dir": generation_summaries_dir,
        "output_path": config.output_path,
        "resume_from": config.resume_from,
        "opponent_mode": config.opponent_mode,
        "eval_mode": config.eval_mode,
        "state_pool_id": config.state_pool_id,
        "eval_randomness": config.eval_randomness,
        "num_players": config.num_players,
        "debug_plateau": config.debug_plateau,
        "progress_interval_sec": config.progress_interval_sec,
        "enable_eval_progress": config.enable_eval_progress,
        "record_games": config.record_games,
    }
    with open(run_meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, sort_keys=True)

    # Initialize game recording database if enabled
    # Combines CLI --no-record flag with RINGRIFT_RECORD_SELFPLAY_GAMES env var
    game_db: GameReplayDB | None = None
    game_db_path: str | None = None
    recording_enabled = should_record_games(cli_no_record=not config.record_games)
    if recording_enabled:
        game_db_path = os.path.join(run_dir, "games.db")
        game_db = get_or_create_db(game_db_path, respect_env_disable=False)
        print(f"  Game recording: {game_db_path}")
    else:
        print("  Game recording: disabled")

    # Initialize with baseline weights or resume from last checkpoint
    initial_weights = weights_to_array(baseline_weights)
    best_weights = baseline_weights
    best_fitness = -float("inf")
    resume_generation_offset = 0

    if config.resume_from:
        # Approximate resume: recentre CMA-ES on the last saved checkpoint.
        latest_gen = None
        latest_checkpoint_path = None

        try:
            for name in sorted(os.listdir(checkpoint_dir)):
                if not (name.startswith("checkpoint_gen") and name.endswith(".json")):
                    continue
                gen_str = name[len("checkpoint_gen") : -len(".json")]
                try:
                    gen_num = int(gen_str)
                except ValueError:
                    continue
                latest_gen = gen_num
                latest_checkpoint_path = os.path.join(checkpoint_dir, name)
        except FileNotFoundError:
            latest_checkpoint_path = None

        if latest_checkpoint_path is not None:
            try:
                # Load weights
                best_weights = load_weights_from_file(latest_checkpoint_path)
                # Optionally recover fitness metadata
                with open(latest_checkpoint_path, encoding="utf-8") as f:
                    checkpoint_payload = json.load(f)
                if isinstance(checkpoint_payload, dict) and "fitness" in checkpoint_payload:
                    best_fitness = float(checkpoint_payload["fitness"])
                initial_weights = weights_to_array(best_weights)
                resume_generation_offset = latest_gen or 0
                print(f"Resuming from checkpoint {latest_checkpoint_path} " f"(generation {resume_generation_offset})")
            except Exception as exc:  # pragma: no cover - defensive
                print(f"WARNING: Failed to load resume checkpoint: {exc}")

    n_weights = len(WEIGHT_KEYS)

    # Set random seed for reproducibility
    if config.seed is not None:
        np.random.seed(config.seed)
        print(f"Random seed set to: {config.seed}")

    print("\nCMA-ES optimization starting:")
    print(f"  Run ID: {run_id}")
    print(f"  Run directory: {run_dir}")
    print(f"  Generations (this run): {config.generations}")
    print(f"  Population size: {config.population_size}")
    print(f"  Games per evaluation: {config.games_per_eval}")
    print(f"  Initial sigma: {config.sigma}")
    print(f"  Number of weights: {n_weights}")
    print(f"  Board type: {config.board_type.value}")
    boards_label = ",".join(b.value for b in eval_boards)
    print(f"  Boards: {boards_label}")
    if len(eval_boards) > 1:
        print("  Aggregate fitness: mean across boards")
    print(f"  Max moves per game: {config.max_moves}")
    print(f"  Number of players: {config.num_players}")
    print(f"  Opponent mode: {config.opponent_mode}")
    print(f"  Eval mode: {config.eval_mode}")
    print(f"  Eval randomness: {config.eval_randomness}")
    if config.eval_mode == "multi-start":
        print(f"  State pool id: {config.state_pool_id or 'v1'}")
        if len(eval_boards) == 3 and config.state_pool_id in (None, "v1"):
            print(
                "  Evaluation preset: 2p-multi-board-multi-start "
                f"(games_per_eval={config.games_per_eval}, "
                f"eval_randomness={config.eval_randomness})"
            )
    if config.seed is not None:
        print(f"  Random seed: {config.seed}")
    if resume_generation_offset:
        print(f"  Resuming from generation offset: {resume_generation_offset}")
    print()

    # Initialize CMA-ES
    # We want to maximize fitness, but cma minimizes by default,
    # so we negate the fitness values.
    # Compute per-weight bounds that accommodate all baseline weights. The
    # baseline includes weights like WEIGHT_VICTORY_THRESHOLD_BONUS=1000 and
    # proximity factors at 50, so we need weight-specific upper bounds.
    # Use symmetric bounds to allow both positive and negative weights,
    # enabling the optimizer to explore inverted features (sensitivity
    # analysis showed some weights hurt when overweighted).
    max_abs_baseline_weight = max(abs(v) for v in baseline_weights.values())
    bound_magnitude = max(100, max_abs_baseline_weight * 2)  # 2x headroom

    cma_options = {
        "popsize": config.population_size,
        "maxiter": config.generations + resume_generation_offset,
        "bounds": [-bound_magnitude, bound_magnitude],  # Symmetric bounds
        "verbose": -9,  # Suppress cma's own logging
        # Disable ALL early stopping - use infinity to disable tolerances
        "tolfun": float("inf"),
        "tolx": float("inf"),
        "tolfunhist": float("inf"),
        "tolstagnation": int(1e9),  # Very high number
        "tolconditioncov": float("inf"),
    }
    if config.seed is not None:
        cma_options["seed"] = config.seed

    if cma is None:  # pragma: no cover - defensive guard
        raise RuntimeError(
            "CMA-ES optimization requires the 'cma' package. "
            "Install it via 'pip install cma>=3.3.0' before running this CLI."
        )

    es = cast(Any, cma).CMAEvolutionStrategy(
        initial_weights.tolist(),
        config.sigma,
        cma_options,
    )

    # Inject additional weight profiles into the initial population if provided
    if config.inject_profiles:
        injected_solutions = []
        for profile_path in config.inject_profiles:
            try:
                with open(profile_path, encoding="utf-8") as f:
                    profile_data = json.load(f)
                profile_weights = profile_data.get("weights", profile_data)
                # Convert to ordered array matching WEIGHT_KEYS
                ordered_values = [profile_weights.get(name, baseline_weights.get(name, 0.0)) for name in WEIGHT_KEYS]
                injected_solutions.append(ordered_values)
                print(f"Loaded inject profile: {profile_path}")
            except (FileNotFoundError, json.JSONDecodeError) as e:
                print(f"Warning: Could not load inject profile {profile_path}: {e}")
        if injected_solutions:
            es.inject(injected_solutions)
            print(f"Injected {len(injected_solutions)} profiles into initial population")

    print(f"CMA-ES initialized, will run for {config.generations} generations")

    # Initialize progress reporter for time-based progress output.
    progress_reporter = OptimizationProgressReporter(
        total_generations=config.generations,
        candidates_per_generation=config.population_size,
        report_interval_sec=config.progress_interval_sec,
    )

    # Initialize distributed evaluator if requested (HTTP or queue-based)
    distributed_evaluator: Any | None = None
    queue_evaluator: Any | None = None

    # Queue-based distributed evaluation (for cloud deployment)
    if config.queue_backend:
        if not QUEUE_DISTRIBUTED_AVAILABLE:
            raise RuntimeError(
                "Queue-based distributed mode requires the distributed module. "
                "Run 'pip install redis' for Redis or 'pip install boto3' for SQS."
            )

        board = eval_boards[0] if eval_boards else config.board_type
        queue_evaluator = QueueDistributedEvaluator(
            queue_backend=config.queue_backend,
            board_type=board.value,
            num_players=config.num_players,
            games_per_eval=config.games_per_eval,
            eval_mode=config.eval_mode,
            state_pool_id=config.state_pool_id or "v1",
            max_moves=config.max_moves,
            eval_randomness=config.eval_randomness,
            seed=config.seed,
            timeout=config.queue_timeout,
            run_id=run_id,
            record_games=recording_enabled,  # Enable game recording
        )
        print(f"  Queue backend: {config.queue_backend}")
        print(f"  Queue timeout: {config.queue_timeout}s")

    # HTTP-based distributed evaluation (for local Mac cluster or AWS)
    if config.distributed:
        if not DISTRIBUTED_AVAILABLE:
            raise RuntimeError(
                "Distributed mode requires the distributed module. "
                "Run 'pip install zeroconf' if using auto-discovery."
            )
        require_cluster_auth_token()  # Workers refuse every candidate without it

        # Get worker list
        worker_urls: list[str] = []
        if config.workers:
            workers = parse_manual_workers(",".join(config.workers))
            worker_urls = [w.url for w in workers]
            print(f"  Using {len(worker_urls)} manually specified workers")
        elif config.mode != "local":
            # Mode-based host selection from distributed_hosts.yaml
            hosts_config = load_remote_hosts()
            if not hosts_config:
                raise RuntimeError(
                    "No hosts configured. Copy config/distributed_hosts.template.yaml "
                    "to config/distributed_hosts.yaml and configure your hosts."
                )
            host_names = get_hosts_for_mode(config.mode, hosts_config)
            if not host_names:
                raise RuntimeError(
                    f"No hosts found for mode '{config.mode}'. " f"Check config/distributed_hosts.yaml configuration."
                )
            worker_urls = get_worker_urls_from_hosts(host_names)
            print(f"  Mode '{config.mode}': selected {len(worker_urls)} workers from config")
            for url in worker_urls:
                print(f"    - {url}")
        elif config.discover_workers:
            print(f"  Discovering workers (waiting for {config.min_workers} minimum)...")
            workers = wait_for_workers(
                min_workers=config.min_workers,
                timeout=30.0,
            )
            if len(workers) < config.min_workers:
                raise RuntimeError(
                    f"Not enough workers found. Required: {config.min_workers}, " f"found: {len(workers)}"
                )
            # Filter to healthy workers only
            workers = filter_healthy_workers(workers)
            worker_urls = [w.url for w in workers]
            print(f"  Discovered {len(worker_urls)} healthy workers")
        else:
            raise RuntimeError("Distributed mode requires --workers, --mode (lan/aws/hybrid), " "or --discover-workers")

        if not worker_urls:
            raise RuntimeError("No workers available for distributed evaluation")

        # Create evaluator (only supports single board for now)
        board = eval_boards[0] if eval_boards else config.board_type
        distributed_evaluator = DistributedEvaluator(
            workers=worker_urls,
            board_type=board.value,
            num_players=config.num_players,
            games_per_eval=config.games_per_eval,
            eval_mode=config.eval_mode,
            state_pool_id=config.state_pool_id or "v1",
            max_moves=config.max_moves,
            eval_randomness=config.eval_randomness,
            seed=config.seed,
            record_games=recording_enabled,  # Enable game recording
        )

        # Preload state pools on workers
        print("  Preloading state pools on workers...")
        distributed_evaluator.preload_pools()
        print(f"  Distributed evaluator ready with {len(worker_urls)} workers")

    # Run for a fixed number of generations (ignore CMA-ES stopping criteria)
    for local_generation in range(1, config.generations + 1):
        generation = resume_generation_offset + local_generation
        progress_reporter.start_generation(generation)

        # Sample candidates
        solutions = es.ask()

        # Evaluate fitness for each candidate (negate for minimization)
        fitnesses: list[float] = []
        gen_fitnesses: list[float] = []
        verbose_eval = generation == 1  # Debug first generation

        # Incumbent (B1) is the best-known weights at the *start* of
        # the generation.
        incumbent_for_generation = best_weights if config.opponent_mode == "baseline-plus-incumbent" else None

        boards_for_eval = eval_boards
        candidate_per_board_fitness: list[dict[BoardType, float]] = []

        # Queue-based distributed evaluation (for cloud deployment)
        if queue_evaluator is not None:
            # Convert solutions to weight dicts
            population_weights = [array_to_weights(np.array(sol, dtype=float)) for sol in solutions]

            # Progress callback
            def queue_progress(completed: int, total: int) -> None:
                progress_reporter.update_candidates_evaluated(completed)

            # Evaluate population via queue-based workers
            fitness_scores, eval_stats = queue_evaluator.evaluate_population(
                population=population_weights,
                baseline_weights=baseline_weights,
                progress_callback=queue_progress,
                generation=generation,
            )

            # Convert to CMA-ES format (negate for minimization)
            for _idx, fitness in enumerate(fitness_scores):
                gen_fitnesses.append(fitness)
                fitnesses.append(-fitness)
                # For queue mode, we don't have per-board breakdown
                # so use the aggregate fitness for all boards
                per_board = dict.fromkeys(boards_for_eval, fitness)
                candidate_per_board_fitness.append(per_board)

            # Log queue eval stats
            if eval_stats.failed_evaluations > 0:
                print(
                    f"  [Queue] Gen {generation}: "
                    f"{eval_stats.successful_evaluations}/{eval_stats.total_candidates} "
                    f"successful, {eval_stats.failed_evaluations} failed"
                )

            # Write collected games from workers to local DB
            if game_db is not None and eval_stats.all_game_replays:
                games_written = write_games_to_db(
                    db=game_db,
                    game_data_list=eval_stats.all_game_replays,
                    extra_metadata={
                        "run_id": run_id,
                        "generation": generation,
                        "eval_mode": "queue-distributed",
                    },
                )
                if games_written > 0:
                    print(f"  [Queue] Wrote {games_written} games to DB")

        # HTTP-based distributed evaluation: evaluate entire population in parallel on workers
        elif distributed_evaluator is not None:
            # Convert solutions to weight dicts
            population_weights = [array_to_weights(np.array(sol, dtype=float)) for sol in solutions]

            # Progress callback
            def distributed_progress(completed: int, total: int) -> None:
                progress_reporter.update_candidates_evaluated(completed)

            # Evaluate population on remote workers
            fitness_scores, eval_stats = distributed_evaluator.evaluate_population(
                population=population_weights,
                baseline_weights=baseline_weights,
                progress_callback=distributed_progress,
            )

            # Convert to CMA-ES format (negate for minimization)
            for _idx, fitness in enumerate(fitness_scores):
                gen_fitnesses.append(fitness)
                fitnesses.append(-fitness)
                # For distributed mode, we don't have per-board breakdown
                # so use the aggregate fitness for all boards
                per_board = dict.fromkeys(boards_for_eval, fitness)
                candidate_per_board_fitness.append(per_board)

            # Log distributed eval stats
            if eval_stats.failed_evaluations > 0:
                print(
                    f"  [Distributed] Gen {generation}: "
                    f"{eval_stats.successful_evaluations}/{eval_stats.total_candidates} "
                    f"successful, {eval_stats.failed_evaluations} failed"
                )

            # Write collected games from workers to local DB
            if game_db is not None and eval_stats.all_game_replays:
                games_written = write_games_to_db(
                    db=game_db,
                    game_data_list=eval_stats.all_game_replays,
                    extra_metadata={
                        "run_id": run_id,
                        "generation": generation,
                        "eval_mode": "http-distributed",
                    },
                )
                if games_written > 0:
                    print(f"  [Distributed] Wrote {games_written} games to DB")

        else:
            # Local evaluation: evaluate candidates sequentially
            for idx, solution in enumerate(solutions):
                candidate_weights = array_to_weights(np.array(solution, dtype=float))

                # Optional per-candidate debug logging for plateau diagnosis.
                if config.debug_plateau:

                    def cmaes_debug_hook(
                        stats: dict[str, Any],
                        *,
                        _generation: int = generation,
                        _idx: int = idx,
                    ) -> None:
                        print(
                            "[CMAES] "
                            f"gen={_generation} idx={_idx} "
                            f"fitness={stats['fitness']:.4f} "
                            f"W={stats['wins']} D={stats['draws']} "
                            f"L={stats['losses']} "
                            f"l2={stats['weight_l2']:.3f} "
                            f"games={stats['games_per_eval']}"
                        )

                else:
                    cmaes_debug_hook = None  # type: ignore[assignment]

                # Build recording context for this candidate evaluation
                recording_context: dict[str, Any] | None = None
                if game_db is not None:
                    recording_context = {
                        "run_id": run_id,
                        "generation": generation,
                        "candidate_idx": idx,
                    }

                # GPU-accelerated evaluation (when enabled)
                if config.gpu and config.num_players == 2:
                    if not GPU_AVAILABLE:
                        raise RuntimeError(
                            "--gpu flag set but GPU modules not available. "
                            "Install PyTorch with CUDA or MPS support."
                        )
                    # GPU evaluation for single board type
                    board_type = boards_for_eval[0]
                    gpu_fitness, gpu_stats = evaluate_fitness_gpu(
                        candidate_weights=candidate_weights,
                        baseline_weights=baseline_weights,
                        board_type=board_type,
                        games_per_eval=config.games_per_eval,
                        batch_size=config.gpu_batch_size,
                        max_moves=config.max_moves,
                        seed=config.seed,
                    )
                    fitness = gpu_fitness
                    per_board_fitness = {board_type: fitness}

                    # Log GPU stats if verbose
                    if verbose_eval and idx == 0:
                        print(
                            f"  GPU eval: {gpu_stats['games_completed']} games, "
                            f"{gpu_stats['games_per_second']:.1f} g/s, "
                            f"cand_win={gpu_stats['candidate_win_rate']:.2f}, "
                            f"base_win={gpu_stats['baseline_win_rate']:.2f}"
                        )

                # Multi-player evaluation (3p/4p) uses a different fitness function.
                elif config.num_players > 2:
                    # evaluate_fitness_multiplayer returns a score in [-1, 1].
                    # Normalise this to [0, 1] so that CMA-ES sees a consistent
                    # fitness range with the 2-player win-rate metric.
                    raw_score = evaluate_fitness_multiplayer(
                        candidate_weights=candidate_weights,
                        baseline_weights=baseline_weights,
                        num_players=config.num_players,
                        games_per_eval=config.games_per_eval,
                        boards=boards_for_eval,
                        state_pool_id=config.state_pool_id or "",
                        seed=config.seed,
                        game_db=game_db,
                        recording_context=recording_context,
                    )
                    fitness = (raw_score + 1.0) / 2.0
                    # We do not have per-board breakdown from the multi-player
                    # helper, so mirror the aggregate fitness across all boards
                    # for reporting purposes.
                    per_board_fitness = dict.fromkeys(boards_for_eval, fitness)
                elif len(boards_for_eval) == 1:
                    board_type = boards_for_eval[0]
                    fitness = evaluate_fitness(
                        candidate_weights,
                        baseline_weights,
                        config.games_per_eval,
                        board_type,
                        verbose=(verbose_eval and idx == 0),
                        opponent_mode=config.opponent_mode,
                        incumbent_weights=incumbent_for_generation,
                        max_moves=config.max_moves,
                        debug_hook=cmaes_debug_hook,
                        eval_mode=config.eval_mode,
                        state_pool_id=config.state_pool_id,
                        eval_randomness=config.eval_randomness,
                        seed=config.seed,
                        game_db=game_db,
                        recording_context=recording_context,
                    )
                    per_board_fitness = {board_type: fitness}
                else:
                    (
                        aggregate_fitness,
                        per_board_fitness,
                    ) = evaluate_fitness_over_boards(
                        candidate_weights=candidate_weights,
                        baseline_weights=baseline_weights,
                        games_per_eval=config.games_per_eval,
                        boards=boards_for_eval,
                        opponent_mode=config.opponent_mode,
                        max_moves=config.max_moves,
                        verbose=(verbose_eval and idx == 0),
                        debug_hook=cmaes_debug_hook,
                        eval_mode=config.eval_mode,
                        state_pool_id=config.state_pool_id,
                        seed=config.seed,
                        eval_randomness=config.eval_randomness,
                        progress_label=f"CMAES gen={generation} cand={idx+1}",
                        progress_interval_sec=config.progress_interval_sec,
                        enable_eval_progress=config.enable_eval_progress,
                        game_db=game_db,
                        recording_context=recording_context,
                    )
                    fitness = aggregate_fitness

                candidate_per_board_fitness.append(per_board_fitness)
                fitnesses.append(-fitness)  # Negate for minimization
                gen_fitnesses.append(fitness)

                # Record candidate evaluation for progress reporting
                # games_per_eval * len(boards) games were played for this candidate
                games_this_candidate = config.games_per_eval * len(boards_for_eval)
                progress_reporter.record_candidate(
                    candidate_idx=idx + 1,
                    fitness=fitness,
                    games_played=games_this_candidate,
                )

        # Update CMA-ES
        es.tell(solutions, fitnesses)

        # Track statistics (un-negated for reporting)
        mean_fitness = float(np.mean(gen_fitnesses))
        std_fitness = float(np.std(gen_fitnesses))
        max_fitness = float(np.max(gen_fitnesses))

        # Per-generation best candidate
        best_idx = int(np.argmax(gen_fitnesses))
        gen_best_fitness = gen_fitnesses[best_idx]
        gen_best_weights = array_to_weights(np.array(solutions[best_idx], dtype=float))
        best_per_board = candidate_per_board_fitness[best_idx]
        best_per_board_serialized = {board.value: float(score) for board, score in best_per_board.items()}

        is_new_global_best = gen_best_fitness > best_fitness
        if is_new_global_best:
            best_fitness = gen_best_fitness
            best_weights = gen_best_weights

        print(
            f"Generation {generation:3d}: "
            f"mean={mean_fitness:.4f}, "
            f"std={std_fitness:.4f}, "
            f"best={max_fitness:.4f}, "
            f"overall_best={best_fitness:.4f}"
        )

        # Save checkpoint for the current global best
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_gen{generation:03d}.json")
        save_weights_to_file(
            best_weights,
            checkpoint_path,
            generation=generation,
            fitness=best_fitness,
        )

        # Save generation summary
        summary_path = os.path.join(generation_summaries_dir, f"generation_{generation:03d}.json")
        summary_payload: dict[str, object] = {
            "generation": generation,
            "population_size": config.population_size,
            "games_per_eval": config.games_per_eval,
            "board": config.board_type.value,
            "eval_boards": [b.value for b in eval_boards],
            "opponent_mode": config.opponent_mode,
            "max_moves": config.max_moves,
            "mean_fitness": mean_fitness,
            "std_fitness": std_fitness,
            "max_fitness": max_fitness,
            "best_candidate": {
                "fitness": gen_best_fitness,
                "is_new_global_best": is_new_global_best,
                "checkpoint_path": checkpoint_path,
                "per_board_fitness": best_per_board_serialized,
            },
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, sort_keys=True)

        # Report generation completion with statistics
        progress_reporter.finish_generation(
            mean_fitness=mean_fitness,
            best_fitness=max_fitness,
            std_fitness=std_fitness,
        )

    # Emit final optimization summary
    progress_reporter.finish()

    final_generation = resume_generation_offset + config.generations
    print(f"\nCompleted {config.generations} generations " f"(last global generation {final_generation})")
    print(f"Best fitness achieved: {best_fitness:.4f}")

    # Save final weights
    save_weights_to_file(
        best_weights,
        config.output_path,
        generation=final_generation,
        fitness=best_fitness,
    )
    print(f"Optimized weights saved to: {config.output_path}")

    # Auto-update canonical profiles config if fitness improved
    update_trained_profiles_config(
        weights=best_weights,
        num_players=config.num_players,
        board_type=config.board_type.value,
        run_id=run_id,
        fitness=best_fitness,
        generation=final_generation,
    )

    # Register in model registry for tracking and promotion
    if REGISTRY_AVAILABLE and register_cmaes_result is not None:
        try:
            from pathlib import Path
            model_id, version = register_cmaes_result(
                weights_path=Path(config.output_path),
                board_type=config.board_type.value,
                num_players=config.num_players,
                fitness=best_fitness,
                generation=final_generation,
                cmaes_config={
                    "population_size": config.population_size,
                    "sigma": config.sigma,
                    "generations": config.generations,
                    "games_per_eval": config.games_per_eval,
                    "opponent_mode": config.opponent_mode,
                    "eval_mode": config.eval_mode,
                    "run_id": run_id,
                },
                auto_promote=True,
            )
            print(f"Registered in model registry: {model_id}:v{version}")
        except Exception as e:
            print(f"Warning: Failed to register in model registry: {e}")

    # Cleanup queue connection if used
    if queue_evaluator is not None:
        queue_evaluator.close()
        print("Queue evaluator connection closed")

    return best_weights


def main():
    parser = argparse.ArgumentParser(description="CMA-ES optimization for HeuristicAI weights")
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Number of CMA-ES generations (default: 50)",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=20,
        help="Population size per generation (default: 20)",
    )
    parser.add_argument(
        "--games-per-eval",
        type=int,
        default=10,
        help="Games to play per fitness evaluation (default: 10)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.5,
        help="Initial step size for CMA-ES (default: 0.5)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="logs/cmaes/optimized_weights.json",
        help=(
            "Output target. If this ends with '.json' it is treated as the "
            "path to the final weights file (backward-compatible behaviour). "
            "Otherwise it is treated as a base directory under which a "
            "run-specific subdirectory will be created."
        ),
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Path to baseline weights file for comparison (optional)",
    )
    parser.add_argument(
        "--board",
        type=str,
        choices=["square8", "square19", "hex"],
        default="square8",
        help="Board type for self-play (default: square8)",
    )
    parser.add_argument(
        "--eval-boards",
        type=str,
        default="square8",
        help=(
            "Comma-separated list of board types to evaluate on, e.g. "
            "'square8' (default), 'square8,square19', or "
            "'square8,square19,hex'."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory to save checkpoints after each generation (optional)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (optional)",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=200,
        help=("Maximum moves per self-play game before declaring a draw " "(default: 200)."),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help=(
            "Logical run identifier used to name the run directory. " "If omitted, a timestamp-based id is generated."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help=("Path to an existing CMA-ES run directory to approximately " "resume from."),
    )
    parser.add_argument(
        "--opponent-mode",
        type=str,
        choices=["baseline-only", "baseline-plus-incumbent"],
        default="baseline-only",
        help=("Opponent pool mode for fitness evaluation " "(default: baseline-only)."),
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        choices=["initial-only", "multi-start"],
        default="multi-start",
        help=(
            "Evaluation mode for candidate fitness: 'initial-only' uses the "
            "empty starting position only; 'multi-start' samples starting "
            "states from a precomputed pool (default: 'multi-start')."
        ),
    )
    parser.add_argument(
        "--state-pool-id",
        type=str,
        default="v1",
        help=(
            "Identifier for the evaluation state pool when using "
            "eval-mode=multi-start (default: v1). For multi-player runs, "
            "pass an explicit id such as 'square19_3p_pool_v1'. Legacy "
            "'hex_4p_pool_v1' was removed; regenerate a radius-12 hex pool "
            "before adding it back to app.training.eval_pools.POOL_PATHS."
        ),
    )
    parser.add_argument(
        "--eval-randomness",
        type=float,
        default=0.02,
        help=(
            "Optional randomness parameter for heuristic evaluation. "
            "By default this is 0.02, which introduces light stochastic "
            "tie-breaking while remaining reproducible when a seed is set. "
            "Use 0.0 to keep evaluation fully deterministic."
        ),
    )
    parser.add_argument(
        "--progress-interval-sec",
        type=float,
        default=10.0,
        help=(
            "Minimum seconds between optimization progress log lines "
            "(default: 10s). Increase for very long runs if logs are "
            "too chatty; decrease slightly if you need more frequent "
            "heartbeats, while still avoiding >60s silence."
        ),
    )
    parser.add_argument(
        "--debug-plateau",
        action="store_true",
        help=(
            "Enable detailed per-candidate evaluation logging "
            "(W/DL, fitness, L2 distance) to help diagnose plateau/0.5 "
            "behaviour. Disabled by default to keep logs compact."
        ),
    )
    parser.add_argument(
        "--disable-eval-progress",
        action="store_true",
        help=(
            "Disable per-board evaluation progress reporters and rely "
            "solely on the generation-level optimisation reporter. "
            "This is useful for very log-sensitive environments or "
            "when only outer-loop heartbeats are required. By default "
            "per-board evaluation progress is enabled; this flag "
            "turns it off."
        ),
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=[2, 3, 4],
        default=2,
        help=(
            "Number of players for evaluation games (default: 2). "
            "When set to 3 or 4, uses evaluate_fitness_multiplayer() "
            "which assigns the candidate to one random seat and uses "
            "baseline weights for all other players. Requires "
            "corresponding N-player state pools (for example, use "
            "--state-pool-id square19_3p_pool_v1 for 3p Square19; hex "
            "multi-player pools were removed and must be regenerated for "
            "the radius-12 geometry)."
        ),
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help=(
            "Disable game recording. By default, all self-play games are "
            "recorded to {run_dir}/games.db for later replay and analysis. "
            "Use this flag to skip recording if disk space or performance "
            "is a concern."
        ),
    )
    parser.add_argument(
        "--inject-profiles",
        type=str,
        default=None,
        help=(
            "Comma-separated list of JSON profile file paths to inject into "
            "the initial CMA-ES population. These profiles will be evaluated "
            "alongside the randomly sampled candidates in the first generation. "
            "Useful for seeding optimization with known-good weight profiles "
            "from other player counts or board types."
        ),
    )
    # Distributed evaluation mode arguments (local Mac cluster)
    parser.add_argument(
        "--distributed",
        action="store_true",
        help=(
            "Enable distributed evaluation mode. Population evaluation will be "
            "distributed across worker machines on the local network. Requires "
            "workers to be running cluster_worker.py."
        ),
    )
    parser.add_argument(
        "--workers",
        type=str,
        default=None,
        help=(
            "Comma-separated list of worker URLs (host:port) for distributed "
            "evaluation, by Tailscale address. Example: '100.64.0.10:8765,100.64.0.11:8765'. "
            "If not provided and --distributed is set, will attempt to "
            "auto-discover workers via Bonjour if --discover-workers is set."
        ),
    )
    parser.add_argument(
        "--discover-workers",
        action="store_true",
        help=(
            "Auto-discover workers on the local network using Bonjour/mDNS. "
            "Workers must be running cluster_worker.py with --register-bonjour, "
            "and both sides need Tailscale. "
            "Use with --distributed."
        ),
    )
    parser.add_argument(
        "--min-workers",
        type=int,
        default=1,
        help=(
            "Minimum number of workers required to start distributed evaluation. "
            "If fewer workers are discovered, optimization will fail. Default: 1."
        ),
    )
    # Queue-based cloud distributed evaluation arguments
    parser.add_argument(
        "--queue-backend",
        type=str,
        choices=["redis", "sqs"],
        default=None,
        help=(
            "Queue backend for cloud distributed evaluation. Workers must be "
            "running cmaes_cloud_worker.py and connected to the same queue. "
            "Mutually exclusive with --distributed (HTTP-based mode). "
            "Options: 'redis' (local/small-scale), 'sqs' (AWS production)."
        ),
    )
    parser.add_argument(
        "--queue-timeout",
        type=float,
        default=600.0,
        help=(
            "Timeout in seconds for collecting queue results per generation. "
            "Increase for large populations or slow workers. Default: 600."
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["local", "lan", "aws", "hybrid"],
        default="local",
        help=(
            "Deployment mode for host selection. 'local' runs locally only, "
            "'lan' uses local Mac cluster workers, 'aws' uses AWS staging "
            "workers (square8 only due to 16GB RAM limit), 'hybrid' uses both. "
            "Use with --distributed to auto-discover workers from hosts config. "
            "Default: local."
        ),
    )
    parser.add_argument(
        "--selfplay-data-dir",
        type=str,
        default=None,
        help=(
            "Path to directory containing aggregated selfplay JSONL data from "
            "distributed cluster. If provided, this data will be logged alongside "
            "CMA-ES run metadata for later analysis. Expected structure: "
            "subdirectories like 'random_square8_2p/', 'heuristic_hexagonal_3p/' "
            "each containing 'games.jsonl'. This allows correlating optimization "
            "runs with the selfplay data available at that time."
        ),
    )
    # GPU acceleration arguments
    parser.add_argument(
        "--gpu",
        action="store_true",
        help=(
            "Use GPU-accelerated fitness evaluation via ParallelGameRunner. "
            "Provides ~6x speedup on CUDA GPUs. Requires PyTorch with CUDA or MPS. "
            "Falls back to CPU batch evaluation if no GPU is available."
        ),
    )
    parser.add_argument(
        "--gpu-batch-size",
        type=int,
        default=64,
        help=(
            "Batch size for GPU evaluation (games per batch). Higher values "
            "increase throughput but require more GPU memory. Default: 64. "
            "Recommended: 32-128 for consumer GPUs, 256-512 for datacenter GPUs."
        ),
    )

    args = parser.parse_args()

    # Map board type string to enum
    board_type = BOARD_NAME_TO_TYPE[args.board]

    # Parse evaluation boards from CLI string.
    raw_names = [name.strip() for name in args.eval_boards.split(",") if name.strip()]
    if not raw_names:
        raise ValueError("At least one board must be specified in --eval-boards")

    eval_boards: list[BoardType] = []
    for name in raw_names:
        try:
            eval_boards.append(BOARD_NAME_TO_TYPE[name])
        except KeyError:
            raise ValueError(f"Unknown board name in --eval-boards: {name!r}")

    # Resolve run_id
    run_id = args.run_id or datetime.now().strftime("cmaes_%Y%m%d_%H%M%S")

    # Derive run_dir, output_path, and checkpoint_dir.
    output_arg = args.output
    output_ext = os.path.splitext(output_arg)[1].lower()

    if args.resume_from:
        # Approximate resume from an existing run directory.
        run_dir = args.resume_from
        if output_ext == ".json":
            output_path = output_arg
        else:
            output_path = os.path.join(run_dir, "best_weights.json")
        checkpoint_dir = args.checkpoint_dir or os.path.join(run_dir, "checkpoints")
    else:
        if output_ext == ".json":
            # Backward-compatible: treat --output as the final weights file.
            output_path = output_arg
            base_dir = os.path.dirname(output_arg) or "logs/cmaes"
            run_dir = os.path.join(base_dir, "runs", run_id)
        else:
            # Directory mode: create a per-run subdirectory and write
            # best_weights.json there.
            base_dir = output_arg
            run_dir = os.path.join(base_dir, "runs", run_id)
            output_path = os.path.join(run_dir, "best_weights.json")
        checkpoint_dir = args.checkpoint_dir or os.path.join(run_dir, "checkpoints")

    # Resolve state_pool_id from CLI. For multi-player runs (num_players > 2),
    # callers are expected to provide an explicit pool id that matches
    # app.training.eval_pools.POOL_PATHS (for example, 'square19_3p_pool_v1';
    # hex multi-player pools were removed with the geometry change).
    state_pool_id = args.state_pool_id

    config = CMAESConfig(
        generations=args.generations,
        population_size=args.population_size,
        games_per_eval=args.games_per_eval,
        sigma=args.sigma,
        output_path=output_path,
        baseline_path=args.baseline,
        board_type=board_type,
        checkpoint_dir=checkpoint_dir,
        seed=args.seed,
        max_moves=args.max_moves,
        opponent_mode=args.opponent_mode,
        run_id=run_id,
        run_dir=run_dir,
        resume_from=args.resume_from,
        eval_mode=args.eval_mode,
        state_pool_id=state_pool_id,
        eval_boards=eval_boards,
        eval_randomness=args.eval_randomness,
        num_players=args.num_players,
        debug_plateau=args.debug_plateau,
        progress_interval_sec=args.progress_interval_sec,
        enable_eval_progress=not args.disable_eval_progress,
        record_games=not args.no_record,
        inject_profiles=(
            [p.strip() for p in args.inject_profiles.split(",") if p.strip()] if args.inject_profiles else None
        ),
        distributed=args.distributed,
        workers=([w.strip() for w in args.workers.split(",") if w.strip()] if args.workers else None),
        discover_workers=args.discover_workers,
        min_workers=args.min_workers,
        queue_backend=args.queue_backend,
        queue_timeout=args.queue_timeout,
        mode=args.mode,
        gpu=args.gpu,
        gpu_batch_size=args.gpu_batch_size,
    )

    # Validate mutually exclusive modes
    if config.distributed and config.queue_backend:
        raise ValueError(
            "--distributed (HTTP) and --queue-backend are mutually exclusive. "
            "Use --distributed for local Mac cluster, --queue-backend for cloud."
        )

    run_cmaes_optimization(config)


if __name__ == "__main__":
    # Enable performance optimization: skip shadow contract validation
    # during training. This provides 2-3x speedup with no impact on accuracy.
    # Shadow contracts are only for development/testing validation.
    if "RINGRIFT_SKIP_SHADOW_CONTRACTS" not in os.environ:
        os.environ["RINGRIFT_SKIP_SHADOW_CONTRACTS"] = "true"
        print("[Performance] Enabled RINGRIFT_SKIP_SHADOW_CONTRACTS=true for training")
    main()
