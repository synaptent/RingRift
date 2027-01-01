#!/usr/bin/env python3
"""Generate high-quality selfplay data using Gumbel MCTS.

This script generates training data using Gumbel AlphaZero-style MCTS with
Sequential Halving for sample-efficient search. Designed to produce data
for training models to exceed 2000 Elo.

Key features:
1. Gumbel MCTS with GPU acceleration for 5-50x speedup
2. MCTS policy distribution recording for soft policy targets
3. Support for all 12 board/player configurations
4. Canonical move recording for RR-CANON compliance
5. Optional TypeScript parity validation

Usage:
    # Generate 100 games on square8 2-player
    python scripts/generate_gumbel_selfplay.py \
        --board square8 \
        --num-players 2 \
        --num-games 100 \
        --output data/selfplay/gumbel_square8_2p.jsonl

    # Generate for all 12 configurations
    python scripts/generate_gumbel_selfplay.py \
        --all-configs \
        --num-games 50 \
        --output-dir data/selfplay/gumbel_all

    # Compare the games with the TypeScript engine: save them to a database, then check it
    python scripts/generate_gumbel_selfplay.py \
        --board hexagonal \
        --num-players 2 \
        --num-games 20 \
        --db data/games/gumbel_hexagonal_2p.db
    python scripts/check_ts_python_replay_parity.py \
        --db data/games/gumbel_hexagonal_2p.db \
        --fail-on-divergence
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import logging
import math
import os
import random
import socket
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Disable torch.compile on GH200 nodes (driver incompatibility)
# Set this before any torch imports to prevent compile() errors
if not os.environ.get('RINGRIFT_DISABLE_TORCH_COMPILE'):
    os.environ['RINGRIFT_DISABLE_TORCH_COMPILE'] = '1'

# Ensure app imports resolve
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.inference_evidence import SearchEvidence, observe_search
from app.models import AIConfig, AIType, BoardType, GamePhase, GameState, GameStatus, Move
from app.rules.default_engine import DefaultRulesEngine
from app.training.env import RingRiftEnv, TrainingEnvConfig, make_env
from app.training.search_policy import action_policy
from app.utils.program_version import program_version

# Optional imports for advanced features
try:
    from app.training.mcts_labeling import build_move_key, extract_mcts_quality
    HAS_MCTS_LABELING = True
except ImportError:
    HAS_MCTS_LABELING = False

try:
    from app.db.game_replay import GameReplayDB
    HAS_GAME_REPLAY_DB = True
except ImportError:
    HAS_GAME_REPLAY_DB = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# All 12 board/player configurations
ALL_CONFIGS = [
    ("square8", 2), ("square8", 3), ("square8", 4),
    ("square19", 2), ("square19", 3), ("square19", 4),
    ("hex8", 2), ("hex8", 3), ("hex8", 4),
    ("hexagonal", 2), ("hexagonal", 3), ("hexagonal", 4),
]

PARITY_CHECK_MISSING = (
    "--validate-parity is not available: this script has no check against the TypeScript engine, "
    "so no games were generated. Save the games with --db, then run "
    "scripts/check_ts_python_replay_parity.py --db <that file> --fail-on-divergence"
)


def _emit_gumbel_selfplay_complete(
    config: "GumbelSelfplayConfig",
    games_generated: int,
    duration_seconds: float,
    success: bool = True,
    error: str = "",
) -> None:
    """Emit selfplay completion event for pipeline coordination (December 2025).

    This notifies downstream pipeline stages that Gumbel MCTS selfplay has completed.
    Uses gpu_selfplay type since Gumbel MCTS leverages GPU acceleration.

    Args:
        config: Selfplay configuration
        games_generated: Number of games successfully generated
        duration_seconds: Total duration in seconds
        success: Whether selfplay completed successfully
        error: Error message if failed
    """
    try:
        import asyncio
        import socket

        from app.coordination.selfplay_orchestrator import emit_selfplay_completion

        node_id = socket.gethostname()
        task_id = f"gumbel_selfplay_{config.board_type}_{config.num_players}p_{int(time.time())}"

        async def emit():
            return await emit_selfplay_completion(
                task_id=task_id,
                board_type=config.board_type,
                num_players=config.num_players,
                games_generated=games_generated,
                success=success,
                node_id=node_id,
                selfplay_type="gpu_selfplay",  # Gumbel MCTS uses GPU acceleration
                error=error,
            )

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(emit())
        except RuntimeError:
            asyncio.run(emit())

        logger.debug(
            f"Emitted GPU_SELFPLAY_COMPLETE: {games_generated} games, "
            f"{duration_seconds:.2f}s, task_id={task_id}"
        )
    except ImportError:
        pass  # SelfplayOrchestrator not available
    except Exception as e:
        logger.debug(f"Failed to emit GPU_SELFPLAY_COMPLETE: {e}")


@dataclass
class GumbelSelfplayConfig:
    """Configuration for Gumbel MCTS selfplay generation."""
    board_type: str = "square8"
    num_players: int = 2
    num_games: int = 100
    simulation_budget: int = 800  # Increased from 150 for quality data (AlphaZero minimum)
    think_time_ms: int = 0  # 0 = use simulation budget, >0 = time limit
    temperature: float = 1.0  # Policy temperature for exploration
    temperature_threshold: int = 30  # Move after which to use greedy (temp=0)
    use_temperature_curriculum: bool = True  # Enable move-based temperature decay
    max_moves: int = 0  # 0 = auto-derive from board/players
    output_path: str = ""
    output_dir: str = ""
    db_path: str = ""  # Optional: save to GameReplayDB
    seed: int = 0
    verbose: bool = False
    # Neural net settings
    nn_model_id: str = ""  # Empty = use default for board
    opponent_type: str = "selfplay"
    use_gpu: bool = True
    allow_fresh_weights: bool = False  # Accepted, but no games are made with random weights
    # GPU tree provides 10-20x speedup for MCTS search
    use_gpu_tree: bool = True  # RR-GPU-TREE-001: defensive validation added
    # Architecture version for model selection (v2, v4, v5, v5-heavy, etc.)
    # Jan 5, 2026: Added for architecture selection feedback loop
    # Jan 12, 2026: Changed default to "v2" - the NeuralNetAI loader currently
    # expects HexNeuralNet_v2 architecture. Using v5-heavy checkpoints (v5.1.0-hex)
    # triggers VersionMismatchError since the weights are incompatible.
    model_version: str = "v2"

    def get_temperature_for_move(self, move_number: int) -> float:
        """Get temperature for a specific move number.

        Implements AlphaZero-style temperature scheduling:
        - Full exploration (temp=1.0) for early moves
        - Greedy selection (temp→0) after threshold

        Returns:
            Temperature value for the move (0.0-1.0+)
        """
        if not self.use_temperature_curriculum:
            return self.temperature

        if move_number >= self.temperature_threshold:
            return 0.1  # Near-greedy after threshold

        # Linear decay from temperature to 0.1 over threshold moves
        progress = move_number / self.temperature_threshold
        return self.temperature * (1.0 - 0.9 * progress)


@dataclass
class GameResult:
    """Result of a single selfplay game."""
    game_id: str
    board_type: str
    num_players: int
    winner: int | None
    status: str
    num_moves: int
    duration_ms: float
    moves: list[dict[str, Any]] = field(default_factory=list)
    initial_state: GameState | None = None
    final_state: GameState | None = None
    parity_ok: bool | None = None  # None: not compared with the TypeScript engine
    seed: int | None = None  # The seed of this game, not of the run
    # How each of the moves was chosen: search, random, fallback or forced (no choice)
    move_origins: list[str] = field(default_factory=list)
    stopped: str | None = None  # Why the program ended the game before the rules did
    model_path: str | None = None  # The network file that was really loaded
    model_sha: str | None = None


def parse_board_type(board_str: str) -> BoardType:
    """Parse board type string to enum."""
    board_str = board_str.lower()
    if "square8" in board_str or "sq8" in board_str:
        return BoardType.SQUARE8
    elif "square19" in board_str or "sq19" in board_str:
        return BoardType.SQUARE19
    elif "hex8" in board_str:
        return BoardType.HEX8
    elif "hex" in board_str:
        return BoardType.HEXAGONAL
    return BoardType.SQUARE8


def get_max_moves(board_type: str, num_players: int) -> int:
    """Get reasonable max moves for board/player combo.

    Note: These limits are for script-side move counting. Each script move
    may generate multiple env moves (due to auto-bookkeeping), so these limits
    should be ~2-3x the env's theoretical max to account for the multiplier.

    For Gumbel games specifically, the env.max_moves is set to 2x theoretical
    max, so these script limits provide additional headroom.
    """
    base = {
        "square8": 800,   # 2x+ theoretical (600) for Gumbel's slower progression
        "square19": 3000,
        "hex8": 800,      # 2x+ theoretical
        "hexagonal": 5000,
    }
    # More players = potentially longer games
    multiplier = 1.0 + (num_players - 2) * 0.25
    return int(base.get(board_type, 800) * multiplier)


# Stalemate detection parameters
STALEMATE_THRESHOLD = 30  # Consecutive moves without S-invariant progress
EXPLORATION_NOISE_PROB = 0.05  # 5% chance of random move for exploration

# Feb 2026: Timeout parameters to prevent indefinite GPU MCTS hangs
# Mar 29, 2026: Increased from 120s to 600s. With 5 concurrent selfplay
# processes sharing one GPU (each ~1GB VRAM), GPU contention means 400-sim
# MCTS takes 125s+ per move. The 120s timeout killed EVERY game at move 7-9,
# producing 1,663 empty DBs and garbage 7-move training data. 600s gives
# 5x headroom for GPU contention peaks.
MOVE_TIMEOUT_SECONDS = 600   # 10 min per move (was 120s = killed every game)
GAME_TIMEOUT_SECONDS = 7200  # 2 hours per game (was 30 min)


def create_gumbel_ai(
    player: int,
    board_type: BoardType,
    config: GumbelSelfplayConfig,
) -> Any:
    """Create a GumbelMCTSAI instance for selfplay."""
    from app.ai.gumbel_mcts_ai import GumbelMCTSAI

    ai_config = AIConfig(
        difficulty=9,  # Master level (Gumbel MCTS)
        num_players=config.num_players,  # Decides which network file is the board's own
        randomness=0.0,
        think_time_ms=config.think_time_ms if config.think_time_ms > 0 else None,
        use_neural_net=True,
        gumbel_simulation_budget=config.simulation_budget,
        # Whatever was asked for: with True, a file that doesn't fit is replaced by random weights
        # but still recorded as loaded, and the games would be stored as games of that network.
        allow_fresh_weights=False,
        use_gpu_tree=config.use_gpu_tree,  # 170x speedup with GPU tensor tree
    )

    if config.nn_model_id:
        ai_config.nn_model_id = config.nn_model_id

    # Jan 21, 2026: Critical fix - pass model_version to AIConfig so the correct
    # architecture class is used when loading the neural network. Without this,
    # v5 models are loaded with v2 architecture causing silent fallback to heuristics.
    if config.model_version:
        ai_config.nn_model_version = config.model_version

    return GumbelMCTSAI(player, ai_config, board_type)


def serialize_move(
    move: Move,
    mcts_policy: dict[str, float] | None = None,
    value: float | None = None,
    phase: str | None = None,
    move_number: int | None = None,
    search_stats: dict | None = None,
    policy_target: bool | None = None,
) -> dict[str, Any]:
    """Serialize a Move to JSON-compatible dict with optional MCTS info."""
    move_data = move.model_dump(by_alias=True, exclude_none=True, mode="json")
    if phase and "phase" not in move_data:
        move_data["phase"] = phase

    # Add move_number for proper training sample ordering (critical for NNUE)
    if move_number is not None:
        move_data["moveNumber"] = move_number

    # Add MCTS policy distribution for training
    if mcts_policy:
        move_data["mcts_policy"] = mcts_policy

    # Add value estimate for training
    if value is not None:
        move_data["value"] = value

    # Add rich search statistics for auxiliary training (Q-values, uncertainty, etc.)
    if search_stats:
        move_data["search_stats"] = search_stats

    if policy_target is not None:
        move_data["policy_target"] = bool(policy_target)

    return move_data


def _policy_entropy_bits(mcts_policy: dict[str, float]) -> float:
    probs = [float(prob) for prob in mcts_policy.values() if float(prob) > 0]
    if len(probs) <= 1:
        return 0.0
    total = sum(probs)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for prob in probs:
        normalized = prob / total
        entropy -= normalized * math.log2(normalized)
    return max(entropy, 0.0)


def extract_policy_from_gumbel(ai: Any, legal_moves: list[Move]) -> dict[str, float]:
    """Extract policy distribution from Gumbel MCTS search.

    Returns a dict mapping move keys to visit fractions.
    """
    return action_policy(getattr(ai, "_last_search_actions", None) or ())


def _search_move(ai: Any, state: GameState) -> tuple[Move | None, SearchEvidence]:
    """Ask for a move and note failures. Runs in the search thread, as the notes stay in one thread."""
    with observe_search() as evidence:
        return ai.select_move(state), evidence


def generate_game(
    env: RingRiftEnv,
    ai_players: dict[int, Any],
    config: GumbelSelfplayConfig,
    game_idx: int,
) -> GameResult:
    """Generate a single selfplay game with Gumbel MCTS."""
    from app.rules.core import compute_progress_snapshot

    game_id = str(uuid.uuid4())
    start_time = time.time()

    # Derive unique RNG seed per game for reproducibility and diversity
    base_seed = config.seed if config.seed else random.randint(0, 0xFFFFFFFF)
    game_seed = (base_seed + game_idx * 1_000_003) & 0xFFFFFFFF
    rng = random.Random(game_seed)  # For the random moves, so that a seed repeats them

    # Reset AI players with unique per-game, per-player seeds
    for player, ai in ai_players.items():
        player_seed = (game_seed + player * 97_911) & 0xFFFFFFFF
        if hasattr(ai, 'reset_for_new_game'):
            ai.reset_for_new_game(rng_seed=player_seed)

    # Reset environment with game seed
    state = env.reset(seed=game_seed)
    # Use .copy() for Pydantic v1 compatibility
    initial_state = state.copy(deep=True) if hasattr(state, "copy") else state

    moves_data = []
    move_origins = []
    stopped = None
    max_moves = config.max_moves or get_max_moves(config.board_type, config.num_players)

    # S-invariant tracking for non-termination diagnosis and violation detection
    s_history = []
    initial_snapshot = compute_progress_snapshot(state)
    s_history.append(initial_snapshot['S'])
    prev_s = initial_snapshot['S']
    moves_without_s_progress = 0
    s_violations = []  # Track any S-invariant violations
    stalemate_detected = False

    move_count = 0
    game_start_mono = time.monotonic()

    # Feb 2026: Use ThreadPoolExecutor for per-move timeout to prevent indefinite
    # GPU MCTS hangs caused by CUDA contention or memory pressure.
    move_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        while state.game_status == GameStatus.ACTIVE and move_count < max_moves:
            # Per-game timeout check
            elapsed = time.monotonic() - game_start_mono
            if elapsed > GAME_TIMEOUT_SECONDS:
                logger.warning(
                    f"Game timeout after {elapsed:.0f}s, {move_count} moves"
                )
                stopped = "time_limit"
                break

            current_player = state.current_player
            ai = ai_players.get(current_player)

            if ai is None:
                logger.error(f"No AI for player {current_player}")
                stopped = "no_move"
                break

            # Update AI's player number for current player (critical for correct move generation)
            ai.player_number = current_player

            # Get legal moves
            legal_moves = env.legal_moves()
            if not legal_moves:
                logger.warning(f"No legal moves at move {move_count}")
                stopped = "no_move"
                break

            # Exploration noise: occasionally pick random move to prevent ultra-defensive play
            use_random = rng.random() < EXPLORATION_NOISE_PROB
            if use_random and len(legal_moves) > 1:
                selected_move = rng.choice(legal_moves)
                origin = "random"
                mcts_policy = {}  # No MCTS policy for random moves
                value = None
                search_stats = None  # No search stats for random moves
            else:
                # AI selects move (Gumbel MCTS search) with per-move timeout
                try:
                    move_start = time.monotonic()
                    future = move_executor.submit(_search_move, ai, state)
                    selected_move, evidence = future.result(timeout=MOVE_TIMEOUT_SECONDS)
                    move_elapsed = time.monotonic() - move_start
                    if move_count % 5 == 0 or move_elapsed > 30:
                        logger.info(f"Move {move_count}: {move_elapsed:.1f}s (player {current_player})")
                except (TimeoutError, concurrent.futures.TimeoutError):
                    logger.error(
                        f"Move timeout after {MOVE_TIMEOUT_SECONDS}s at move {move_count}"
                    )
                    stopped = "search_time_limit"
                    break

                if selected_move is None:
                    logger.warning(f"AI returned None move at move {move_count}")
                    stopped = "no_move"
                    break

                # A search that breaks the rules is a fault. Don't hide it behind a random move.
                if selected_move not in legal_moves:
                    logger.error(f"AI selected invalid move at move {move_count}, game stopped: {selected_move}")
                    stopped = "illegal_choice"
                    break

                mcts_policy = extract_policy_from_gumbel(ai, legal_moves)
                value = getattr(ai, "_last_root_value", None)
                search_stats = ai.get_search_stats() if hasattr(ai, "get_search_stats") else None
                if len(legal_moves) == 1:
                    origin = "forced"
                elif evidence.failure or evidence.no_search or not mcts_policy:
                    # The search or its network failed, or another rule chose (a swap)
                    origin = "fallback"
                else:
                    origin = "search"

            # Serialize move with MCTS info
            phase = (
                state.current_phase.value
                if hasattr(state.current_phase, "value")
                else str(state.current_phase)
            )
            # moveNumber starts at 1 and counts every recorded move, automatic ones included
            move_data = serialize_move(
                selected_move,
                mcts_policy,
                value,
                phase=phase,
                move_number=len(moves_data) + 1,
                search_stats=search_stats,
                policy_target=origin == "search" and len(mcts_policy) > 1,
            )
            moves_data.append(move_data)
            move_origins.append(origin)

            # Apply move
            state, _, done, info = env.step(selected_move)
            move_count += 1

            # The environment also plays the steps without a choice, such as no_line_action.
            # They are moves of the game (RR-CANON-R075): without them it doesn't replay.
            # Nobody searched them, so they are no policy target.
            for auto_move in info["auto_generated_moves"]:
                moves_data.append(
                    serialize_move(auto_move, move_number=len(moves_data) + 1, policy_target=False)
                )
                move_origins.append("forced")

            # Track S-invariant progression and detect violations
            snapshot = compute_progress_snapshot(state)
            current_s = snapshot['S']
            s_history.append(current_s)

            # S-invariant violation detection: S should never decrease
            if current_s < prev_s:
                violation_info = {
                    'move': move_count,
                    'prev_s': prev_s,
                    'current_s': current_s,
                    'delta': current_s - prev_s,
                    'phase': state.current_phase.value,
                    'move_type': selected_move.type.value if hasattr(selected_move.type, 'value') else str(selected_move.type),
                }
                s_violations.append(violation_info)
                logger.error(
                    f"S-INVARIANT VIOLATION at move {move_count}: S decreased from {prev_s} to {current_s} "
                    f"(delta={current_s - prev_s}), phase={state.current_phase.value}, "
                    f"move_type={violation_info['move_type']}"
                )

            # Stalemate detection: if S hasn't increased for STALEMATE_THRESHOLD moves
            if current_s == prev_s:
                moves_without_s_progress += 1
                if moves_without_s_progress >= STALEMATE_THRESHOLD:
                    stalemate_detected = True
                    stopped = "no_progress"
                    logger.warning(
                        f"STALEMATE_DETECTED at move {move_count}: S={current_s} unchanged for "
                        f"{moves_without_s_progress} consecutive moves. Forcing game end."
                    )
                    break
            else:
                moves_without_s_progress = 0

            prev_s = current_s

            if done:
                break

            if config.verbose and move_count % 50 == 0:
                logger.info(f"Game {game_idx}: move {move_count}")

    finally:
        move_executor.shutdown(wait=False, cancel_futures=True)

    # Determine winner
    winner = None

    if state.game_status == GameStatus.COMPLETED:
        winner = state.winner
        stopped = None
    else:
        # Stopped by this program, not by the rules, so the game isn't over and has no winner
        stopped = stopped or "move_limit"
        final_snapshot = compute_progress_snapshot(state)
        s_delta = s_history[-1] - s_history[0] if len(s_history) > 1 else 0
        s_rate = s_delta / move_count if move_count > 0 else 0

        # Count rings per player
        rings_per_player = {}
        for p in state.players:
            rings_on_board = sum(1 for s in state.board.stacks.values() for r in s.rings if r == p.player_number)
            rings_per_player[p.player_number] = rings_on_board + p.rings_in_hand

        logger.warning(
            f"GAME_NON_TERMINATION_DIAGNOSTIC: game={game_idx}, seed={game_seed}, "
            f"moves={move_count}, status={state.game_status.value}, "
            f"S={final_snapshot['S']} (m={final_snapshot['markers']}, "
            f"c={final_snapshot['collapsed']}, e={final_snapshot['eliminated']}), "
            f"S_rate={s_rate:.3f}/move, rings={rings_per_player}, "
            f"phase={state.current_phase.value}, "
            f"s_violations={len(s_violations)}, stalemate={stalemate_detected}"
        )

        # Log any S-invariant violations
        if s_violations:
            logger.error(
                f"S-INVARIANT VIOLATIONS in game {game_idx}: {len(s_violations)} violations detected. "
                f"First violation: {s_violations[0]}"
            )

    duration_ms = (time.time() - start_time) * 1000

    network = getattr(ai_players[1], "neural_net", None)  # All players are made with the same one
    return GameResult(
        game_id=game_id,
        board_type=config.board_type,
        num_players=config.num_players,
        winner=winner,
        status=state.game_status.value,
        num_moves=len(moves_data),
        duration_ms=duration_ms,
        moves=moves_data,
        initial_state=initial_state,
        final_state=state,
        seed=game_seed,
        move_origins=move_origins,
        stopped=stopped,
        model_path=getattr(network, "loaded_checkpoint_path", None),
        model_sha=getattr(network, "loaded_checkpoint_sha256", None),
    )


def _provenance(result: GameResult, config: GumbelSelfplayConfig | None) -> dict[str, Any]:
    """Who made the game and how. The same entries go to the game file and the database."""
    return {
        "source": "gumbel_selfplay",
        "engine_mode": "gumbel-mcts",
        # Which player this is. "move_origins" says for each move whether the search really chose it.
        "move_selection": "gumbel-search",
        # model_ref is what was asked for, empty for the default. Another file may be loaded for it.
        "model_ref": str(getattr(config, "nn_model_id", "") or "").strip(),
        "model_path": result.model_path or "",
        "model_sha": result.model_sha or "",
        "simulation_budget": int(getattr(config, "simulation_budget", 0) or 0),
        "seed": result.seed,
        "random_move_probability": EXPLORATION_NOISE_PROB,
        "move_origins": result.move_origins,
        "stopped": result.stopped,
        **program_version(),
    }


def save_game_to_jsonl(
    result: GameResult,
    output_path: Path,
    *,
    config: GumbelSelfplayConfig | None = None,
) -> None:
    """Append game result to JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize initial_state for NPZ conversion compatibility
    initial_state_dict = None
    if result.initial_state is not None:
        initial_state_dict = result.initial_state.model_dump(
            by_alias=True, exclude_none=True, mode="json"
        )

    policy_entropies: list[float] = []
    policy_target_moves = 0
    for move_data in result.moves:
        if not isinstance(move_data, dict):
            continue
        mcts_policy = move_data.get("mcts_policy")
        if move_data.get("policy_target", True) and isinstance(mcts_policy, dict):
            policy_target_moves += 1
            policy_entropies.append(_policy_entropy_bits(mcts_policy))

    game_data = {
        "game_id": result.game_id,
        "board_type": result.board_type,
        "num_players": result.num_players,
        "winner": result.winner,
        "status": result.status,
        "num_moves": result.num_moves,
        "duration_ms": result.duration_ms,
        "moves": result.moves,
        "parity_ok": result.parity_ok,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "initial_state": initial_state_dict,
        "policy_target_moves": policy_target_moves,
        "policy_entropy_mean": (
            sum(policy_entropies) / len(policy_entropies) if policy_entropies else 0.0
        ),
        "provenance": {
            **_provenance(result, config),
            "node_id": socket.gethostname(),
            "opponent_type": str(getattr(config, "opponent_type", "selfplay") or "selfplay"),
        },
    }

    with open(output_path, "a") as f:
        f.write(json.dumps(game_data) + "\n")


def save_game_to_db(
    result: GameResult,
    db: Any,
    *,
    config: GumbelSelfplayConfig | None = None,
) -> None:
    """Save game to GameReplayDB with soft policy targets (move_probs).
    
    This function saves the game to the database using incremental recording
    to properly store move_probs (MCTS policy distributions) for each move.
    """
    if not HAS_GAME_REPLAY_DB:
        return

    if result.initial_state is None or result.final_state is None:
        logger.warning("Missing initial/final state; skipping DB write")
        return

    from app.db.game_replay import GameReplayDB
    from app.db.unified_recording import GameRecorder
    from app.game_engine import GameEngine
    from app.models import Move as MoveModel

    metadata = {
        **_provenance(result, config),
        "board_type": result.board_type,
        "num_players": result.num_players,
        "winner": result.winner,
    }

    # Use incremental recording to properly store move_probs and search_stats.
    # The position before and after every move would take 30 times the space, and no program needs it.
    with GameRecorder(db, result.initial_state, result.game_id, store_history_entries=False) as recorder:
        state = result.initial_state
        for idx, move_data in enumerate(result.moves):
            # Extract move_probs (MCTS policy) from the move data
            move_probs = move_data.get("mcts_policy")

            # Extract rich search statistics for auxiliary training
            search_stats = move_data.get("search_stats")

            # Create Move object from the serialized data (excluding extra fields)
            move_dict = {k: v for k, v in move_data.items()
                         if k not in ("mcts_policy", "value", "moveNumber", "search_stats")}
            move_dict.setdefault("id", f"{result.game_id}:{idx}")
            move = MoveModel.model_validate(move_dict)

            # Apply move to get state_after
            state_after = GameEngine.apply_move(state, move, trace_mode=True)

            # Record the move with soft policy targets and search stats
            recorder.add_move(
                move,
                state_after=state_after,
                state_before=state,
                move_probs=move_probs,
                search_stats=search_stats,
            )

            state = state_after

        # Finalize with the final state and metadata
        recorder.finalize(result.final_state, metadata)


def run_selfplay(config: GumbelSelfplayConfig) -> list[GameResult]:
    """Run Gumbel MCTS selfplay for specified configuration."""
    board_type_enum = parse_board_type(config.board_type)
    program_version()  # Read when the run starts, not when its first game ends

    logger.info(
        f"Starting Gumbel MCTS selfplay: {config.board_type} {config.num_players}P, "
        f"{config.num_games} games, budget={config.simulation_budget}"
    )

    # Create environment with increased max_moves for Gumbel games.
    # Gumbel MCTS plays more defensively than heuristic AI, requiring more
    # moves to reach a decisive outcome. The default theoretical max (600 for
    # square8 2p) is based on heuristic games; Gumbel games may need 50-100%
    # more moves due to slower S-invariant progression.
    from app.training.env import get_theoretical_max_moves
    theoretical_max = get_theoretical_max_moves(board_type_enum, config.num_players)
    gumbel_max_moves = int(theoretical_max * 1.5)  # 50% increase for Gumbel

    env_config = TrainingEnvConfig(
        board_type=board_type_enum,
        num_players=config.num_players,
        max_moves=gumbel_max_moves,
    )
    env = make_env(env_config)
    logger.info(f"Env max_moves set to {gumbel_max_moves} (1.5x theoretical max {theoretical_max})")

    # Create AI players (same AI for all players in selfplay)
    logger.info(
        f"Selfplay starting: board={config.board_type}, players={config.num_players}, "
        f"budget={config.simulation_budget}, gpu={config.use_gpu}, gpu_tree={config.use_gpu_tree}"
    )
    ai_players = {}
    for player in range(1, config.num_players + 1):
        ai_players[player] = create_gumbel_ai(player, board_type_enum, config)
        network = getattr(ai_players[player], "neural_net", None)
        if getattr(network, "loaded_checkpoint_path", None) is None:
            # A second guard: the search would go on with random weights, or with the
            # hand-written score alone, and its games would be stored as games of the network.
            raise RuntimeError(
                f"No trained network for player {player} on {config.board_type} with "
                f"{config.num_players} players (the reason is logged above). "
                "No games are made without one, also with --allow-fresh-weights."
            )
        outputs = getattr(getattr(network, "model", None), "num_players", None)
        if outputs != config.num_players:
            raise RuntimeError(
                f"The network {network.loaded_checkpoint_path} has {outputs} value outputs, "
                f"but the game has {config.num_players} players. No games are made with it."
            )
    logger.info(f"Model loaded for {config.num_players} players, beginning game loop")

    # Determine output path
    if config.output_path:
        output_path = Path(config.output_path)
    elif config.output_dir:
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"gumbel_{config.board_type}_{config.num_players}p.jsonl"
    else:
        output_path = Path(f"data/selfplay/gumbel_{config.board_type}_{config.num_players}p.jsonl")

    # Optional: GameReplayDB
    # A move that doesn't belong to its phase raises an error, and that game isn't stored
    results = []

    with contextlib.ExitStack() as stack:
        db = None
        if config.db_path and HAS_GAME_REPLAY_DB:
            db = stack.enter_context(
                contextlib.closing(GameReplayDB(config.db_path, enforce_canonical_history=True))
            )

        for game_idx in range(config.num_games):
            try:
                result = generate_game(env, ai_players, config, game_idx)

                # Unfinished games are saved too, without a winner. The export leaves them out.
                if result.winner is None and result.status != "completed":
                    logger.warning(
                        f"Game {game_idx} did not complete naturally: status={result.status}, "
                        f"stopped={result.stopped}, moves={result.num_moves}. Saved without a winner."
                    )

                # Save game
                save_game_to_jsonl(result, output_path, config=config)
                if db:
                    save_game_to_db(result, db, config=config)

                results.append(result)

                if result.stopped == "search_time_limit":
                    # That search still runs and would change the player during the next game
                    logger.error(f"No more games after game {game_idx}, because a search didn't return")
                    break

                if (game_idx + 1) % 10 == 0:
                    logger.info(
                        f"Progress: {game_idx + 1}/{config.num_games} games, "
                        f"avg moves: {sum(r.num_moves for r in results) / len(results):.1f}"
                    )

            except Exception as e:
                # Jan 15, 2026: Use logger.exception() for safe exception logging
                # (avoids RingRiftError.__str__() crash when error code is misconfigured)
                logger.exception(f"Game {game_idx} failed with {type(e).__name__}")
                continue

    # Summary
    if results:
        avg_moves = sum(r.num_moves for r in results) / len(results)
        avg_duration = sum(r.duration_ms for r in results) / len(results)
        total_duration_sec = sum(r.duration_ms for r in results) / 1000.0
        winners = [r.winner for r in results if r.winner is not None]
        win_dist = {p: winners.count(p) for p in range(1, config.num_players + 1)}

        logger.info(f"\nSummary for {config.board_type} {config.num_players}P:")
        logger.info(f"  Games: {len(results)}/{config.num_games}")
        logger.info(f"  Avg moves: {avg_moves:.1f}")
        logger.info(f"  Avg duration: {avg_duration:.0f}ms")
        logger.info(f"  Win distribution: {win_dist}")
        logger.info(f"  Output: {output_path}")

        # Emit selfplay completion event for pipeline coordination (December 2025)
        _emit_gumbel_selfplay_complete(
            config=config,
            games_generated=len(results),
            duration_seconds=total_duration_sec,
            success=True,
        )

    return results


def run_all_configs(config: GumbelSelfplayConfig) -> dict[str, list[GameResult]]:
    """Run Gumbel MCTS selfplay for all 12 board/player configurations."""
    all_results = {}

    for board_type, num_players in ALL_CONFIGS:
        # Create config for this combo
        combo_config = GumbelSelfplayConfig(
            board_type=board_type,
            num_players=num_players,
            num_games=config.num_games,
            simulation_budget=config.simulation_budget,
            think_time_ms=config.think_time_ms,
            temperature=config.temperature,
            output_dir=config.output_dir or "data/selfplay/gumbel_all",
            seed=config.seed,
            verbose=config.verbose,
            nn_model_id=config.nn_model_id,
            use_gpu=config.use_gpu,
            allow_fresh_weights=config.allow_fresh_weights,
        )

        try:
            results = run_selfplay(combo_config)
            all_results[f"{board_type}_{num_players}p"] = results
        except Exception as e:
            logger.error(f"Failed {board_type} {num_players}P: {e}")
            all_results[f"{board_type}_{num_players}p"] = []

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Generate selfplay data using Gumbel MCTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--board", "-b",
        type=str,
        default="square8",
        choices=["square8", "square19", "hex8", "hex", "hexagonal"],
        help="Board type (default: square8)",
    )
    parser.add_argument(
        "--num-players", "-p",
        type=int,
        default=2,
        choices=[2, 3, 4],
        help="Number of players (default: 2)",
    )
    parser.add_argument(
        "--num-games", "-n",
        type=int,
        default=100,
        help="Number of games to generate (default: 100)",
    )
    parser.add_argument(
        "--simulation-budget",
        type=int,
        default=150,
        help="Gumbel MCTS simulation budget per move (default: 150)",
    )
    parser.add_argument(
        "--think-time-ms",
        type=int,
        default=0,
        help="Think time limit in ms (0 = use simulation budget)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Output directory (for --all-configs)",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="",
        help="Optional GameReplayDB path for canonical storage",
    )
    parser.add_argument(
        "--all-configs",
        action="store_true",
        help="Run for all 12 board/player configurations",
    )
    parser.add_argument(
        "--validate-parity",
        action="store_true",
        help="Not available: stops with an error. Use --db and check_ts_python_replay_parity.py",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (0 = random)",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="",
        help="Neural network model ID to use",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="v2",
        help="Architecture version (v2, v4, v5, v5-heavy, etc.) for model selection. "
             "Default v2 to match NeuralNetAI's HexNeuralNet_v2 architecture.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )
    parser.add_argument(
        "--allow-fresh-weights",
        action="store_true",
        help="Accepted for the programs that pass it. No games are made without a trained network",
    )
    parser.add_argument(
        "--use-gpu-tree",
        action="store_true",
        default=True,
        help="Use GPU-accelerated tensor tree MCTS (170x faster, default: enabled)",
    )
    parser.add_argument(
        "--no-gpu-tree",
        action="store_true",
        help="Disable GPU tensor tree MCTS and use CPU implementation",
    )

    args = parser.parse_args()
    if args.validate_parity:
        parser.error(PARITY_CHECK_MISSING)

    # Feb 2026: Normalize "hex" alias to "hexagonal" for consistency
    if args.board == "hex":
        args.board = "hexagonal"

    # Jan 5, 2026: Resolve model path using get_model_for_config() for architecture selection
    # If no explicit model_id provided, use version-specific model from selector
    nn_model_path = args.model_id
    if not nn_model_path and args.model_version:
        try:
            from app.training.selfplay_model_selector import get_model_for_config
            resolved_path = get_model_for_config(
                args.board,
                args.num_players,
                prefer_nnue=False,
                model_version=args.model_version,
            )
            if resolved_path:
                nn_model_path = str(resolved_path)
                logger.info(f"Using model version {args.model_version}: {nn_model_path}")
        except ImportError:
            logger.debug("selfplay_model_selector not available, using default model resolution")

    config = GumbelSelfplayConfig(
        board_type=args.board,
        num_players=args.num_players,
        num_games=args.num_games,
        simulation_budget=args.simulation_budget,
        think_time_ms=args.think_time_ms,
        output_path=args.output,
        output_dir=args.output_dir,
        db_path=args.db,
        seed=args.seed,
        verbose=args.verbose,
        nn_model_id=nn_model_path,
        use_gpu=not args.no_gpu,
        allow_fresh_weights=args.allow_fresh_weights,
        use_gpu_tree=args.use_gpu_tree and not args.no_gpu_tree,  # 170x faster
        model_version=args.model_version,
    )

    if args.all_configs:
        results = run_all_configs(config)
        total_games = sum(len(r) for r in results.values())
        logger.info(f"\nTotal: {total_games} games across {len(results)} configurations")
    else:
        run_selfplay(config)


if __name__ == "__main__":
    main()
