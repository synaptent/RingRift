#!/usr/bin/env python
"""Convert JSONL selfplay data to NPZ format for neural network training.

This script converts game records from JSONL format (produced by run_self_play_soak.py)
into compressed NumPy arrays (.npz) suitable for direct neural network training.

The script replays each game from its initial_state using the moves list,
extracting features at each position using the appropriate encoder:
- Hexagonal boards: HexStateEncoder (v2, 40 channels) or HexStateEncoderV3 (v3, 64 channels)
- Square boards: NeuralNetAI (56 channels)

**Checkpointing**: The script saves intermediate chunks to disk every N games
(default: 100) to prevent data loss on interruption. Use --checkpoint-dir to
enable this feature. Chunks are merged at the end into the final NPZ file.

Output NPZ format (compatible with train.py):
- features: (N, C, H, W) float32 - Full feature channels (C depends on encoder)
- globals: (N, 20) float32 - Global features
- values: (N,) float32 - Game outcomes (-1 to +1)
- policy_indices: (N,) object - Sparse action indices per sample
- policy_values: (N,) object - Sparse action probabilities per sample
- game_ids: (N,) str - Stable game grouping for train/validation splits
- move_numbers: (N,) int32 - Move index within game
- total_game_moves: (N,) int32 - Total moves in source game
- phases: (N,) object - Game phase at each position
- values_mp: (N, 4) float32 - Multi-player value vectors
- num_players: (N,) int32 - Player count per sample
- heuristics: optional (N, 49) float32 - Full heuristic features for v5-family models

Usage:
    # Basic conversion (replays games properly)
    PYTHONPATH=. python scripts/jsonl_to_npz.py \\
        --input data/selfplay/combined_cloud.jsonl \\
        --output data/training/from_jsonl.npz \\
        --board-type square8 \\
        --num-players 2

    # With checkpointing (saves progress every 100 games)
    PYTHONPATH=. python scripts/jsonl_to_npz.py \\
        --input-dir data/selfplay/ \\
        --output data/training/sampled.npz \\
        --board-type square19 \\
        --num-players 2 \\
        --checkpoint-dir /tmp/npz_checkpoints \\
        --checkpoint-interval 100

    # Resume from checkpoint after interruption
    PYTHONPATH=. python scripts/jsonl_to_npz.py \\
        --input-dir data/selfplay/ \\
        --output data/training/sampled.npz \\
        --board-type square19 \\
        --num-players 2 \\
        --checkpoint-dir /tmp/npz_checkpoints \\
        --resume

Each game is replayed first, with the same check as in export_replay_dataset.py. A game that
doesn't replay completely, or doesn't end as recorded, is left out, and a game that is there
more than once is used once. The output says how many were left out and why. It needs all moves,
also those without a choice such as no_line_action. A game without a start position has the
standard one. 1,000 games take from 1 minute (square8, 2 players) to about half an hour (hexagonal).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Ensure app.* imports resolve
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Force CPU to avoid MPS/OMP issues during batch conversion
os.environ.setdefault("RINGRIFT_FORCE_CPU", "1")

from scripts.lib.cli import BOARD_TYPE_MAP
from scripts.lib.logging_config import setup_script_logging
from scripts.lib.simulator_games import SIMULATOR_ROUTE, SIMULATOR_SOURCES

logger = setup_script_logging("jsonl_to_npz")

from app.ai.neural_net import INVALID_MOVE_INDEX, NeuralNetAI, encode_move_for_board, get_policy_size_for_board
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameState, GameStatus, LineInfo, Move, MoveType, Position, Territory
from app.rules.global_actions import apply_forced_elimination_for_player
from app.rules.serialization import deserialize_game_state
from app.training.data_quality import embed_checksums_in_save_kwargs
from app.training.encoding import HexStateEncoder, HexStateEncoderV3
from app.training.export_core import compute_multi_player_values as replay_values
from app.training.equal_games import EQUALS_EVALUATION, OTHER_ID, SAME_ID, Copy, game_key
from app.training.export_core import merge_policy_targets, positive_policy_weights
from app.training.replay_filter import (
    ILLEGAL_MOVE,
    INCOMPLETE,
    REPLAY_FILTER_VERSION,
    UNREADABLE_MOVES,
    UNREADABLE_POSITION,
    filter_marks,
    left_out_report,
    replay_problem,
    with_right_board_size,
)
from app.training.search_policy import policy_moves, policy_slots
from app.training.training_rules import OTHER_RULES, has_other_rules
from app.utils.npz_publication import publish_npz

try:
    from app.training.fast_heuristic_features import (
        NUM_HEURISTIC_FEATURES_FULL,
        extract_full_heuristic_features,
    )
    HAS_HEURISTIC_EXTRACTOR = True
except ImportError:  # pragma: no cover - fallback only for stripped deployments
    NUM_HEURISTIC_FEATURES_FULL = 49
    HAS_HEURISTIC_EXTRACTOR = False
    extract_full_heuristic_features = None


def create_initial_state_from_record(
    board_type_str: str,
    num_players: int,
    board_size: int | None = None,
) -> GameState:
    """Create a fresh initial state from board_type and num_players.

    Used as fallback when JSONL record doesn't include initial_state
    (e.g., older gumbel selfplay data).
    """
    from app.training.initial_state import create_initial_state

    board_type = BOARD_TYPE_MAP.get(board_type_str, BoardType.SQUARE8)

    return create_initial_state(
        board_type=board_type,
        num_players=num_players,
    )

# Phase transition moves for completing turns
NO_ACTION_MOVES = {
    "movement": MoveType.NO_MOVEMENT_ACTION,
    "line_processing": MoveType.NO_LINE_ACTION,
    "territory_processing": MoveType.NO_TERRITORY_ACTION,
    "capture": MoveType.SKIP_CAPTURE,
    "chain_capture": MoveType.SKIP_CAPTURE,
}

# Valid move types per phase
PHASE_VALID_MOVES = {
    "ring_placement": [MoveType.PLACE_RING, MoveType.NO_PLACEMENT_ACTION],
    "movement": [MoveType.MOVE_STACK, MoveType.RECOVERY_SLIDE, MoveType.NO_MOVEMENT_ACTION],
    "line_processing": [MoveType.PROCESS_LINE, MoveType.NO_LINE_ACTION],
    "territory_processing": [MoveType.PROCESS_TERRITORY_REGION, MoveType.NO_TERRITORY_ACTION],
}


def _get_phase_str(state: GameState) -> str:
    """Get the phase as a string."""
    phase = state.current_phase
    if hasattr(phase, "value"):
        return str(phase.value)
    return str(phase)


def _should_train_on_move(move_dict: dict[str, Any] | Any) -> bool:
    """Return whether a move should produce a policy training sample.

    New worker-generated mixed-opponent JSONL can mark non-search-controlled
    moves with ``policy_target=false`` so they remain part of the replay trace
    without polluting the policy head with invented hard labels.
    """

    if not isinstance(move_dict, dict):
        return True
    if "policy_target" not in move_dict:
        return True
    return bool(move_dict.get("policy_target"))


def _extract_v5_heuristics(state: GameState, player_number: int) -> np.ndarray:
    """Extract the 49-feature heuristic vector expected by v5-heavy runtime."""
    if not HAS_HEURISTIC_EXTRACTOR or extract_full_heuristic_features is None:
        return np.zeros(NUM_HEURISTIC_FEATURES_FULL, dtype=np.float32)
    try:
        features = extract_full_heuristic_features(
            state,
            player_number=player_number,
            normalize=True,
        ).astype(np.float32)
        target_size = int(NUM_HEURISTIC_FEATURES_FULL)
        if features.shape[0] > target_size:
            return features[:target_size]
        if features.shape[0] < target_size:
            padded = np.zeros(target_size, dtype=np.float32)
            padded[: features.shape[0]] = features
            return padded
        return features
    except Exception as exc:
        logger.debug("Heuristic feature extraction failed: %s", exc)
        return np.zeros(NUM_HEURISTIC_FEATURES_FULL, dtype=np.float32)


def _complete_remaining_phases(
    state: GameState,
    target_player: int,
    target_move_type: MoveType | None = None,
) -> GameState:
    """Apply no-action moves to advance through phases until we can apply the target move.

    This handles GPU selfplay format where only place_ring/move_stack moves are recorded,
    skipping the phase transition moves (no_movement_action, no_line_action, no_territory_action).

    Args:
        state: Current game state
        target_player: Player who will make the next move
        target_move_type: The type of move we're trying to apply (to determine target phase)
    """
    # Map move types to phases where they're valid (use actual GamePhase.value strings)
    MOVE_VALID_PHASES: dict[MoveType, list[str]] = {
        MoveType.PLACE_RING: ["ring_placement"],
        MoveType.NO_PLACEMENT_ACTION: ["ring_placement"],
        MoveType.MOVE_STACK: ["movement"],
        MoveType.MOVE_RING: ["movement"],
        MoveType.BUILD_STACK: ["movement"],
        MoveType.RECOVERY_SLIDE: ["movement"],
        MoveType.NO_MOVEMENT_ACTION: ["movement"],
        MoveType.PROCESS_LINE: ["line_processing"],
        MoveType.CHOOSE_LINE_REWARD: ["line_processing"],
        MoveType.NO_LINE_ACTION: ["line_processing"],
        MoveType.PROCESS_TERRITORY_REGION: ["territory_processing"],
        MoveType.SKIP_TERRITORY_PROCESSING: ["territory_processing"],
        MoveType.NO_TERRITORY_ACTION: ["territory_processing"],
        MoveType.OVERTAKING_CAPTURE: ["capture", "movement"],  # Can capture during movement
        MoveType.SKIP_CAPTURE: ["capture", "chain_capture"],
        MoveType.CONTINUE_CAPTURE_SEGMENT: ["chain_capture"],
        MoveType.FORCED_ELIMINATION: ["forced_elimination"],
    }

    target_phases = MOVE_VALID_PHASES.get(target_move_type, []) if target_move_type else []

    max_iterations = 20  # Prevent infinite loops
    iterations = 0

    while iterations < max_iterations:
        phase_str = _get_phase_str(state)
        current_player = state.current_player

        # If target move type is specified, check if we're already in the right phase for it
        if target_move_type and target_phases and phase_str in target_phases and current_player == target_player:
            return state

        # Fallback for no target_move_type: stop at ring_placement for target player
        if not target_move_type and phase_str == "ring_placement" and current_player == target_player:
            return state

        # If we're at ring_placement for wrong player, apply no_placement
        if phase_str == "ring_placement" and current_player != target_player:
            no_place_move = Move(
                id="auto_no_placement",
                type=MoveType.NO_PLACEMENT_ACTION,
                player=current_player,
                timestamp="1970-01-01T00:00:00Z",
                thinkTime=0,
                moveNumber=0,
            )
            try:
                state = GameEngine.apply_move(state, no_place_move)
            except (ValueError, RuntimeError, KeyError, IndexError, AttributeError):
                # Can't apply - must place a ring
                return state
            iterations += 1
            continue

        # If we're at ring_placement for target player but need a different phase,
        # try to skip placement (GPU selfplay records placement+movement for same player)
        if phase_str == "ring_placement" and current_player == target_player and target_move_type and target_phases and "ring_placement" not in target_phases:
            # GPU selfplay format: player places ring then immediately moves
            # Try to skip placement to advance to movement phase
            no_place_move = Move(
                id="auto_skip_placement",
                type=MoveType.NO_PLACEMENT_ACTION,
                player=current_player,
                timestamp="1970-01-01T00:00:00Z",
                thinkTime=0,
                moveNumber=0,
            )
            try:
                state = GameEngine.apply_move(state, no_place_move)
                iterations += 1
                continue  # Try again after skipping placement
            except (ValueError, RuntimeError, KeyError, IndexError, AttributeError):
                # Can't skip placement - must place a ring first
                # Return as-is and let caller handle
                return state

        # Handle forced_elimination phase - GPU selfplay applies this implicitly
        if phase_str == "forced_elimination":
            # Apply forced elimination for the current player (mutates state)
            result = apply_forced_elimination_for_player(state, current_player)
            if result:
                state = result.next_state
                iterations += 1
                continue
            else:
                # No forced elimination applicable, try other players
                for p in range(1, len(state.players) + 1):
                    result = apply_forced_elimination_for_player(state, p)
                    if result:
                        state = result.next_state
                        break
                else:
                    # No forced elimination for anyone - GPU selfplay already handled it
                    # Coerce phase directly to advance (matches replay_phase_injection.py approach)
                    from app.models import GamePhase
                    # Advance to next player's ring_placement phase
                    next_player = (current_player % len(state.players)) + 1
                    state.current_phase = GamePhase.RING_PLACEMENT
                    state.current_player = next_player
                iterations += 1
                continue

        # Check if we can apply a no-action move for the current phase
        if phase_str in NO_ACTION_MOVES:
            no_action_type = NO_ACTION_MOVES[phase_str]
            no_action_move = Move(
                id=f"auto_{no_action_type.value}",
                type=no_action_type,
                player=current_player,
                timestamp="1970-01-01T00:00:00Z",
                thinkTime=0,
                moveNumber=0,
            )
            try:
                state = GameEngine.apply_move(state, no_action_move)
            except (ValueError, RuntimeError, KeyError, IndexError, AttributeError):
                # Can't apply - might have mandatory moves
                return state
        else:
            # Unknown phase or can't advance, return as-is
            return state

        iterations += 1

    return state


def _value_from_winner(winner: int | None, perspective: int, num_players: int) -> float:
    """Compute value from winner field directly (for GPU selfplay)."""
    if winner in (None, 0):  # Draw, timeout, or incomplete game
        return 0.0
    if winner == perspective:
        return 1.0
    elif num_players == 2:
        return -1.0
    else:
        # Multi-player: non-winner gets -1
        return -1.0


def _compute_multi_player_values_from_winner(winner: int | None, num_players: int) -> list[float]:
    """Compute value vector for all players from winner field."""
    values = []
    for p in range(1, 5):  # Always 4 slots
        if p <= num_players:
            values.append(_value_from_winner(winner, p, num_players))
        else:
            values.append(0.0)
    return values


@dataclass(frozen=True)
class _GpuSelfplayValueTargets:
    """Value targets inferred for a GPU selfplay game record."""

    values_vec: np.ndarray
    scalar_values_by_player: dict[int, float] | None = None
    final_state: GameState | None = None

    @property
    def rank_aware(self) -> bool:
        return self.scalar_values_by_player is not None


def _player_attr(player: Any, snake_name: str, camel_name: str, default: Any = 0) -> Any:
    if isinstance(player, dict):
        return player.get(snake_name, player.get(camel_name, default))
    return getattr(player, snake_name, getattr(player, camel_name, default))


def _rank_values_by_player(final_state: GameState, num_players: int) -> dict[int, float]:
    """Compute rank-aware scalar values from final player scores.

    This intentionally works for completed games and budget-cutoff games. The
    minimal loop can stop at max moves with ``winner=None`` while still having
    meaningful eliminated-ring and territory-space scores. Winner-only fallback
    makes those multiplayer records toxic, so use the recorded final scores
    whenever they are available.
    """

    if num_players <= 1:
        return {p: 0.0 for p in range(1, num_players + 1)}

    winner = getattr(final_state, "winner", None)
    if num_players == 2:
        return {p: _value_from_winner(winner, p, 2) for p in (1, 2)}
    if winner or getattr(final_state, "game_status", None) == GameStatus.COMPLETED:
        # Use the SQLite exporter's seat and draw semantics on finished games.
        values = replay_values(final_state, num_players)
        return {p: values[p - 1] for p in range(1, num_players + 1)}
    players = getattr(final_state, "players", []) or []
    scores_by_player: dict[int, tuple[int, int]] = {}
    for player in players:
        try:
            player_number = int(_player_attr(player, "player_number", "playerNumber"))
        except (TypeError, ValueError):
            continue
        if not 1 <= player_number <= num_players:
            continue
        eliminated_rings = int(_player_attr(player, "eliminated_rings", "eliminatedRings", 0) or 0)
        territory_spaces = int(_player_attr(player, "territory_spaces", "territorySpaces", 0) or 0)
        scores_by_player[player_number] = (eliminated_rings, territory_spaces)

    if not scores_by_player:
        return {p: 0.0 for p in range(1, num_players + 1)}

    ranked_scores: list[tuple[int, tuple[int, int, int]]] = []
    for player_number in range(1, num_players + 1):
        if player_number in scores_by_player:
            eliminated_rings, territory_spaces = scores_by_player[player_number]
            ranked_scores.append(
                (
                    player_number,
                    (
                        1 if winner == player_number else 0,
                        eliminated_rings,
                        territory_spaces,
                    ),
                )
            )
        else:
            # If a player is absent from final_state.players, treat them as
            # eliminated/worst-ranked while still producing a value for the slot.
            ranked_scores.append((player_number, (-1, -1, -1)))

    ranked_scores.sort(key=lambda item: item[1], reverse=True)

    ranks: dict[int, float] = {}
    index = 0
    while index < len(ranked_scores):
        score = ranked_scores[index][1]
        end = index + 1
        while end < len(ranked_scores) and ranked_scores[end][1] == score:
            end += 1
        # Average rank for ties. This makes a true all-player tie produce 0.0
        # for every player instead of arbitrary player-number ordering.
        average_rank = (index + 1 + end) / 2.0
        for tied_index in range(index, end):
            ranks[ranked_scores[tied_index][0]] = average_rank
        index = end

    return {
        player_number: float(1.0 - 2.0 * (ranks[player_number] - 1.0) / (num_players - 1))
        for player_number in range(1, num_players + 1)
    }


def _rank_aware_targets_from_final_state(
    final_state: GameState,
    num_players: int,
) -> _GpuSelfplayValueTargets:
    scalar_values = _rank_values_by_player(final_state, num_players)
    values_vec = np.array(
        [scalar_values.get(p, 0.0) if p <= num_players else 0.0 for p in range(1, 5)],
        dtype=np.float32,
    )
    return _GpuSelfplayValueTargets(
        values_vec=values_vec,
        scalar_values_by_player=scalar_values,
        final_state=final_state,
    )


def _final_state_from_gpu_record(record: dict[str, Any] | None) -> GameState | None:
    """Load final_state metadata when the JSONL writer provides it."""

    if not isinstance(record, dict):
        return None
    raw_final_state = record.get("final_state") or record.get("finalState")
    if raw_final_state is None:
        return None
    if isinstance(raw_final_state, GameState):
        return raw_final_state
    try:
        return deserialize_game_state(raw_final_state)
    except (TypeError, ValueError, RuntimeError, KeyError, IndexError, AttributeError) as exc:
        logger.warning(
            "GPU selfplay final_state metadata could not be deserialized; "
            "falling back to replay/winner-only targets",
            extra={
                "game_id": record.get("game_id") or record.get("id"),
                "exception_type": type(exc).__name__,
                "exception": str(exc),
            },
        )
        return None


def _compute_gpu_selfplay_value_targets(
    initial_state: GameState,
    moves: list[Move],
    winner: int,
    num_players: int,
    record: dict[str, Any] | None = None,
) -> _GpuSelfplayValueTargets:
    """Compute GPU selfplay targets, using final rankings for 3p/4p games.

    The older GPU export path only wrote a winner field, which made every
    non-winner in multiplayer games a -1 target. For 3p/4p this is materially
    harsher than the standard replay exporter, so replay the moves once and use
    the final eliminated-ring ranking when it is available. If replay is not
    clean, keep the legacy winner-only fallback instead of dropping the record.
    """

    fallback = _GpuSelfplayValueTargets(
        values_vec=np.array(
            _compute_multi_player_values_from_winner(winner, num_players),
            dtype=np.float32,
        ),
    )
    if num_players <= 2:
        return fallback

    final_state_from_record = _final_state_from_gpu_record(record)
    if final_state_from_record is not None:
        return _rank_aware_targets_from_final_state(final_state_from_record, num_players)

    if winner in (None, 0):
        logger.warning(
            "GPU selfplay multiplayer record has no winner and no usable final_state; "
            "using neutral value targets",
            extra={
                "game_id": record.get("game_id") if isinstance(record, dict) else None,
                "board_type": record.get("board_type") if isinstance(record, dict) else None,
                "num_players": num_players,
                "winner": winner,
                "move_count": len(moves),
            },
        )
        return fallback

    final_state = initial_state
    for move_idx, move in enumerate(moves):
        try:
            final_state = GameEngine.apply_move(final_state, move, trace_mode=True, recorded_replay=True)
        except (ValueError, RuntimeError, KeyError, IndexError, AttributeError) as exc:
            logger.warning(
                "GPU selfplay rank-aware replay failed; using winner-only value targets",
                extra={
                    "game_id": record.get("game_id") if isinstance(record, dict) else None,
                    "board_type": record.get("board_type") if isinstance(record, dict) else None,
                    "num_players": num_players,
                    "winner": winner,
                    "move_index": move_idx,
                    "move_count": len(moves),
                    "move_type": getattr(getattr(move, "type", None), "value", str(getattr(move, "type", None))),
                    "move_player": getattr(move, "player", None),
                    "move_phase": getattr(move, "phase", None),
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
            )
            return fallback

    return _rank_aware_targets_from_final_state(final_state, num_players)


def _gpu_selfplay_scalar_value(
    targets: _GpuSelfplayValueTargets,
    winner: int,
    perspective: int,
    num_players: int,
) -> float:
    """Return the scalar target for one training sample perspective."""

    if targets.scalar_values_by_player is not None:
        return targets.scalar_values_by_player.get(perspective, 0.0)
    if targets.final_state is not None:
        return value_from_final_ranking(targets.final_state, perspective, num_players)
    return _value_from_winner(winner, perspective, num_players)


def _verified_jsonl_outcome(state: GameState, record: dict[str, Any], seats: int) -> GameState:
    """Assign labels only from the replay, never from an unverified stored snapshot."""
    from app.training.export_core import finish_if_last_with_rings, resolve_multiplayer_outcome

    stored = record.get("winner")
    if type(seats) is not int or seats not in (2, 3, 4):
        raise ValueError("Invalid number of seats")
    if stored is not None and (type(stored) is not int or not 0 <= stored <= seats):
        raise ValueError("Invalid recorded winner")
    if state.winner is not None and (type(state.winner) is not int or not 0 <= state.winner <= seats):
        raise ValueError("Invalid replayed winner")
    if seats > 2:
        resolved, reason = resolve_multiplayer_outcome(state, stored, seats)
        if resolved is None:
            raise ValueError(f"No usable multiplayer result: {reason}")
        return resolved
    if state.game_status != GameStatus.COMPLETED:
        finished = finish_if_last_with_rings(state, stored)
        if finished is None:
            raise ValueError("No completed two-player result")
        return finished
    return state


def _process_gpu_selfplay_record(
    record: dict[str, Any],
    encoder: NeuralNetAI,
    history_length: int,
    sample_every: int,
    include_heuristics: bool = False,
) -> tuple[
    list[np.ndarray],  # features
    list[np.ndarray],  # globals
    list[float],       # values
    list[np.ndarray],  # values_mp
    list[int],         # num_players
    list[np.ndarray],  # policy_indices
    list[np.ndarray],  # policy_values
    list[int],         # move_numbers
    list[int],         # total_game_moves
    list[str],         # phases
    list[np.ndarray],  # heuristics
    int,               # positions_extracted
]:
    """Process a GPU selfplay record with proper policy extraction.

    GPU selfplay uses bulk ring placement (all P1 rings first, then P2) which
    doesn't match canonical FSM turn alternation. We replay through the game
    using _complete_remaining_phases to handle phase transitions, and extract
    proper policy targets from the moves that were actually played.

    This produces training samples with both value AND policy targets.
    """
    features_list: list[np.ndarray] = []
    globals_list: list[np.ndarray] = []
    values_list: list[float] = []
    values_mp_list: list[np.ndarray] = []
    num_players_list: list[int] = []
    policy_indices_list: list[np.ndarray] = []
    policy_values_list: list[np.ndarray] = []
    move_numbers_list: list[int] = []
    total_game_moves_list: list[int] = []
    phases_list: list[str] = []
    heuristics_list: list[np.ndarray] = []

    # Extract data from record
    initial_state_dict = record.get("initial_state")
    moves_list = record.get("moves", [])
    num_players = record.get("num_players", 2)
    board_type_str = record.get("board_type", "square8")

    if not moves_list:
        return (features_list, globals_list, values_list, values_mp_list,
                num_players_list, policy_indices_list, policy_values_list,
                move_numbers_list, total_game_moves_list, phases_list,
                heuristics_list, 0)

    # Parse initial state (or create fresh if not provided)
    if initial_state_dict:
        initial_state = deserialize_game_state(initial_state_dict)
    else:
        # Fallback: create fresh initial state from board_type/num_players
        initial_state = create_initial_state_from_record(
            board_type_str, num_players, record.get("board_size")
        )

    # Fix board_type from record's top-level field (GPU selfplay bug workaround)
    # GPU selfplay sometimes saves wrong board_type in initial_state
    record_board_type_str = record.get("board_type")
    record_board_size = record.get("board_size", initial_state.board.size)
    if record_board_type_str:
        try:
            correct_board_type = BoardType(record_board_type_str)
            if initial_state.board.type != correct_board_type:
                # Create a new board with correct type and size
                from app.models import BoardState
                initial_state.board = BoardState(
                    type=correct_board_type,
                    size=record_board_size,  # Use record's board_size too
                    stacks=initial_state.board.stacks,
                    markers=initial_state.board.markers,
                    collapsed_spaces=initial_state.board.collapsed_spaces,
                    eliminated_rings=initial_state.board.eliminated_rings,
                    formed_lines=initial_state.board.formed_lines,
                    territories=initial_state.board.territories,
                )
        except (ValueError, KeyError):
            pass  # Keep original if record has invalid board_type

    # Fix board.size if incorrect (common issue with older JSONL files)
    # Hex boards should have bounding box size (2*radius+1), not radius
    correct_sizes = {"hex8": 9, "hexagonal": 25, "square8": 8, "square19": 19}
    expected_size = correct_sizes.get(board_type_str, initial_state.board.size)
    if initial_state.board.size != expected_size:
        # Use model_copy to properly update frozen Pydantic models
        corrected_board = initial_state.board.model_copy(update={"size": expected_size})
        initial_state = initial_state.model_copy(update={"board": corrected_board})

    # Parse moves (keep original dicts for mcts_policy soft targets)
    moves = [parse_move(m) for m in moves_list]
    move_dicts = moves_list  # Keep original for mcts_policy
    total_moves = len(moves)

    # Delay labels until every move, including skipped policy rows, has replayed.
    perspectives: list[int] = []

    # Replay game and extract features with proper policy targets
    current_state = initial_state
    history_frames: list[np.ndarray] = []
    positions_extracted = 0

    for move_idx, (move, move_dict) in enumerate(zip(moves, move_dicts)):
        move = _resolve_capture(current_state, move)
        soft = _policy_target(move_dict, current_state)
        # Sample every N moves
        if sample_every > 1 and (move_idx % sample_every) != 0:
            # Still need to apply move and update history
            try:
                base_features, _ = encoder._extract_features(current_state)
                history_frames.append(base_features)
                if len(history_frames) > history_length + 1:
                    history_frames.pop(0)
                # GPU selfplay JSONL has complete bookkeeping moves - apply directly
                # trace_mode=True handles any phase coercion needed
                current_state = GameEngine.apply_move(current_state, move, trace_mode=True, recorded_replay=True)
            except (ValueError, RuntimeError, KeyError, IndexError, AttributeError) as exc:
                raise ValueError(f"GPU bookkeeping failed at move {move_idx}") from exc
            continue

        if not _should_train_on_move(move_dict):
            try:
                base_features, _ = encoder._extract_features(current_state)
                history_frames.append(base_features)
                if len(history_frames) > history_length + 1:
                    history_frames.pop(0)
                current_state = GameEngine.apply_move(current_state, move, trace_mode=True, recorded_replay=True)
            except (ValueError, RuntimeError, KeyError, IndexError, AttributeError) as exc:
                raise ValueError(f"GPU bookkeeping failed at move {move_idx}") from exc
            continue

        try:
            # GPU selfplay JSONL has complete bookkeeping moves - no injection needed
            # trace_mode=True handles any phase coercion when applying moves

            # Encode state with history BEFORE applying the move
            stacked, globals_vec = encode_state_with_history(
                encoder, current_state, history_frames, history_length
            )

            # Encode the actual move as the policy target (board-aware encoding)
            action_idx = encode_move_for_board(move, current_state.board)
            if action_idx == INVALID_MOVE_INDEX:
                # Skip invalid moves but still apply to continue
                base_features, _ = encoder._extract_features(current_state)
                history_frames.append(base_features)
                if len(history_frames) > history_length + 1:
                    history_frames.pop(0)
                current_state = GameEngine.apply_move(current_state, move, trace_mode=True, recorded_replay=True)
                continue

            # Phase string
            phase_str = (
                str(current_state.current_phase.value)
                if hasattr(current_state.current_phase, "value")
                else str(current_state.current_phase)
            )

            policy_idx, policy_val = soft or _hard_target(action_idx)

            # Store sample with proper policy target
            features_list.append(stacked)
            globals_list.append(globals_vec)
            perspectives.append(current_state.current_player)
            num_players_list.append(num_players)
            policy_indices_list.append(policy_idx)
            policy_values_list.append(policy_val)
            move_numbers_list.append(move_idx)
            total_game_moves_list.append(total_moves)
            phases_list.append(phase_str)
            if include_heuristics:
                heuristics_list.append(
                    _extract_v5_heuristics(current_state, current_state.current_player)
                )

            positions_extracted += 1

            # Update history
            base_features, _ = encoder._extract_features(current_state)
            history_frames.append(base_features)
            if len(history_frames) > history_length + 1:
                history_frames.pop(0)

            # Apply move for next iteration (trace_mode for GPU selfplay format)
            current_state = GameEngine.apply_move(current_state, move, trace_mode=True, recorded_replay=True)

        except Exception as exc:
            raise ValueError(f"GPU replay failed at move {move_idx}") from exc

    resolved = _verified_jsonl_outcome(current_state, record, num_players)
    if num_players == 2:
        values_vec = np.asarray(_compute_multi_player_values_from_winner(resolved.winner, 2), dtype=np.float32)
    else:
        values_vec = _rank_aware_targets_from_final_state(resolved, num_players).values_vec
    for perspective in perspectives:
        if type(perspective) is not int or not 1 <= perspective <= num_players:
            raise ValueError("Invalid sample seat")
        values_list.append(float(values_vec[perspective - 1]))
        values_mp_list.append(values_vec.copy())

    return (features_list, globals_list, values_list, values_mp_list,
            num_players_list, policy_indices_list, policy_values_list,
            move_numbers_list, total_game_moves_list, phases_list,
            heuristics_list, positions_extracted)


def _move_type_from_str(type_str: str) -> MoveType | None:
    """Convert move type string to MoveType enum.

    Handles both canonical MoveType values (e.g., 'place_ring') and
    GPU selfplay simplified names (e.g., 'PLACEMENT').
    """
    # GPU selfplay uses simplified names - map them to canonical MoveType values
    GPU_SELFPLAY_MAP = {
        'PLACEMENT': 'place_ring',
        'MOVEMENT': 'move_stack',
        'NO_LINE_ACTION': 'no_line_action',
        'NO_TERRITORY_ACTION': 'no_territory_action',
        'OVERTAKING_CAPTURE': 'overtaking_capture',
        'CONTINUE_CAPTURE': 'continue_capture_segment',
        'SKIP_CAPTURE': 'skip_capture',
        'SWAP_SIDES': 'swap_sides',
        'LINE_FORMATION': 'line_formation',
        'TERRITORY_CLAIM': 'territory_claim',
        'CHAIN_CAPTURE': 'chain_capture',
        'FORCED_ELIMINATION': 'forced_elimination',
        'RECOVERY_SLIDE': 'recovery_slide',
        'SKIP_RECOVERY': 'skip_recovery',
    }

    # Try GPU selfplay mapping first
    if type_str in GPU_SELFPLAY_MAP:
        type_str = GPU_SELFPLAY_MAP[type_str]

    try:
        return MoveType(type_str)
    except ValueError:
        return None


def _hard_target(action_idx: int) -> tuple[np.ndarray, np.ndarray]:
    return np.array([action_idx], dtype=np.int32), np.array([1.0], dtype=np.float32)


def _policy_target(move_dict: dict[str, Any], state: GameState) -> tuple[np.ndarray, np.ndarray] | None:
    """Resolve every positive slot before deciding whether to sample the move."""
    sources = [move_dict]
    if isinstance(move_dict.get("move"), dict):
        sources.append(move_dict["move"])
    supplied = [source[k] for source in sources for k in ("mcts_policy", "mctsPolicy") if k in source]
    if not supplied:
        return None
    if len(supplied) != 1:
        raise ValueError("Multiple MCTS policy fields")
    policy = supplied[0]
    if policy == {} and move_dict.get("policy_target") is False:
        # The random opponent had no search and will not contribute a policy row.
        return None
    indices, weights = [], []
    legal = None
    for key, weight in positive_policy_weights(policy):
        if key.isascii() and key.isdecimal():
            index = int(key)
        else:
            if legal is None:
                legal = policy_slots(
                    (candidate, encode_move_for_board(candidate, state.board))
                    for candidate in policy_moves(state)
                )
            index = legal.get((key, None), INVALID_MOVE_INDEX)
        if not 0 <= index < get_policy_size_for_board(state.board.type):
            raise ValueError("Unmapped or out-of-range MCTS policy action")
        indices.append(index)
        weights.append(weight)
    return merge_policy_targets(indices, weights)


class HexEncoderWrapper:
    """Wrapper for HexStateEncoder/V3 to provide _extract_features interface."""

    def __init__(self, encoder, board_size: int = 25):
        self._encoder = encoder
        self.board_size = board_size

    def _extract_features(self, state: GameState):
        """Extract BASE features using the hex encoder's encode_state method.

        IMPORTANT: Must use encode_state() to get base channels (16 for V3, 10 for V2).
        Do NOT use encode() as that returns pre-stacked features (64 for V3)
        which would be stacked again by encode_state_with_history, causing 4x bloat.

        HexStateEncoder (V2) has encode(), HexStateEncoderV3 has both encode() and encode_state().
        """
        # Prefer encode_state() to get base (unstacked) features
        if hasattr(self._encoder, 'encode_state'):
            return self._encoder.encode_state(state)
        elif hasattr(self._encoder, 'encode'):
            return self._encoder.encode(state)
        else:
            raise AttributeError(f"Encoder {type(self._encoder).__name__} has no encode or encode_state method")


def build_encoder(
    board_type: BoardType,
    encoder_version: str = "v2",
    feature_version: int = 2,
):
    """Build an encoder instance for feature extraction.

    For hexagonal boards, uses HexStateEncoder (v2, 10 channels) or
    HexStateEncoderV3 (v3, 16 channels) for proper compatibility with
    HexNeuralNet_v2 (40 total channels) or HexNeuralNet_v3 (64 total).

    For square boards, uses NeuralNetAI (14 base channels).

    Args:
        board_type: The board type
        encoder_version: "v2" for 10-channel hex encoder (40 total),
                        "v3" for 16-channel hex encoder (64 total)

    Returns:
        An encoder with _extract_features(state) method
    """
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        # Use proper hex encoders for compatible training data
        # HEX8 uses 9×9 board, HEXAGONAL uses 25×25
        hex_board_size = 9 if board_type == BoardType.HEX8 else 25
        # Policy size also differs: hex8 uses 4500, hexagonal uses 91876
        from app.training.encoding import POLICY_SIZE_HEX8, P_HEX
        hex_policy_size = POLICY_SIZE_HEX8 if board_type == BoardType.HEX8 else P_HEX
        if encoder_version == "v3":
            hex_encoder = HexStateEncoderV3(
                board_size=hex_board_size,
                policy_size=hex_policy_size,
                feature_version=feature_version,
            )
            logger.info(f"Using HexStateEncoderV3 (16 base channels -> 64 total) for {board_type.name} ({hex_board_size}×{hex_board_size}, policy={hex_policy_size})")
        else:
            hex_encoder = HexStateEncoder(
                board_size=hex_board_size,
                policy_size=hex_policy_size,
                feature_version=feature_version,
            )
            logger.info(f"Using HexStateEncoder (10 base channels -> 40 total) for {board_type.name} ({hex_board_size}×{hex_board_size}, policy={hex_policy_size})")
        return HexEncoderWrapper(hex_encoder, board_size=hex_board_size)

    # For square boards, use NeuralNetAI (14 base channels)
    config = AIConfig(
        difficulty=5,
        think_time=0,
        randomness=0.0,
        rngSeed=None,
        heuristic_profile_id=None,
        nn_model_id=None,
        heuristic_eval_mode=None,
        use_neural_net=True,
    )
    encoder = NeuralNetAI(player_number=1, config=config)
    encoder.feature_version = int(feature_version)
    encoder.board_size = {
        BoardType.SQUARE8: 8,
        BoardType.SQUARE19: 19,
        BoardType.HEXAGONAL: 25,
    }.get(board_type, 8)
    return encoder


def get_encoder_metadata(
    board_type: BoardType,
    encoder_version: str = "v2",
    history_length: int = 3,
) -> dict[str, Any]:
    """Get metadata about the encoder configuration for NPZ files.

    This metadata helps ensure training data is used with compatible models.

    Returns:
        Dict with keys:
        - encoder_type: str (e.g., "hex_v2", "hex_v3", "square")
        - base_channels: int (channels per frame before history stacking)
        - in_channels: int (total input channels = base × (history + 1))
        - board_type: str (board type name)
        - spatial_size: int (H=W dimension for the board)
        - policy_size: int (policy head output size)
        - data_schema_version: str (schema version for future changes)
    """
    from app.ai.neural_net import get_policy_size_for_board, get_spatial_size_for_board

    frames = history_length + 1  # Current + history
    spatial_size = get_spatial_size_for_board(board_type)
    policy_size = get_policy_size_for_board(board_type)

    base_metadata = {
        "board_type": board_type.name,
        "spatial_size": spatial_size,
        "policy_size": policy_size,
        "data_schema_version": "v2",
    }

    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        if encoder_version == "v3":
            return {
                **base_metadata,
                "encoder_type": "hex_v3",
                "base_channels": 16,
                "in_channels": 16 * frames,
            }
        else:
            return {
                **base_metadata,
                "encoder_type": "hex_v2",
                "base_channels": 10,
                "in_channels": 10 * frames,
            }
    else:
        # Square boards use 14 base channels
        return {
            **base_metadata,
            "encoder_type": "square",
            "base_channels": 14,
            "in_channels": 14 * frames,
        }


def parse_position(pos_data: dict[str, Any] | list | None) -> Position | None:
    """Parse position dict or list to Position object.

    Handles both formats:
    - Dict: {"x": 6, "y": 6, "z": None}
    - List: [6, 6] or [6, 6, z]
    """
    if pos_data is None:
        return None
    if isinstance(pos_data, list) and len(pos_data) in (2, 3):
        # GPU selfplay format: [y, x] or [y, x, z]
        y, x = pos_data[:2]
        z = pos_data[2] if len(pos_data) == 3 else None
    elif isinstance(pos_data, dict):
        x, y, z = pos_data.get("x"), pos_data.get("y"), pos_data.get("z")
    else:
        raise ValueError("Invalid position representation")
    # A missing coordinate is not an instruction to collapse the origin.
    if type(x) is not int or type(y) is not int or (z is not None and type(z) is not int):
        raise ValueError("Position needs integer coordinates")
    return Position(x=x, y=y, z=z)


def _get_field(data: dict[str, Any], *names: str, default: Any = None) -> Any:
    """Return the first present field, preserving falsey values."""

    for name in names:
        if name in data:
            return data[name]
    return default


def _decision_fields(data: dict[str, Any], move_type: str) -> dict[str, Any]:
    """Retain wire decisions. Never turn a malformed explicit payment into a default."""
    fields = {}
    for name in ("line_index", "claimed_territory", "elimination_context", "eliminated_rings",
                 "recovery_mode", "recovery_option", "extraction_stacks", "collapse_positions"):
        alias = Move.model_fields[name].alias or name
        value = data.get(alias)
        if value is None:
            value = data.get(name)
        elif (alias != name and data.get(name) is not None
              and json.dumps(value, sort_keys=True) != json.dumps(data[name], sort_keys=True)):
            raise ValueError(f"Conflicting {name} aliases")
        if value is not None:
            fields[name] = value

    if move_type == "recovery_slide" and data.get("option") is not None:
        if type(data["option"]) is not int or fields.setdefault("recovery_option", data["option"]) != data["option"]:
            raise ValueError("Conflicting or invalid recovery option")
    if "recovery_mode" in fields and fields["recovery_mode"] not in ("line", "fallback", "stack_strike"):
        raise ValueError("Invalid recovery mode")
    if "recovery_option" in fields:
        option = fields["recovery_option"]
        if type(option) is not int or option not in (1, 2):
            raise ValueError("Invalid recovery option")
    if "collapse_positions" in fields:
        if not isinstance(fields["collapse_positions"], (list, tuple)):
            raise ValueError("Invalid recovery collapse positions")
        fields["collapse_positions"] = tuple(parse_position(pos) for pos in fields["collapse_positions"])
    if "eliminated_rings" in fields:
        if not isinstance(fields["eliminated_rings"], (list, tuple)):
            raise ValueError("Invalid payment list")
        for payment in fields["eliminated_rings"]:
            if not isinstance(payment, dict) or any(
                type(payment.get(key)) is not int or payment[key] <= 0 for key in ("player", "count")
            ):
                raise ValueError("Invalid eliminated ring payment")
    if move_type == "recovery_slide" and "extraction_stacks" in fields:
        stacks = fields["extraction_stacks"]
        free = fields.get("recovery_option") == 2 and fields.get("recovery_mode", "line") == "line"
        if not isinstance(stacks, (tuple, list)) or len(stacks) != (0 if free else 1):
            raise ValueError("Invalid recovery payment")
    return fields


def parse_move(move_dict: dict[str, Any]) -> Move:
    """Parse move dict from JSONL to Move object.

    Handles multiple formats:
    - Canonical: {"type": "place_ring", "from": {...}, "to": {...}}
    - GPU selfplay: {"move_type": "PLACEMENT", "from_pos": [...], "to_pos": [...]}
    - Gumbel MCTS: {"move": {...}, "move_number": N, "policy": {...}}
    """
    # Handle Gumbel MCTS wrapper format - extract inner move dict
    if "move" in move_dict and isinstance(move_dict.get("move"), dict):
        move_dict = move_dict["move"]

    # Handle move_type vs type field
    move_type = move_dict.get("type") or move_dict.get("move_type", "unknown")
    # Normalize GPU selfplay move types (UPPERCASE) to canonical (lowercase)
    gpu_type_map = {
        # Ring placement
        "PLACEMENT": "place_ring",
        "SKIP_PLACEMENT": "skip_placement",
        "NO_PLACEMENT_ACTION": "no_placement_action",
        # Movement
        "MOVEMENT": "move_stack",
        "NO_MOVEMENT_ACTION": "no_movement_action",
        "RECOVERY_SLIDE": "recovery_slide",
        "SKIP_RECOVERY": "skip_recovery",
        # Capture
        "CAPTURE": "overtaking_capture",
        "OVERTAKING_CAPTURE": "overtaking_capture",
        "CONTINUE_CAPTURE_SEGMENT": "continue_capture_segment",
        "SKIP_CAPTURE": "skip_capture",
        # Line processing (RR-CANON: canonical names only)
        "LINE": "process_line",
        "PROCESS_LINE": "process_line",
        "CHOOSE_LINE_OPTION": "choose_line_option",
        "CHOOSE_LINE_REWARD": "choose_line_option",  # Legacy -> canonical
        "NO_LINE_ACTION": "no_line_action",
        # Territory processing (RR-CANON: canonical names only)
        "TERRITORY": "choose_territory_option",  # Legacy -> canonical
        "PROCESS_TERRITORY_REGION": "choose_territory_option",  # Legacy -> canonical
        "CHOOSE_TERRITORY_OPTION": "choose_territory_option",
        "NO_TERRITORY_ACTION": "no_territory_action",
        # Other
        "FORCED_ELIMINATION": "forced_elimination",
        "ELIMINATE_RINGS_FROM_STACK": "eliminate_rings_from_stack",
    }
    if move_type in gpu_type_map:
        move_type = gpu_type_map[move_type]

    # Parse positions
    from_pos = parse_position(_get_field(move_dict, "from_pos", "fromPos", "from"))
    to_pos = parse_position(_get_field(move_dict, "to_pos", "toPos", "to"))
    capture_target = parse_position(_get_field(move_dict, "captureTarget", "capture_target"))

    # Parse line and territory data (Dec 2025: required for replay)
    formed_lines_raw = move_dict.get("formed_lines") or move_dict.get("formedLines")
    formed_lines = None
    if formed_lines_raw:
        formed_lines = tuple(
            LineInfo(
                positions=[parse_position(p) for p in line.get("positions", [])],
                player=line.get("player", 0),
                length=line.get("length", 0),
                direction=parse_position(line.get("direction")) or Position(x=0, y=0),
            ) if isinstance(line, dict) else line
            for line in formed_lines_raw
        )

    collapsed_markers_raw = move_dict.get("collapsed_markers") or move_dict.get("collapsedMarkers")
    collapsed_markers = None
    if collapsed_markers_raw:
        collapsed_markers = tuple(parse_position(p) for p in collapsed_markers_raw)

    disconnected_regions_raw = move_dict.get("disconnected_regions") or move_dict.get("disconnectedRegions")
    disconnected_regions = None
    if disconnected_regions_raw:
        disconnected_regions = tuple(
            Territory(
                spaces=[parse_position(p) for p in region.get("spaces", [])],
                controlling_player=region.get("controlling_player", region.get("controllingPlayer", 0)),
                is_disconnected=region.get("is_disconnected", region.get("isDisconnected", True)),
            ) if isinstance(region, dict) else region
            for region in disconnected_regions_raw
        )

    return Move(
        id=move_dict.get("id", "imported"),
        type=move_type,
        player=move_dict.get("player", 1),
        from_pos=from_pos,
        to=to_pos,
        capture_target=capture_target,
        captured_stacks=_get_field(move_dict, "captured_stacks", "capturedStacks"),
        capture_chain=_get_field(move_dict, "capture_chain", "captureChain"),
        overtaken_rings=_get_field(move_dict, "overtaken_rings", "overtakenRings"),
        placed_on_stack=_get_field(move_dict, "placed_on_stack", "placedOnStack", default=False),
        placement_count=_get_field(move_dict, "placement_count", "placementCount"),
        stack_moved=_get_field(move_dict, "stack_moved", "stackMoved"),
        minimum_distance=_get_field(move_dict, "minimum_distance", "minimumDistance"),
        formed_lines=formed_lines,
        collapsed_markers=collapsed_markers,
        disconnected_regions=disconnected_regions,
        # Required fields with defaults - use epoch time if timestamp missing
        timestamp=move_dict.get("timestamp") or "1970-01-01T00:00:00Z",
        thinkTime=move_dict.get("think_time", move_dict.get("thinkTime", 0)),
        moveNumber=move_dict.get("move_number", move_dict.get("moveNumber", 0)),
        phase=move_dict.get("phase"),
        **_decision_fields(move_dict, move_type),
    )


def _resolve_capture(state: GameState, move: Move) -> Move:
    """Recover a missing jump target from the pre-move board, never its midpoint."""
    if move.type not in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.CHAIN_CAPTURE):
        return move
    if move.capture_target is not None:
        return move
    if move.from_pos is None or move.to is None:
        raise ValueError("A capture needs both endpoints")
    from app.rules.capture_chain import enumerate_capture_moves_py

    candidates = [
        candidate.capture_target
        for candidate in enumerate_capture_moves_py(state, move.player, move.from_pos)
        if candidate.to == move.to and candidate.capture_target is not None
    ]
    if len(candidates) != 1:
        raise ValueError("Cannot identify a unique legal target for capture")
    return move.model_copy(update={"capture_target": candidates[0]})


def encode_state_with_history(
    encoder: NeuralNetAI,
    state: GameState,
    history_frames: list[np.ndarray],
    history_length: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode state with history frames, matching export_replay_dataset.py."""
    base_features, globals_vec = encoder._extract_features(state)

    # Stack history frames
    c, h, w = base_features.shape
    total_channels = c * (history_length + 1)
    stacked = np.zeros((total_channels, h, w), dtype=np.float32)

    # Current frame first
    stacked[:c] = base_features

    # Historical frames
    for i, hist_frame in enumerate(reversed(history_frames[-history_length:])):
        offset = c * (i + 1)
        if offset + c <= total_channels:
            stacked[offset:offset + c] = hist_frame

    return stacked, globals_vec


def value_from_final_ranking(
    final_state: GameState,
    perspective: int,
    num_players: int,
) -> float:
    """Compute value from final ranking (rank-aware for multiplayer)."""
    return _rank_values_by_player(final_state, num_players).get(perspective, 0.0)


def compute_multi_player_values(final_state: GameState, num_players: int) -> list[float]:
    """Compute value vector for all players."""
    values = []
    for p in range(1, 5):  # Always 4 slots
        if p <= num_players:
            values.append(value_from_final_ranking(final_state, p, num_players))
        else:
            values.append(0.0)
    return values


@dataclass
class ConversionStats:
    """Statistics from conversion."""
    files_processed: int = 0
    games_processed: int = 0
    games_skipped_filter: int = 0
    games_skipped_no_data: int = 0
    games_skipped_error: int = 0
    positions_extracted: int = 0
    # Reason -> count, as in the files of export_replay_dataset.py
    games_left_out: dict[str, int] = field(default_factory=dict)
    copies_left_out: dict[str, int] = field(default_factory=dict)
    game_keys: dict[str, str] = field(default_factory=dict)  # The key of each game that is used to its id

    def leave_out(self, reason: str, *, copy: bool) -> None:
        counts = self.copies_left_out if copy else self.games_left_out
        counts[reason] = counts.get(reason, 0) + 1

    def left_out_report(self) -> str:
        checked = self.games_processed + sum(self.games_left_out.values())
        return left_out_report(self.games_left_out, checked, self.copies_left_out)


class ConversionError(ValueError):
    """Input or output integrity failed. No final dataset was published."""




def _publish(output: Path, columns: dict[str, Any]) -> None:
    """Stage beside the destination so a failed write preserves the last good dataset."""
    from app.training.training_exclusions import check_original, is_reserved_id

    check_original(output)
    if output.name.startswith(("experimental_", "legacy_")):
        columns = dict(columns, analysis_only=np.asarray(True))
    if "game_ids" in columns and any(
        is_reserved_id(k.decode() if isinstance(k, bytes) else str(k)) for k in columns["game_ids"]
    ):
        raise ConversionError("Reserved evaluation game in JSONL export")
    rows = len(columns["features"])
    for name in ("globals", "values", "values_mp", "num_players", "policy_indices", "policy_values",
                 "move_numbers", "total_game_moves", "phases", "heuristics", "game_ids"):
        if name in columns and len(columns[name]) != rows:
            raise ConversionError(f"Misaligned {name} rows")
    if not rows or columns["features"].shape[-2:] != (int(columns["spatial_size"]),) * 2:
        raise ConversionError("Empty dataset or inconsistent spatial dimensions")
    columns = embed_checksums_in_save_kwargs(dict(columns))  # Last, as they cover every column

    def write(path: Path) -> None:
        with path.open("wb") as stream:
            np.savez_compressed(stream, **columns)

    def validate(path: Path) -> None:
        with zipfile.ZipFile(path) as archive:
            if set(archive.namelist()) != {key + ".npy" for key in columns} or archive.testzip():
                raise ConversionError("Incomplete NPZ write")

    output.parent.mkdir(parents=True, exist_ok=True)
    publish_npz(output, write, validate, archive_existing=True)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CheckpointManager:
    """Manages checkpointing for long-running NPZ conversions.

    Saves intermediate chunks to disk periodically to prevent data loss.
    Supports resume from checkpoint after interruption.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        checkpoint_interval: int = 100,
        enabled: bool = True,
        history_length: int = 3,
        feature_version: int = 2,
        policy_encoding: str = "board_aware",
        encoder_metadata: dict[str, Any] | None = None,
    ):
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.checkpoint_interval = checkpoint_interval
        self.enabled = enabled and self.checkpoint_dir is not None
        self.chunk_count = 0
        self.progress_file: Path | None = None
        self.history_length = int(history_length)
        self.feature_version = int(feature_version)
        self.policy_encoding = policy_encoding
        # Encoder metadata for NPZ validation
        self.encoder_metadata = encoder_metadata or {}

        if self.enabled:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.progress_file = self.checkpoint_dir / "progress.json"

    def restore(self, resume: bool, job: dict[str, Any]) -> ConversionStats:
        """Each checkpoint ends at a file boundary, including filtered records."""
        self.job = job
        self.chunks: dict[str, str] = {}
        if not self.enabled:
            if resume:
                raise ConversionError("--resume requires --checkpoint-dir")
            return ConversionStats()
        existing = {p.name for p in self.checkpoint_dir.glob("chunk_*.npz")}
        if not resume:
            if existing or self.progress_file.exists():
                raise ConversionError("Checkpoint exists. Use --resume or an empty directory")
            return ConversionStats()
        if not self.progress_file.is_file():
            raise ConversionError("No saved checkpoint for --resume")
        try:
            progress = json.loads(self.progress_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConversionError("Invalid or unreadable checkpoint progress file") from exc
        if not isinstance(progress, dict):
            raise ConversionError("Invalid or incomplete checkpoint")
        if progress.get("job") != job:
            raise ConversionError("Checkpoint inputs, settings, or version do not match")
        raw_stats = progress.get("stats")
        raw_chunks = progress.get("chunks")
        if not isinstance(raw_stats, dict) or not isinstance(raw_chunks, dict):
            raise ConversionError("Invalid or incomplete checkpoint")
        try:
            stats = ConversionStats(**raw_stats)
        except (TypeError, ValueError) as exc:
            raise ConversionError("Invalid or incomplete checkpoint") from exc
        self.chunks = raw_chunks
        self.chunk_count = len(self.chunks)
        expected = {f"chunk_{i:04d}.npz" for i in range(self.chunk_count)}
        if (not expected or existing != expected or set(self.chunks) != expected
                or stats.games_skipped_error or not 0 < stats.files_processed <= len(job["inputs"])):
            raise ConversionError("Invalid or incomplete checkpoint")
        for name, digest in self.chunks.items():
            if not isinstance(digest, str) or _digest(self.checkpoint_dir / name) != digest:
                raise ConversionError("Checkpoint chunk changed")
        return stats

    def save_chunk(
        self,
        features: list[np.ndarray],
        globals_vec: list[np.ndarray],
        values: list[float],
        values_mp: list[np.ndarray],
        num_players: list[int],
        policy_indices: list[np.ndarray],
        policy_values: list[np.ndarray],
        move_numbers: list[int],
        total_game_moves: list[int],
        phases: list[str],
        heuristics: list[np.ndarray] | None = None,
        *,
        stats: ConversionStats,
        game_ids: list[str],
    ) -> Path | None:
        """Save a chunk of data to disk."""
        if not self.enabled or not features:
            return None

        chunk_path = self.checkpoint_dir / f"chunk_{self.chunk_count:04d}.npz"

        try:
            save_kwargs = {
                "features": np.stack(features, axis=0).astype(np.float32),
                "globals": np.stack(globals_vec, axis=0).astype(np.float32),
                "values": np.array(values, dtype=np.float32),
                "values_mp": np.stack(values_mp, axis=0).astype(np.float32),
                "num_players": np.array(num_players, dtype=np.int32),
                "policy_indices": np.array(policy_indices, dtype=object),
                "policy_values": np.array(policy_values, dtype=object),
                "move_numbers": np.array(move_numbers, dtype=np.int32),
                "game_ids": np.asarray(game_ids, dtype=str),
                "total_game_moves": np.array(total_game_moves, dtype=np.int32),
                "phases": np.array(phases, dtype=object),
                "history_length": np.asarray(int(self.history_length)),
                "feature_version": np.asarray(int(self.feature_version)),
                "policy_encoding": np.asarray(self.policy_encoding),
                # Encoder metadata for model compatibility validation
                "encoder_type": np.asarray(self.encoder_metadata.get("encoder_type", "unknown")),
                "base_channels": np.asarray(self.encoder_metadata.get("base_channels", 0)),
                "in_channels": np.asarray(self.encoder_metadata.get("in_channels", 0)),
                "board_type": np.asarray(self.encoder_metadata.get("board_type", "unknown")),
                "spatial_size": np.asarray(self.encoder_metadata.get("spatial_size", 0)),
                "policy_size": np.asarray(self.encoder_metadata.get("policy_size", 0)),
                "data_schema_version": np.asarray(self.encoder_metadata.get("data_schema_version", "v1")),
            }
            if heuristics:
                save_kwargs["heuristics"] = np.stack(heuristics, axis=0).astype(np.float32)
                save_kwargs["num_heuristic_features"] = np.asarray(NUM_HEURISTIC_FEATURES_FULL)
                save_kwargs["heuristic_mode"] = np.asarray("full")
            # Finish both files out of sight. Publish the chunk exclusively and
            # commit the cursor last, keeping the previous boundary on I/O errors.
            with tempfile.TemporaryDirectory(dir=self.checkpoint_dir) as temp:
                staged = Path(temp) / "batch"
                with staged.open("xb") as stream:
                    np.savez_compressed(stream, **save_kwargs)
                    stream.flush()
                    os.fsync(stream.fileno())
                with zipfile.ZipFile(staged) as archive:
                    if set(archive.namelist()) != {key + ".npy" for key in save_kwargs} or archive.testzip():
                        raise ConversionError("Incomplete checkpoint write")
                chunks = {**self.chunks, chunk_path.name: _digest(staged)}
                progress = Path(temp) / "progress"
                with progress.open("x") as stream:
                    json.dump({"job": self.job, "chunks": chunks, "stats": vars(stats)}, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(staged, chunk_path)
                try:
                    os.replace(progress, self.progress_file)
                except OSError:
                    if staged.samefile(chunk_path):
                        chunk_path.unlink()
                    raise
                self.chunks = chunks
            self.chunk_count += 1
            logger.info(f"Saved checkpoint chunk {self.chunk_count}: {len(features)} samples to {chunk_path}")
            return chunk_path

        except Exception as e:
            raise ConversionError(f"Failed to save chunk: {e}") from e

    def merge_chunks(self, output_path: Path, expected_rows: int, marks: dict[str, Any]) -> bool:
        """Merge all chunks into final NPZ file. marks are the arrays of filter_marks."""
        if not self.enabled:
            return False

        chunk_files = [self.checkpoint_dir / f"chunk_{i:04d}.npz" for i in range(self.chunk_count)]
        if not chunk_files:
            logger.warning("No chunks to merge")
            return False

        logger.info(f"Merging {len(chunk_files)} chunks into {output_path}...")

        # Load all chunks
        all_features = []
        all_globals = []
        all_values = []
        all_values_mp = []
        all_num_players = []
        all_policy_indices = []
        all_policy_values = []
        all_game_ids = []
        all_move_numbers = []
        all_total_game_moves = []
        all_phases = []
        all_heuristics = []

        for chunk_file in chunk_files:
            try:
                if _digest(chunk_file) != self.chunks[chunk_file.name]:
                    raise ConversionError("Checkpoint changed during conversion")
                with np.load(chunk_file, allow_pickle=True) as data:
                    all_features.append(data["features"])
                    all_globals.append(data["globals"])
                    all_values.append(data["values"])
                    all_values_mp.append(data["values_mp"])
                    all_num_players.append(data["num_players"])
                    all_policy_indices.extend(data["policy_indices"])
                    all_policy_values.extend(data["policy_values"])
                    all_game_ids.append(data["game_ids"])
                    all_move_numbers.append(data["move_numbers"])
                    all_total_game_moves.append(data["total_game_moves"])
                    all_phases.extend(data["phases"])
                    if "heuristics" in data.files:
                        all_heuristics.append(data["heuristics"])
            except Exception as e:
                logger.error(f"Failed to load chunk {chunk_file}: {e}")
                return False

        # Concatenate arrays
        features_arr = np.concatenate(all_features, axis=0)
        globals_arr = np.concatenate(all_globals, axis=0)
        values_arr = np.concatenate(all_values, axis=0)
        values_mp_arr = np.concatenate(all_values_mp, axis=0)
        num_players_arr = np.concatenate(all_num_players, axis=0)
        move_numbers_arr = np.concatenate(all_move_numbers, axis=0)
        total_game_moves_arr = np.concatenate(all_total_game_moves, axis=0)
        policy_indices_arr = np.array(all_policy_indices, dtype=object)
        policy_values_arr = np.array(all_policy_values, dtype=object)
        phases_arr = np.array(all_phases, dtype=object)
        heuristics_arr = (
            np.concatenate(all_heuristics, axis=0).astype(np.float32)
            if all_heuristics
            else None
        )

        # Save merged file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {
            "features": features_arr,
            "globals": globals_arr,
            "values": values_arr,
            "policy_indices": policy_indices_arr,
            "policy_values": policy_values_arr,
            "move_numbers": move_numbers_arr,
            "game_ids": np.concatenate(all_game_ids),
            "total_game_moves": total_game_moves_arr,
            "phases": phases_arr,
            "values_mp": values_mp_arr,
            "num_players": num_players_arr,
            "history_length": np.asarray(int(self.history_length)),
            "feature_version": np.asarray(int(self.feature_version)),
            "policy_encoding": np.asarray(self.policy_encoding),
            # Encoder metadata for model compatibility validation
            "encoder_type": np.asarray(self.encoder_metadata.get("encoder_type", "unknown")),
            "base_channels": np.asarray(self.encoder_metadata.get("base_channels", 0)),
            "in_channels": np.asarray(self.encoder_metadata.get("in_channels", 0)),
            "board_type": np.asarray(self.encoder_metadata.get("board_type", "unknown")),
            "spatial_size": np.asarray(self.encoder_metadata.get("spatial_size", 0)),
            "policy_size": np.asarray(self.encoder_metadata.get("policy_size", 0)),
            "data_schema_version": np.asarray(self.encoder_metadata.get("data_schema_version", "v1")),
        }
        if heuristics_arr is not None:
            save_kwargs["heuristics"] = heuristics_arr
            save_kwargs["num_heuristic_features"] = np.asarray(NUM_HEURISTIC_FEATURES_FULL)
            save_kwargs["heuristic_mode"] = np.asarray("full")
        if len(features_arr) != expected_rows:
            raise ConversionError("Checkpoint row count does not match progress")
        _publish(output_path, save_kwargs | marks)

        logger.info(f"Merged {len(features_arr)} samples into {output_path}")
        return True

    def cleanup(self):
        """Only retire files created by this job. Preserve unrelated files."""
        try:
            for name in self.chunks:
                (self.checkpoint_dir / name).unlink()
            self.progress_file.unlink()
        except OSError as exc:
            logger.warning("Could not retire checkpoint files: %s", exc)


def _split_facts(record: dict[str, Any]) -> tuple[set[str], bool]:
    from app.training.export_source_policy import _is_truthy_db_value
    from app.training.training_exclusions import ID_FIELDS, has_reserved_id, source_is_reserved

    identifiers = set()
    excluded = False
    for row in (record, record.get("metadata"), record.get("metadata_json")):
        if isinstance(row, str):
            try:
                row = json.loads(row)
            except ValueError as exc:
                raise ConversionError("Malformed JSONL source metadata") from exc
        if not isinstance(row, dict):
            continue
        for key in ID_FIELDS:
            value = row.get(key)
            if type(value) in (str, int) and str(value).strip():
                identifiers.add(str(value).strip().lower())
        if (source_is_reserved(row.get("source")) or has_reserved_id(row)
                or _is_truthy_db_value(row.get("excluded_from_training"))):
            excluded = True
    return identifiers or {_game_id(record)}, excluded


def _check_split(record: dict[str, Any], reserved: set[str] | None = None) -> None:
    identifiers, excluded = _split_facts(record)
    if excluded or (reserved and not identifiers.isdisjoint(reserved)):
        raise ConversionError("Reserved evaluation game in JSONL input")


def _reserved_members(inputs: list[Path]) -> set[str]:
    """A later copy can disqualify a selected row even past a cap or checkpoint."""
    reserved = set()
    for source in inputs:
        with open(source) as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # normal conversion still reports malformed selected rows
                if isinstance(row, dict):
                    identifiers, excluded = _split_facts(row)
                    if excluded:
                        reserved.update(identifiers)
    return reserved


def _game_id(record: dict[str, Any]) -> str:
    """Keep copies of an unlabelled replay together across files and checkpoints."""
    from app.training.training_exclusions import ID_FIELDS

    for name in ID_FIELDS:
        identifier = record.get(name)
        if isinstance(identifier, str) and identifier.strip():
            return identifier
        if type(identifier) is int:
            return str(identifier)
    identity = [record.get(k) for k in ("board_type", "num_players", "initial_state", "moves")]
    material = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return "jsonl:" + hashlib.sha256(material).hexdigest()


def _read_game(record: dict[str, Any]) -> tuple[GameState, list[Move]] | str:
    """Return the start and the moves of a record, or why they can't be read.

    A record without a start has the standard one, as in the export of a database.
    """
    try:
        start = record.get("initial_state")
        if start:
            start = with_right_board_size(deserialize_game_state(start))
        else:
            start = create_initial_state_from_record(record["board_type"], record["num_players"])
        if (start.board.type.value, len(start.players)) != (record["board_type"], record["num_players"]):
            return UNREADABLE_POSITION
    except (ValueError, TypeError, KeyError, AttributeError):
        return UNREADABLE_POSITION
    try:
        return start, [parse_move(move) for move in record["moves"]]
    except (ValueError, TypeError, KeyError, AttributeError):
        return UNREADABLE_MOVES


def _game_problem(record: dict[str, Any]) -> str | None:
    """Check a line of JSONL as replay_filter.game_problem checks a stored game. Return the first problem, or None.

    It doesn't look at the numbers of the moves. Their order in the line counts.
    """
    game = _read_game(record)
    if isinstance(game, str):
        return game
    start, moves = game
    if has_other_rules(start):
        return OTHER_RULES
    if any(record.get(name) not in (None, len(moves)) for name in ("num_moves", "total_moves")):
        return INCOMPLETE
    if any(move.capture_target is None for move in moves):
        # Older records don't say which stack was jumped over. The conversion looks it up too
        state = start
        try:
            for index, move in enumerate(moves):
                moves[index] = _resolve_capture(state, move)
                state = GameEngine.apply_move(state, moves[index], trace_mode=True, recorded_replay=True)
        except (ValueError, RuntimeError, TypeError, KeyError, AttributeError, IndexError):
            pass  # The check meets the same move and names the problem
    saved = {}
    if record.get("final_state"):
        try:
            saved[len(moves) - 1] = deserialize_game_state(record["final_state"])
        except (ValueError, TypeError, KeyError, AttributeError):
            return UNREADABLE_POSITION
    return replay_problem(start, moves, record.get("winner"), saved)


class Selection:
    """Finds the games that are in the inputs more than once, and which record of them to use.

    The record with search probabilities for the most moves is used, if it passes the check.
    """

    def __init__(self, inputs: list[Path], board_type: str, players: int | None) -> None:
        # Line of a file -> why it isn't used, and whether another record of the game is
        self.left_out: dict[tuple[Path, int], tuple[str, bool]] = {}
        self.passed: set[tuple[Path, int]] = set()
        self.keys: dict[tuple[Path, int], str] = {}
        groups: dict[str, list[tuple[Copy, int]]] = {}
        evaluation = set()
        for path in inputs:
            with open(path) as stream:
                for number, line in enumerate(stream):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # The conversion reports it
                    if (not isinstance(record, dict) or not isinstance(record.get("moves"), list)
                            or record.get("board_type") != board_type
                            or (players and record.get("num_players") != players)):
                        continue
                    game = _read_game(record)
                    if isinstance(game, str) or not game[1]:
                        continue
                    key = self.keys[path, number] = game_key(*game)
                    if _split_facts(record)[1]:
                        evaluation.add(key)
                    policies = sum(1 for move in record["moves"] if move.get("mcts_policy"))
                    content = hashlib.sha256(line.strip().encode()).hexdigest()
                    groups.setdefault(key, []).append((Copy(str(path), _game_id(record), policies, content), number))
        for key, group in groups.items():
            if key in evaluation:
                for copy, number in group:
                    self.left_out[Path(copy.db_path), number] = EQUALS_EVALUATION, True
            elif len(group) > 1:
                self._choose(sorted(group, key=lambda item: (item[0].rank, item[1])))

    def _choose(self, group: list[tuple[Copy, int]]) -> None:
        problems = {}
        for copy, number in group:
            line = Path(copy.db_path), number
            with open(line[0]) as stream:
                problems[line] = _game_problem(json.loads(next(islice(stream, number, None))))
            if problems[line] is None:
                self.passed.add(line)
                for other, other_number in group:
                    if (Path(other.db_path), other_number) != line:
                        reason = SAME_ID if other.game_id == copy.game_id else OTHER_ID
                        self.left_out[Path(other.db_path), other_number] = reason, True
                return
        seen = set()  # A game that fails counts once for each id
        for copy, number in group:
            line = Path(copy.db_path), number
            self.left_out[line] = (SAME_ID, True) if copy.game_id in seen else (problems[line], False)
            seen.add(copy.game_id)


def process_jsonl_file(
    filepath: Path,
    encoder: NeuralNetAI,
    board_type: BoardType,
    board_filter: str | None,
    players_filter: int | None,
    max_games: int | None,
    sample_every: int,
    history_length: int,
    current_games: int,
    gpu_selfplay_mode: bool = False,
    include_heuristics: bool = False,
    *,
    row_game_ids: list[str] | None = None,
    reserved: set[str] | None = None,
    selection: Selection | None = None,
) -> tuple[
    list[np.ndarray],  # features
    list[np.ndarray],  # globals
    list[float],       # values
    list[np.ndarray],  # values_mp
    list[int],         # num_players
    list[np.ndarray],  # policy_indices
    list[np.ndarray],  # policy_values
    list[int],         # move_numbers
    list[int],         # total_game_moves
    list[str],         # phases
    list[np.ndarray],  # heuristics
    ConversionStats,
]:
    """Process a single JSONL file and extract training data."""
    features_list = []
    globals_list = []
    values_list = []
    values_mp_list = []
    num_players_list = []
    policy_indices_list = []
    policy_values_list = []
    move_numbers_list = []
    total_game_moves_list = []
    phases_list = []
    heuristics_list = []

    stats = ConversionStats()
    games_in_file = 0

    with open(filepath) as f:
        for number, line in enumerate(f):
            if max_games and (current_games + games_in_file) >= max_games:
                break

            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats.games_skipped_error += 1
                continue
            if not isinstance(record, dict):
                stats.games_skipped_error += 1
                continue

            # Apply filters
            board_type_str = record.get("board_type", "square8")
            num_players = record.get("num_players", 2)

            if not isinstance(board_type_str, str) or type(num_players) is not int:
                stats.games_skipped_error += 1
                continue
            if board_filter and board_type_str != board_filter:
                stats.games_skipped_filter += 1
                continue
            if players_filter and num_players != players_filter:
                stats.games_skipped_filter += 1
                continue

            _check_split(record, reserved)

            # Check required data
            initial_state_dict = record.get("initial_state")
            moves_list = record.get("moves", [])

            if not isinstance(moves_list, list) or not moves_list:
                stats.games_skipped_no_data += 1
                continue

            here = filepath, number
            problem, copy = selection.left_out.get(here, (None, False)) if selection else (None, False)
            if problem is None and not (selection and here in selection.passed):
                problem = _game_problem(record)
            if problem is not None:
                if not copy and record.get("source") in SIMULATOR_SOURCES:
                    raise ConversionError(f"{filepath.name}: {problem}. {SIMULATOR_ROUTE}. No dataset published")
                stats.leave_out(problem, copy=copy)
                continue

            # Create initial state from board_type/num_players if not provided
            # (fallback for older gumbel selfplay data without initial_state)
            if not initial_state_dict:
                initial_state_dict = "__create_fresh__"  # Marker for fallback

            # All columns are appended in place. Roll back the entire current game on
            # a late encoding, bookkeeping, or second-pass replay failure.
            columns = (features_list, globals_list, values_list, values_mp_list, num_players_list,
                       policy_indices_list, policy_values_list, move_numbers_list, total_game_moves_list,
                       phases_list, heuristics_list)
            starts = [len(column) for column in columns]
            previous_count = stats.positions_extracted
            try:
                # GPU selfplay mode: use simplified processing without FSM validation
                if gpu_selfplay_mode:
                    (
                        gpu_features, gpu_globals, gpu_values, gpu_values_mp,
                        gpu_num_players, gpu_policy_idx, gpu_policy_val,
                        gpu_move_nums, gpu_total_moves, gpu_phases,
                        gpu_heuristics, extracted
                    ) = _process_gpu_selfplay_record(
                        record,
                        encoder,
                        history_length,
                        sample_every,
                        include_heuristics=include_heuristics,
                    )

                    if not extracted:
                        raise ValueError("Selected game has no sampled policy targets")
                    features_list.extend(gpu_features)
                    globals_list.extend(gpu_globals)
                    values_list.extend(gpu_values)
                    values_mp_list.extend(gpu_values_mp)
                    num_players_list.extend(gpu_num_players)
                    policy_indices_list.extend(gpu_policy_idx)
                    policy_values_list.extend(gpu_policy_val)
                    move_numbers_list.extend(gpu_move_nums)
                    total_game_moves_list.extend(gpu_total_moves)
                    phases_list.extend(gpu_phases)
                    heuristics_list.extend(gpu_heuristics)

                    if row_game_ids is not None:
                        row_game_ids.extend([_game_id(record)] * extracted)
                    if selection:
                        stats.game_keys[selection.keys[here]] = _game_id(record)
                    stats.positions_extracted += extracted
                    games_in_file += 1
                    stats.games_processed += 1
                    continue

                # Standard mode: parse initial state and replay through FSM
                if initial_state_dict == "__create_fresh__":
                    # Fallback: create fresh initial state from board_type/num_players
                    initial_state = create_initial_state_from_record(
                        board_type_str, num_players, record.get("board_size")
                    )
                else:
                    initial_state = deserialize_game_state(initial_state_dict)

                # Fix board.size if incorrect (common issue with older JSONL files)
                # Hex boards should have bounding box size (2*radius+1), not radius
                correct_sizes = {"hex8": 9, "hexagonal": 25, "square8": 8, "square19": 19}
                expected_size = correct_sizes.get(board_type_str, initial_state.board.size)
                if initial_state.board.size != expected_size:
                    # Use model_copy to properly update frozen Pydantic models
                    corrected_board = initial_state.board.model_copy(update={"size": expected_size})
                    initial_state = initial_state.model_copy(update={"board": corrected_board})

                # Parse moves (keep original dicts for mcts_policy soft targets)
                moves = [parse_move(m) for m in moves_list]
                move_dicts = moves_list  # Keep original for mcts_policy

                # Replay game and extract features
                current_state = initial_state
                history_frames: list[np.ndarray] = []

                # A successful prefix is not a completed game.
                final_state = initial_state
                for index, move in enumerate(moves):
                    move = moves[index] = _resolve_capture(final_state, move)
                    final_state = GameEngine.apply_move(final_state, move, trace_mode=False, recorded_replay=True)
                final_state = _verified_jsonl_outcome(final_state, record, num_players)
                moves_succeeded = len(moves)

                min_moves_threshold = int(os.environ.get("RINGRIFT_MIN_MOVES", "6"))
                if moves_succeeded < min_moves_threshold:
                    # Need at least min_moves_threshold successful moves to have meaningful data
                    raise ValueError(f"Only {moves_succeeded}/{len(moves)} moves succeeded (min={min_moves_threshold})")

                # Precompute multi-player values
                values_vec = np.array(
                    compute_multi_player_values(final_state, num_players),
                    dtype=np.float32,
                )

                for move_idx, (move, move_dict) in enumerate(zip(moves, move_dicts)):
                    soft = _policy_target(move_dict, current_state)
                    # Sample every N moves
                    if sample_every > 1 and (move_idx % sample_every) != 0:
                        # Still need to apply move and update history
                        base_features, _ = encoder._extract_features(current_state)
                        history_frames.append(base_features)
                        if len(history_frames) > history_length + 1:
                            history_frames.pop(0)
                        current_state = GameEngine.apply_move(current_state, move, trace_mode=gpu_selfplay_mode, recorded_replay=True)
                        continue

                    if not _should_train_on_move(move_dict):
                        base_features, _ = encoder._extract_features(current_state)
                        history_frames.append(base_features)
                        if len(history_frames) > history_length + 1:
                            history_frames.pop(0)
                        current_state = GameEngine.apply_move(current_state, move, trace_mode=gpu_selfplay_mode, recorded_replay=True)
                        continue

                    # Encode state with history
                    stacked, globals_vec = encode_state_with_history(
                        encoder, current_state, history_frames, history_length
                    )

                    # Update history
                    base_features, _ = encoder._extract_features(current_state)
                    history_frames.append(base_features)
                    if len(history_frames) > history_length + 1:
                        history_frames.pop(0)

                    # Encode action (sparse, board-aware encoding)
                    action_idx = encode_move_for_board(move, current_state.board)
                    if action_idx == INVALID_MOVE_INDEX:
                        # Skip invalid moves
                        current_state = GameEngine.apply_move(current_state, move, trace_mode=gpu_selfplay_mode, recorded_replay=True)
                        continue

                    # Value from perspective of current player
                    if type(current_state.current_player) is not int or not 1 <= current_state.current_player <= num_players:
                        raise ValueError("Invalid sample seat")
                    value = value_from_final_ranking(
                        final_state, current_state.current_player, num_players
                    )

                    # Phase string
                    phase_str = (
                        str(current_state.current_phase.value)
                        if hasattr(current_state.current_phase, "value")
                        else str(current_state.current_phase)
                    )

                    policy_idx, policy_val = soft or _hard_target(action_idx)

                    # Store sample
                    features_list.append(stacked)
                    globals_list.append(globals_vec)
                    values_list.append(float(value))
                    values_mp_list.append(values_vec.copy())
                    num_players_list.append(num_players)
                    policy_indices_list.append(policy_idx)
                    policy_values_list.append(policy_val)
                    move_numbers_list.append(move_idx)
                    total_game_moves_list.append(moves_succeeded)
                    phases_list.append(phase_str)
                    if include_heuristics:
                        heuristics_list.append(
                            _extract_v5_heuristics(current_state, current_state.current_player)
                        )

                    stats.positions_extracted += 1

                    # Apply move for next iteration
                    current_state = GameEngine.apply_move(current_state, move, trace_mode=gpu_selfplay_mode, recorded_replay=True)

                if stats.positions_extracted == previous_count:
                    raise ValueError("Selected game has no sampled policy targets")
                if row_game_ids is not None:
                    row_game_ids.extend([_game_id(record)] * (stats.positions_extracted - previous_count))
                if selection:
                    stats.game_keys[selection.keys[here]] = _game_id(record)
                games_in_file += 1
                stats.games_processed += 1

            except Exception as e:
                for column, start in zip(columns, starts):
                    del column[start:]
                stats.positions_extracted = previous_count
                if record.get("source") in SIMULATOR_SOURCES:
                    raise ConversionError(f"{filepath.name}: {e}. {SIMULATOR_ROUTE}. No dataset published") from e
                stats.games_skipped_error += 1
                if stats.games_skipped_error <= 3:
                    import traceback
                    logger.warning(f"Error processing game: {e}")
                    logger.warning(traceback.format_exc())
                continue

    stats.files_processed = 1
    return (
        features_list, globals_list, values_list, values_mp_list,
        num_players_list, policy_indices_list, policy_values_list,
        move_numbers_list, total_game_moves_list, phases_list,
        heuristics_list, stats
    )


def find_jsonl_files(input_path: Path, recursive: bool = True) -> list[Path]:
    """Find all JSONL files in the given path, skipping directories only."""
    if input_path.is_file():
        return [input_path]
    pattern = "**/*.jsonl" if recursive else "*.jsonl"
    return sorted(p for p in input_path.glob(pattern) if not p.is_dir())


def convert_jsonl_to_npz(
    input_paths: list[Path],
    output_path: Path,
    board_type_str: str,
    players_filter: int | None = None,
    max_games: int | None = None,
    sample_every: int = 1,
    history_length: int = 3,
    feature_version: int = 2,
    gpu_selfplay_mode: bool = False,
    checkpoint_dir: Path | None = None,
    checkpoint_interval: int = 100,
    resume: bool = False,
    encoder_version: str = "v2",
    include_heuristics: bool = False,
) -> ConversionStats:
    """Convert JSONL files to NPZ training data.

    Args:
        input_paths: List of JSONL files to process
        output_path: Output NPZ file path
        board_type_str: Board type (square8, square19, hexagonal)
        players_filter: Filter games by player count
        max_games: Maximum number of games to process
        sample_every: Sample every Nth position
        history_length: Number of history frames to stack
        feature_version: Feature encoding version for global feature layout
        gpu_selfplay_mode: Use GPU selfplay simplified format
        checkpoint_dir: Directory for checkpoint chunks (enables checkpointing)
        checkpoint_interval: Save checkpoint every N games
        resume: Resume from existing checkpoint
    """
    if sample_every < 1 or checkpoint_interval < 1 or (max_games is not None and max_games < 1):
        raise ConversionError("Sampling interval, checkpoint interval and game cap must be positive")
    if isinstance(history_length, bool) or history_length < 0:
        raise ConversionError(f"history_length must be non-negative, got {history_length!r}")
    if board_type_str not in BOARD_TYPE_MAP:
        raise ConversionError(f"Unknown board type {board_type_str}")
    input_paths = list(dict.fromkeys(Path(path).resolve() for path in input_paths))
    if not input_paths:
        raise ConversionError("At least one input JSONL file is required")
    for path in input_paths:
        if not path.is_file():
            raise ConversionError(f"Input JSONL file does not exist or is not a regular file: {path}")
    if output_path.resolve() in input_paths:
        raise ConversionError("Output would overwrite input")
    if checkpoint_dir and output_path.resolve().parent == checkpoint_dir.resolve() and (
        output_path.name == "progress.json" or output_path.match("chunk_*.npz")
    ):
        raise ConversionError("Output collides with checkpoint files")
    board_type = BOARD_TYPE_MAP[board_type_str]
    encoder = build_encoder(
        board_type,
        encoder_version=encoder_version,
        feature_version=feature_version,
    )

    # Get encoder metadata for NPZ validation
    encoder_metadata = get_encoder_metadata(
        board_type=board_type,
        encoder_version=encoder_version,
        history_length=history_length,
    )
    logger.info(
        f"Encoder metadata: {encoder_metadata['encoder_type']} "
        f"({encoder_metadata['in_channels']} channels = "
        f"{encoder_metadata['base_channels']} base × {history_length + 1} frames)"
    )

    # Initialize checkpoint manager
    checkpoint_mgr = CheckpointManager(
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval=checkpoint_interval,
        enabled=checkpoint_dir is not None,
        history_length=history_length,
        feature_version=feature_version,
        policy_encoding="board_aware",
        encoder_metadata=encoder_metadata,
    )

    job = {}
    if checkpoint_mgr.enabled:
        job = dict(version=8, check=REPLAY_FILTER_VERSION, inputs=[[str(p.resolve()), _digest(p)] for p in input_paths],
                   board=board_type_str, players=players_filter, max_games=max_games,
                   sample_every=sample_every, history=history_length, features=feature_version,
                   gpu=gpu_selfplay_mode, encoder=encoder_version, heuristics=include_heuristics,
                   min_moves=os.environ.get("RINGRIFT_MIN_MOVES", "6"))
    reserved = _reserved_members(input_paths)
    selection = Selection(input_paths, board_type_str, players_filter)
    total_stats = checkpoint_mgr.restore(resume, job)

    all_features = []
    all_globals = []
    all_values = []
    all_values_mp = []
    all_num_players = []
    all_policy_indices = []
    all_policy_values = []
    all_game_ids = []
    all_move_numbers = []
    all_total_game_moves = []
    all_phases = []
    all_heuristics = []

    games_since_checkpoint = 0

    logger.info(f"Processing {len(input_paths)} JSONL files...")
    logger.info(f"Board type: {board_type_str}, Players: {players_filter or 'any'}")
    if checkpoint_mgr.enabled:
        logger.info(f"Checkpointing enabled: saving every {checkpoint_interval} games to {checkpoint_dir}")

    for i, filepath in enumerate(input_paths):
        if i < total_stats.files_processed:
            continue
        if max_games and total_stats.games_processed >= max_games:
            break

        (features, globals_vec, values, values_mp, num_players,
         policy_indices, policy_values, move_numbers, total_moves,
         phases, heuristics, stats) = process_jsonl_file(
            filepath=filepath,
            encoder=encoder,
            board_type=board_type,
            board_filter=board_type_str,
            players_filter=players_filter,
            max_games=max_games,
            sample_every=sample_every,
            history_length=history_length,
            current_games=total_stats.games_processed,
            row_game_ids=all_game_ids,
            reserved=reserved,
            selection=selection,
            gpu_selfplay_mode=gpu_selfplay_mode,
            include_heuristics=include_heuristics,
        )

        all_features.extend(features)
        all_globals.extend(globals_vec)
        all_values.extend(values)
        all_values_mp.extend(values_mp)
        all_num_players.extend(num_players)
        all_policy_indices.extend(policy_indices)
        all_policy_values.extend(policy_values)
        all_move_numbers.extend(move_numbers)
        all_total_game_moves.extend(total_moves)
        all_phases.extend(phases)
        all_heuristics.extend(heuristics)

        total_stats.files_processed += stats.files_processed
        total_stats.games_processed += stats.games_processed
        total_stats.games_skipped_filter += stats.games_skipped_filter
        total_stats.games_skipped_no_data += stats.games_skipped_no_data
        total_stats.games_skipped_error += stats.games_skipped_error
        total_stats.positions_extracted += stats.positions_extracted
        total_stats.games_left_out = dict(Counter(total_stats.games_left_out) + Counter(stats.games_left_out))
        total_stats.copies_left_out = dict(Counter(total_stats.copies_left_out) + Counter(stats.copies_left_out))
        total_stats.game_keys |= stats.game_keys

        lost = stats.games_skipped_error + stats.games_skipped_no_data
        if lost:
            raise ConversionError(
                f"{filepath.name}: {lost} invalid, empty or malformed record(s). "
                "No dataset published"
            )
        logger.info("%s: %d games, %d filtered, %d without moves, %d rows", filepath.name,
                    stats.games_processed, stats.games_skipped_filter, stats.games_skipped_no_data,
                    stats.positions_extracted)
        games_since_checkpoint += stats.games_processed

        # Save checkpoint if interval reached
        if checkpoint_mgr.enabled and all_features and games_since_checkpoint >= checkpoint_interval:
            checkpoint_mgr.save_chunk(
                all_features, all_globals, all_values, all_values_mp,
                all_num_players, all_policy_indices, all_policy_values,
                all_move_numbers, all_total_game_moves, all_phases,
                all_heuristics if include_heuristics else None,
                stats=total_stats, game_ids=all_game_ids,
            )

            # Clear buffers after saving chunk
            all_features.clear()
            all_globals.clear()
            all_values.clear()
            all_values_mp.clear()
            all_num_players.clear()
            all_policy_indices.clear()
            all_policy_values.clear()
            all_game_ids.clear()
            all_move_numbers.clear()
            all_total_game_moves.clear()
            all_phases.clear()
            all_heuristics.clear()
            games_since_checkpoint = 0

        if (i + 1) % 10 == 0 or i == len(input_paths) - 1:
            logger.info(
                f"Processed {i + 1}/{len(input_paths)} files, "
                f"{total_stats.games_processed} games, "
                f"{total_stats.positions_extracted} positions"
            )

    # Save any remaining data as final chunk
    if checkpoint_mgr.enabled and all_features:
        checkpoint_mgr.save_chunk(
            all_features, all_globals, all_values, all_values_mp,
            all_num_players, all_policy_indices, all_policy_values,
            all_move_numbers, all_total_game_moves, all_phases,
            all_heuristics if include_heuristics else None,
            stats=total_stats, game_ids=all_game_ids,
        )

    logger.info(total_stats.left_out_report())
    marks = filter_marks(total_stats.games_left_out, total_stats.copies_left_out)
    marks["game_keys"] = np.asarray(json.dumps(total_stats.game_keys, sort_keys=True))

    # Merge chunks or save directly
    if checkpoint_mgr.enabled and checkpoint_mgr.chunk_count > 0:
        # Merge all chunks into final output
        if any(_digest(Path(path)) != digest for path, digest in job["inputs"]):
            raise ConversionError("Checkpoint input changed during conversion")
        if checkpoint_mgr.merge_chunks(output_path, total_stats.positions_extracted, marks):
            checkpoint_mgr.cleanup()
        else:
            raise ConversionError("Failed to merge chunks - checkpoint data preserved")
    elif all_features:
        # No checkpointing - save directly (original behavior)
        logger.info("Converting to numpy arrays...")
        features_arr = np.stack(all_features, axis=0).astype(np.float32)
        globals_arr = np.stack(all_globals, axis=0).astype(np.float32)
        values_arr = np.array(all_values, dtype=np.float32)
        values_mp_arr = np.stack(all_values_mp, axis=0).astype(np.float32)
        num_players_arr = np.array(all_num_players, dtype=np.int32)
        policy_indices_arr = np.array(all_policy_indices, dtype=object)
        policy_values_arr = np.array(all_policy_values, dtype=object)
        move_numbers_arr = np.array(all_move_numbers, dtype=np.int32)
        total_game_moves_arr = np.array(all_total_game_moves, dtype=np.int32)
        phases_arr = np.array(all_phases, dtype=object)

        # Validate spatial dimensions match encoder metadata
        actual_spatial = features_arr.shape[2]
        expected_spatial = encoder_metadata.get("spatial_size", actual_spatial)
        if actual_spatial != expected_spatial:
            raise ValueError(
                f"========================================\n"
                f"SPATIAL DIMENSION MISMATCH AT EXPORT\n"
                f"========================================\n"
                f"Feature tensor spatial size: {actual_spatial}×{actual_spatial}\n"
                f"Encoder metadata spatial_size: {expected_spatial}\n"
                f"Board type: {encoder_metadata.get('board_type', 'unknown')}\n\n"
                f"This indicates the encoder was not configured correctly.\n"
                f"HEX8 should produce 9×9, HEXAGONAL should produce 25×25.\n"
                f"========================================"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving to {output_path}...")

        save_kwargs = {
            "features": features_arr,
            "globals": globals_arr,
            "values": values_arr,
            "policy_indices": policy_indices_arr,
            "policy_values": policy_values_arr,
            "move_numbers": move_numbers_arr,
            "game_ids": np.asarray(all_game_ids, dtype=str),
            "total_game_moves": total_game_moves_arr,
            "phases": phases_arr,
            "values_mp": values_mp_arr,
            "num_players": num_players_arr,
            "history_length": np.asarray(int(history_length)),
            "feature_version": np.asarray(int(feature_version)),
            "policy_encoding": np.asarray("board_aware"),
            # Encoder metadata for model compatibility validation
            "encoder_type": np.asarray(encoder_metadata.get("encoder_type", "unknown")),
            "base_channels": np.asarray(encoder_metadata.get("base_channels", 0)),
            "in_channels": np.asarray(encoder_metadata.get("in_channels", 0)),
            "board_type": np.asarray(encoder_metadata.get("board_type", "unknown")),
            "spatial_size": np.asarray(encoder_metadata.get("spatial_size", 0)),
            "policy_size": np.asarray(encoder_metadata.get("policy_size", 0)),
            "data_schema_version": np.asarray(encoder_metadata.get("data_schema_version", "v1")),
        }
        if include_heuristics:
            save_kwargs["heuristics"] = np.stack(all_heuristics, axis=0).astype(np.float32)
            save_kwargs["num_heuristic_features"] = np.asarray(NUM_HEURISTIC_FEATURES_FULL)
            save_kwargs["heuristic_mode"] = np.asarray("full")

        _publish(output_path, save_kwargs | marks)
    else:
        raise ConversionError(f"No training data extracted. {total_stats.left_out_report()}. No dataset published")

    output_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Output file size: {output_size_mb:.2f} MB")

    return total_stats


def main():
    parser = argparse.ArgumentParser(
        description="Convert JSONL selfplay data to NPZ format for NN training"
    )
    parser.add_argument(
        "--input",
        action="append",
        type=str,
        help="Input JSONL file (repeatable, distinct paths processed in order)",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        help="Input directory containing JSONL files",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output NPZ file path",
    )
    parser.add_argument(
        "--board-type",
        type=str,
        required=True,
        choices=["square8", "square19", "hexagonal", "hex8"],
        help="Board type (required for proper feature encoding)",
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=[2, 3, 4],
        help="Filter games by player count",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        help="Maximum number of games to process",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="Use every Nth move as a training sample (default: 1 = all)",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=3,
        help="Number of historical frames to stack (default: 3)",
    )
    parser.add_argument(
        "--feature-version",
        type=int,
        default=2,
        help=(
            "Feature encoding version for global feature layout (default: 2). "
            "Use 1 to keep legacy hex globals without chain/FE flags."
        ),
    )
    parser.add_argument(
        "--gpu-selfplay",
        action="store_true",
        help=(
            "Replay records as written, without phase checks. Not for run_gpu_selfplay.py games: "
            "use import_gpu_selfplay_to_db.py, then export_replay_dataset.py"
        ),
    )
    parser.add_argument(
        "--encoder-version",
        type=str,
        default="v2",
        choices=["v2", "v3"],
        help="Encoder version for hexagonal boards: v2 (10 base channels -> 40 total, "
             "compatible with HexNeuralNet_v2) or v3 (16 base channels -> 64 total, "
             "compatible with HexNeuralNet_v3). Default: v2",
    )
    parser.add_argument(
        "--include-heuristics",
        action="store_true",
        help="Emit 49 full heuristic features required by v5-heavy runtime models",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        help="Directory for checkpoint chunks (enables incremental saves to prevent data loss)",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Save checkpoint every N games (default: 100)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint in --checkpoint-dir",
    )

    args = parser.parse_args()

    # Collect input files
    input_paths = [Path(name) for name in args.input or []]
    if args.input_dir:
        if not Path(args.input_dir).is_dir():
            parser.error("--input-dir does not exist or is not a directory")
        input_paths.extend(find_jsonl_files(Path(args.input_dir)))

    if not input_paths:
        parser.error("Must specify --input or --input-dir")

    logger.info(f"Found {len(input_paths)} JSONL files")

    stats = convert_jsonl_to_npz(
        input_paths=input_paths,
        output_path=Path(args.output),
        board_type_str=args.board_type,
        players_filter=args.num_players,
        max_games=args.max_games,
        sample_every=args.sample_every,
        history_length=args.history_length,
        feature_version=args.feature_version,
        gpu_selfplay_mode=args.gpu_selfplay,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        checkpoint_interval=args.checkpoint_interval,
        resume=args.resume,
        encoder_version=args.encoder_version,
        include_heuristics=args.include_heuristics,
    )

    logger.info("")
    logger.info("=" * 60)
    logger.info("CONVERSION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Files processed: {stats.files_processed}")
    logger.info(f"Games processed: {stats.games_processed}")
    logger.info(f"Games skipped (filter): {stats.games_skipped_filter}")
    logger.info(f"Games skipped (no data): {stats.games_skipped_no_data}")
    logger.info(f"Games skipped (error): {stats.games_skipped_error}")
    logger.info(stats.left_out_report())
    logger.info(f"Positions extracted: {stats.positions_extracted}")


if __name__ == "__main__":
    try:
        main()
    except (ConversionError, OSError) as exc:
        logger.error("Conversion failed: %s", exc)
        sys.exit(1)
