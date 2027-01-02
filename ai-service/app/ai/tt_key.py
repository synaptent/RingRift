"""Local transposition keys for immutable and make/unmake search.

The incremental Zobrist value alone cannot distinguish all legal states.
This key is internal to the process. Never persist it as a replay hash.
"""
from __future__ import annotations

import json
from typing import Any

from app.ai.position_key import board_contents
from app.rules.recorded_departure import departed_seats


def _rules_key(rules: dict) -> tuple | str:
    # The common options are a few scalar toggles. Reserve serialization
    # for a nested rules option instead of running it on every search node.
    if not rules:
        return ()
    try:
        key = tuple(sorted(rules.items()))
        hash(key)
        return key
    except TypeError:
        return json.dumps(rules, sort_keys=True, default=str)


def _turn_context(state: Any, moves: list, rules: dict, num_players: int) -> tuple:
    # Explicit obligations are represented partly by the previous action
    # (e.g. a territory claim), partly by state, and partly by turn history.
    last = moves[-1] if moves else None
    previous = (last.type, last.player, last.from_pos, last.to) if last else None
    chain = state.chain_capture_state
    capture = None
    if chain is not None:
        capture = (
            chain.player_number, chain.start_position, chain.current_position,
            tuple(chain.visited_positions),
        )
    recovery = False
    if state.current_phase == "territory_processing":
        for move in reversed(moves):
            if move.player != state.current_player:
                break
            if move.type == "recovery_slide":
                recovery = True
                break
    offered = False
    if (
        num_players == 2
        and rules.get("swapRuleEnabled")
        and state.current_player == 2
        and state.current_phase == "ring_placement"
    ):
        offered = bool(moves) and all(m.player == 1 and m.type != "swap_sides" for m in moves)
    return len(moves), previous, capture, recovery, offered


def tt_key(state: Any, zobrist_hash: int) -> int:
    """Separate geometry, legal continuations, terminal state and scoring."""
    if isinstance(state.players, dict):  # MutableGameState
        board = state
        players = state.players.values()
        num_players = len(state.players)
        rules = state._rules_options or {}
        moves = state._move_history
        pending = state._pending_line_reward_elimination
        departed = state._departed
        thresholds = (state._victory_threshold, state._territory_victory_threshold, state._territory_victory_minimum)
    else:
        board = state.board
        players = state.players
        num_players = len(state.players)
        rules = state.rules_options or {}
        moves = state.move_history
        pending = state.pending_line_reward_elimination
        departed = frozenset(departed_seats(state))
        thresholds = (state.victory_threshold, state.territory_victory_threshold, state.territory_victory_minimum)
    counts = frozenset(
        (p.player_number, p.rings_in_hand, p.eliminated_rings, p.territory_spaces)
        for p in players
    )
    raw_turn_evidence = getattr(state, "turn_evidence", None)
    turn_evidence = tuple(raw_turn_evidence) if raw_turn_evidence else ()
    points = getattr(state, "turn_points", None)
    actor_mask = state.lps_current_round_actor_mask
    return hash((
        zobrist_hash, state.board_type, board_contents(board), state.current_player,
        state.current_phase, state.game_status, state.winner, counts, thresholds,
        state.must_move_from_stack_key, pending, _turn_context(state, moves, rules, num_players),
        state.lps_round_index, state.lps_current_round_first_player,
        frozenset(actor_mask.items()) if actor_mask else frozenset(),
        state.lps_exclusive_player_for_completed_round, state.lps_consecutive_exclusive_rounds,
        state.lps_consecutive_exclusive_player, state.lps_rounds_required,
        frozenset(state.lps_counts.items()),
        turn_evidence,
        points and (points.points, points.rings_at_turn_start, points.stack_at_turn_start),
        getattr(state, "real_moves", None),
        departed,
        _rules_key(rules),
    ))
