"""Swap (Pie) Rule TS↔Python full-game replay parity tests (RR-CANON-R180..R184).

Verifies:
1. Python swap_sides legality invariants:
   - Offered on P2's opening turn iff swapRuleEnabled=True and num_players == 2.
   - Never offered when swapRuleEnabled=False, in 3p/4p games, or after P2's first
     action (whether P2 accepts or declines the swap).
2. Full-game TS↔Python replay parity via GameReplayDB + check_game_parity:
   - square8 and hex8 2-player games played to natural completion with P2
     executing swap_sides on turn 2.
   - square8 2-player game with swapRuleEnabled=True where P2 declines swap_sides.
   - square19 and hexagonal 2-player games exercising swap_sides and post-swap
     continuation moves.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameState, GameStatus, Move, MoveType
from app.training.initial_state import create_initial_state
from scripts.check_ts_python_replay_parity import check_game_parity


def _create_state_with_swap(
    board_type: BoardType,
    *,
    num_players: int = 2,
    swap_enabled: bool = True,
) -> GameState:
    """Create a fresh initial state with explicit swapRuleEnabled rules_options."""
    state = create_initial_state(board_type=board_type, num_players=num_players)
    if num_players == 2:
        state = state.model_copy(
            update={"rules_options": {"swapRuleEnabled": swap_enabled}}
        )
    return state


def _play_swap_game(
    board_type: BoardType,
    seed: int,
    *,
    force_swap: bool = True,
    max_moves: int = 400,
    swap_enabled: bool = True,
) -> tuple[GameState, GameState, list[Move], bool]:
    """Play a deterministic 2-player game with explicit swap_sides control.

    Returns (initial_state, final_state, moves, swap_executed).
    """
    rng = random.Random(seed)
    initial_state = _create_state_with_swap(
        board_type, num_players=2, swap_enabled=swap_enabled
    )
    state = initial_state.model_copy(deep=True)
    moves: list[Move] = []
    swap_executed = False

    for _ in range(max_moves):
        if state.game_status != GameStatus.ACTIVE:
            break

        legal = GameEngine.get_valid_moves(state, state.current_player)
        if not legal:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None, (
                f"Active state has neither valid moves nor phase requirement at "
                f"move {len(moves)} ({board_type.value}, seed={seed})"
            )
            chosen = GameEngine.synthesize_bookkeeping_move(req, state)
        else:
            swap_moves = [m for m in legal if m.type == MoveType.SWAP_SIDES]
            if swap_moves:
                if force_swap:
                    chosen = swap_moves[0]
                    swap_executed = True
                else:
                    non_swap = [m for m in legal if m.type != MoveType.SWAP_SIDES]
                    assert non_swap, "Expected non-swap moves alongside swap_sides"
                    chosen = rng.choice(non_swap)
            else:
                chosen = rng.choice(legal)

        state = GameEngine.apply_move(state, chosen)
        moves.append(chosen)

    return initial_state, state, moves, swap_executed


def _check_replay_parity_or_skip(
    tmp_path: Path,
    game_id: str,
    initial_state: GameState,
    final_state: GameState,
    moves: list[Move],
    *,
    expect_completed: bool = True,
) -> None:
    db_path = tmp_path / f"{game_id}.db"
    db = GameReplayDB(str(db_path), enforce_canonical_history=True)
    db.store_game(
        game_id=game_id,
        initial_state=initial_state,
        final_state=final_state,
        moves=moves,
        metadata={"source": "test_swap_rule_full_game_parity"},
    )

    try:
        result = check_game_parity(db_path, game_id)
    except FileNotFoundError as exc:
        pytest.skip(f"Node/TS replay harness unavailable: {exc}")

    assert result.structure == "good", (
        f"Unexpected replay structure for {game_id}: "
        f"{result.structure} ({result.structure_reason})"
    )
    assert result.total_moves_python == result.total_moves_ts == len(moves)

    if expect_completed:
        assert result.diverged_at is None, (
            f"TS↔Python swap parity diverged for {game_id} at move {result.diverged_at}: "
            f"mismatches={result.mismatch_kinds}, py={result.python_summary}, ts={result.ts_summary}"
        )
    else:
        # Non-terminal prefix games only trigger check_game_parity's terminal_status
        # sentinel AFTER all len(moves) steps have already matched 100%.
        if result.diverged_at is not None:
            assert result.diverged_at == len(moves), (
                f"TS↔Python swap prefix diverged early for {game_id} at move "
                f"{result.diverged_at}/{len(moves)}: mismatches={result.mismatch_kinds}, "
                f"py={result.python_summary}, ts={result.ts_summary}"
            )
            assert result.mismatch_kinds == ["terminal_status"], (
                f"Unexpected mismatch_kinds at end of prefix for {game_id}: "
                f"{result.mismatch_kinds}"
            )
            assert result.python_summary is not None and result.ts_summary is not None
            assert result.python_summary.state_hash == result.ts_summary.state_hash
            assert result.python_summary.current_phase == result.ts_summary.current_phase
            assert result.python_summary.current_player == result.ts_summary.current_player
            assert result.python_summary.game_status == result.ts_summary.game_status


class TestSwapRuleInvariants:
    """Fast Python-only swap_sides eligibility and transition invariants."""

    def test_swap_offered_only_on_p2_opening_turn_when_enabled(self) -> None:
        _, _, moves_accepted, swap_executed = _play_swap_game(
            BoardType.SQUARE8, seed=101, force_swap=True, max_moves=12
        )
        assert swap_executed is True
        swap_indices = [i for i, m in enumerate(moves_accepted) if m.type == MoveType.SWAP_SIDES]
        assert len(swap_indices) == 1
        assert moves_accepted[swap_indices[0]].player == 2

        # After declining swap on P2's opening turn, swap_sides must never reappear.
        rng = random.Random(102)
        state = _create_state_with_swap(BoardType.SQUARE8, num_players=2, swap_enabled=True)
        saw_swap_offer = False
        declined = False
        for _ in range(16):
            if state.game_status != GameStatus.ACTIVE:
                break
            legal = GameEngine.get_valid_moves(state, state.current_player)
            if not legal:
                req = GameEngine.get_phase_requirement(state, state.current_player)
                assert req is not None
                chosen = GameEngine.synthesize_bookkeeping_move(req, state)
            else:
                swap_moves = [m for m in legal if m.type == MoveType.SWAP_SIDES]
                if swap_moves:
                    assert not declined, "swap_sides was offered again after P2 declined"
                    saw_swap_offer = True
                    non_swap = [m for m in legal if m.type != MoveType.SWAP_SIDES]
                    chosen = rng.choice(non_swap)
                    declined = True
                else:
                    chosen = rng.choice(legal)
            state = GameEngine.apply_move(state, chosen)

        assert saw_swap_offer is True
        assert declined is True

    def test_swap_never_offered_when_disabled_or_multiplayer(self) -> None:
        for num_players, swap_enabled in [(2, False), (3, True), (4, True)]:
            rng = random.Random(200 + num_players)
            state = _create_state_with_swap(
                BoardType.SQUARE8,
                num_players=num_players,
                swap_enabled=swap_enabled,
            )
            for _ in range(12):
                if state.game_status != GameStatus.ACTIVE:
                    break
                legal = GameEngine.get_valid_moves(state, state.current_player)
                assert all(m.type != MoveType.SWAP_SIDES for m in legal), (
                    f"swap_sides unexpectedly offered for {num_players}p "
                    f"(swap_enabled={swap_enabled})"
                )
                if not legal:
                    req = GameEngine.get_phase_requirement(state, state.current_player)
                    assert req is not None
                    chosen = GameEngine.synthesize_bookkeeping_move(req, state)
                else:
                    chosen = rng.choice(legal)
                state = GameEngine.apply_move(state, chosen)


class TestSwapRuleTSPythonParity:
    """End-to-end TS↔Python replay parity with swap_sides exercised."""

    @pytest.mark.parametrize(
        ("board_type", "seed"),
        [
            (BoardType.SQUARE8, 42),
            (BoardType.SQUARE8, 137),
            (BoardType.HEX8, 42),
            (BoardType.HEX8, 137),
        ],
    )
    def test_full_game_swap_accepted_ts_python_parity(
        self,
        tmp_path: Path,
        board_type: BoardType,
        seed: int,
    ) -> None:
        initial, final, moves, swap_executed = _play_swap_game(
            board_type, seed=seed, force_swap=True, max_moves=600
        )
        assert swap_executed is True
        assert final.game_status == GameStatus.COMPLETED, (
            f"Expected completed game for {board_type.value} seed={seed}, "
            f"got {final.game_status} after {len(moves)} moves"
        )
        _check_replay_parity_or_skip(
            tmp_path,
            f"swap_accept_{board_type.value}_s{seed}",
            initial,
            final,
            moves,
            expect_completed=True,
        )

    def test_full_game_swap_declined_ts_python_parity(self, tmp_path: Path) -> None:
        initial, final, moves, swap_executed = _play_swap_game(
            BoardType.SQUARE8, seed=77, force_swap=False, max_moves=600
        )
        assert swap_executed is False
        assert final.game_status == GameStatus.COMPLETED
        _check_replay_parity_or_skip(
            tmp_path,
            "swap_decline_square8_s77",
            initial,
            final,
            moves,
        )

    @pytest.mark.parametrize(
        ("board_type", "seed"),
        [
            (BoardType.SQUARE19, 19),
            (BoardType.HEXAGONAL, 23),
        ],
    )
    def test_large_board_swap_accepted_continuation_ts_python_parity(
        self,
        tmp_path: Path,
        board_type: BoardType,
        seed: int,
    ) -> None:
        initial, final, moves, swap_executed = _play_swap_game(
            board_type, seed=seed, force_swap=True, max_moves=24
        )
        assert swap_executed is True
        assert len(moves) >= 10
        _check_replay_parity_or_skip(
            tmp_path,
            f"swap_accept_{board_type.value}_s{seed}",
            initial,
            final,
            moves,
            expect_completed=False,
        )
