"""Single-request FastAPI service checks under today's rules (rules='standard').

Verifies live HTTP responses across all AI boards, player counts (2p/3p/4p),
live ladder levels (default and RINGRIFT_NEW_LADDER), legally-reached mid-turn
phases (opening, movement, jump/capture, chain jump, line, area, area payment,
keep-a-stack single-stack area, and forced elimination), auxiliary endpoints,
and regressions for:
  1. DescentAI lazy FileNotFoundError on missing checkpoints (square19/hexagonal D3-D6).
  2. Cross-architecture nn_model_id leak when explicit ai_type overrides a tier.
  3. /ai/moves_batch returning HTTP 422 (not 500) on GPU-unsupported rulesOptions.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
import torch
from fastapi.testclient import TestClient

from app import main
from app.ai.descent_ai import DescentAI
from app.ai.neural_net import NeuralNetAI
from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.points_judgement import NEW_LADDERS, points_level
from app.ai.serving_checkpoint import checkpoint_digest
from app.game_engine import GameEngine
from app.models import (
    AIConfig,
    AIType,
    BoardType,
    GamePhase,
    GameState,
    MarkerInfo,
    Move,
    MoveType,
    Position,
    RingStack,
)
from app.rules.default_engine import DefaultRulesEngine
from app.rules.standard_rules import rules_for_new_game
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint
from app.utils import torch_utils
from app.utils.torch_utils import ModelCorruptionError, write_checksum_file

_RULES_ENGINE = DefaultRulesEngine()


def _as_the_site_sends(state: GameState) -> dict:
    """Serialize GameState using the wire shape the TypeScript backend sends."""
    body = dict(state.model_dump(mode="json", by_alias=True))
    chain = body.pop("chainCaptureState", None)
    if chain:
        body["chainCapturePosition"] = chain["currentPosition"]
    return {k: v for k, v in body.items() if not k.startswith("lps") or k == "lpsRoundsRequired"}


def _pos(board: BoardType, x: int, y: int) -> Position:
    if board in (BoardType.HEX8, BoardType.HEXAGONAL):
        return Position(x=x, y=y, z=-x - y)
    return Position(x=x, y=y)


def _stack(pos: Position, rings: list[int]) -> RingStack:
    top = rings[-1]
    cap = 0
    for ring in reversed(rings):
        if ring == top:
            cap += 1
        else:
            break
    return RingStack(
        position=pos,
        rings=rings,
        stackHeight=len(rings),
        capHeight=cap,
        controllingPlayer=top,
    )


def _prior_action(board: BoardType, player: int = 1) -> Move:
    return Move(
        id="prior-action",
        type=MoveType.PLACE_RING,
        player=player,
        to=_pos(board, 0, 0),
        placementCount=1,
        timestamp=datetime(2027, 1, 2, tzinfo=timezone.utc),
        thinkTime=0,
        moveNumber=1,
        phase="ring_placement",
    )


def _build_midturn_states(
    board: BoardType,
    num_players: int,
    *,
    rules: str = "standard",
) -> dict[str, GameState]:
    """Construct legal today's-rules states across opening and mid-turn phases."""
    states: dict[str, GameState] = {}

    opening = create_initial_state(board, num_players, rules=rules)
    opening.id = f"tr-open-{board.value}-{num_players}p"
    states["opening"] = opening

    first_place = next(
        m for m in _RULES_ENGINE.get_valid_moves(opening, 1) if m.type == MoveType.PLACE_RING
    )
    movement = GameEngine.apply_move(opening, first_place)
    movement.id = f"tr-move-{board.value}-{num_players}p"
    states["movement"] = movement

    # Jump (GamePhase.CAPTURE) reached legally via MOVE_STACK landing adjacent to a capturable stack.
    jump_seed = create_initial_state(board, num_players, rules=rules)
    if board in (BoardType.HEX8, BoardType.HEXAGONAL):
        start, landing, target = _pos(board, -2, 0), _pos(board, 0, 0), _pos(board, 1, 0)
        extra = _pos(board, -1, 1)
    else:
        start, landing, target = _pos(board, 1, 2), _pos(board, 3, 2), _pos(board, 4, 2)
        extra = _pos(board, 0, 0)
    jump_seed.board.stacks[start.to_key()] = _stack(start, [1, 1])
    jump_seed.board.stacks[extra.to_key()] = _stack(extra, [1])
    jump_seed.board.stacks[target.to_key()] = _stack(target, [2])
    jump_seed.current_phase = GamePhase.MOVEMENT
    jump_seed.current_player = 1
    jump_seed.must_move_from_stack_key = start.to_key()
    move_to_landing = next(
        m for m in _RULES_ENGINE.get_valid_moves(jump_seed, 1)
        if m.type == MoveType.MOVE_STACK and m.to == landing
    )
    jump = GameEngine.apply_move(jump_seed, move_to_landing)
    assert jump.current_phase == GamePhase.CAPTURE
    jump.id = f"tr-jump-{board.value}-{num_players}p"
    states["jump"] = jump

    # Chain jump (GamePhase.CHAIN_CAPTURE) reached legally via OVERTAKING_CAPTURE.
    chain_seed = create_initial_state(board, num_players, rules=rules)
    if board in (BoardType.HEX8, BoardType.HEXAGONAL):
        p1, p2, p3, p4 = _pos(board, -1, 0), _pos(board, 0, 0), _pos(board, 1, 0), _pos(board, 2, 0)
        p1_extra = _pos(board, -2, 1)
    else:
        p1, p2, p3, p4 = _pos(board, 1, 2), _pos(board, 2, 2), _pos(board, 3, 2), _pos(board, 4, 2)
        p1_extra = _pos(board, 0, 0)
    chain_seed.board.stacks[p1.to_key()] = _stack(p1, [1, 1])
    chain_seed.board.stacks[p1_extra.to_key()] = _stack(p1_extra, [1])
    chain_seed.board.stacks[p2.to_key()] = _stack(p2, [2])
    chain_seed.board.stacks[p4.to_key()] = _stack(p4, [2])
    chain_seed.current_phase = GamePhase.MOVEMENT
    chain_seed.current_player = 1
    chain_seed.must_move_from_stack_key = p1.to_key()
    first_cap = next(
        m for m in _RULES_ENGINE.get_valid_moves(chain_seed, 1)
        if m.type == MoveType.OVERTAKING_CAPTURE and m.to == p3
    )
    chain_jump = GameEngine.apply_move(chain_seed, first_cap)
    assert chain_jump.current_phase == GamePhase.CHAIN_CAPTURE
    chain_jump.id = f"tr-chain-{board.value}-{num_players}p"
    states["chain_jump"] = chain_jump

    # Line processing with an overlength marker line (offers line reward options).
    line = create_initial_state(board, num_players, rules=rules)
    line.id = f"tr-line-{board.value}-{num_players}p"
    line_len = 5 if board in (BoardType.SQUARE19, BoardType.HEXAGONAL) else 4
    if board in (BoardType.HEX8, BoardType.HEXAGONAL):
        coords = [(-2 + i, 0) for i in range(line_len + 1)]
        s1_pos, s2_pos = _pos(board, 0, 2), _pos(board, 0, -2)
    else:
        coords = [(1 + i, 2) for i in range(line_len + 1)]
        s1_pos, s2_pos = _pos(board, 0, 0), _pos(board, 7, 7)
    for cx, cy in coords:
        mp = _pos(board, cx, cy)
        line.board.markers[mp.to_key()] = MarkerInfo(player=1, position=mp, type="regular")
    line.board.stacks[s1_pos.to_key()] = _stack(s1_pos, [1, 1])
    line.board.stacks[s2_pos.to_key()] = _stack(s2_pos, [2, 2])
    line.move_history = [_prior_action(board, 1)]
    line.current_phase = GamePhase.LINE_PROCESSING
    line.current_player = 1
    assert any(
        m.type in (MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION)
        for m in _RULES_ENGINE.get_valid_moves(line, 1)
    )
    states["line"] = line

    # Territory processing (area) with two stacks outside it, and with one.
    def _build_area(*, one_stack: bool) -> GameState:
        area_state = create_initial_state(board, num_players, rules=rules)
        area_state.id = f"tr-area{'1' if one_stack else ''}-{board.value}-{num_players}p"
        if board in (BoardType.SQUARE8, BoardType.SQUARE19):
            for cx, cy in ((1, 0), (0, 1)):
                mp = _pos(board, cx, cy)
                area_state.board.markers[mp.to_key()] = MarkerInfo(player=1, position=mp, type="regular")
            area_state.board.stacks[_pos(board, 0, 0).to_key()] = _stack(_pos(board, 0, 0), [2])
            area_state.board.stacks[_pos(board, 4, 4).to_key()] = _stack(_pos(board, 4, 4), [1, 1])
            if not one_stack:
                area_state.board.stacks[_pos(board, 5, 5).to_key()] = _stack(_pos(board, 5, 5), [1])
            area_state.board.stacks[_pos(board, 6, 6).to_key()] = _stack(_pos(board, 6, 6), [2])
            if num_players >= 3:
                area_state.board.stacks[_pos(board, 6, 4).to_key()] = _stack(_pos(board, 6, 4), [3])
            if num_players >= 4:
                area_state.board.stacks[_pos(board, 4, 6).to_key()] = _stack(_pos(board, 4, 6), [4])
        else:
            radius = 4 if board == BoardType.HEX8 else 12
            corner = Position(x=radius, y=-radius, z=0)
            for nx, ny in ((radius - 1, -radius), (radius, -radius + 1), (radius - 1, -radius + 1)):
                mp = Position(x=nx, y=ny, z=-nx - ny)
                area_state.board.markers[mp.to_key()] = MarkerInfo(player=1, position=mp, type="regular")
            area_state.board.stacks[corner.to_key()] = _stack(corner, [2])
            area_state.board.stacks[_pos(board, 0, 0).to_key()] = _stack(_pos(board, 0, 0), [1, 1])
            if not one_stack:
                area_state.board.stacks[_pos(board, -1, 0).to_key()] = _stack(_pos(board, -1, 0), [1])
            area_state.board.stacks[_pos(board, 0, 1).to_key()] = _stack(_pos(board, 0, 1), [2])
            if num_players >= 3:
                area_state.board.stacks[_pos(board, -1, 1).to_key()] = _stack(_pos(board, -1, 1), [3])
            if num_players >= 4:
                area_state.board.stacks[_pos(board, 1, -1).to_key()] = _stack(_pos(board, 1, -1), [4])
        area_state.move_history = [_prior_action(board, 1)]
        area_state.current_phase = GamePhase.TERRITORY_PROCESSING
        area_state.current_player = 1
        return area_state

    area = _build_area(one_stack=False)
    claim_move = next(
        m for m in _RULES_ENGINE.get_valid_moves(area, 1) if m.type == MoveType.CHOOSE_TERRITORY_OPTION
    )
    states["area"] = area

    area_pay = GameEngine.apply_move(area, claim_move)
    assert any(
        m.type == MoveType.ELIMINATE_RINGS_FROM_STACK
        for m in _RULES_ENGINE.get_valid_moves(area_pay, area_pay.current_player)
    )
    area_pay.id = f"tr-areapay-{board.value}-{num_players}p"
    states["area_pay"] = area_pay

    area_one_stack = _build_area(one_stack=True)
    # Where a claim must leave a stack, the only one cannot pay.
    must_keep = (area_one_stack.rules_options or {}).get("territoryClaim") == "keep-a-stack"
    assert must_keep != any(
        m.type == MoveType.CHOOSE_TERRITORY_OPTION
        for m in _RULES_ENGINE.get_valid_moves(area_one_stack, 1)
    )
    states["area_one_stack"] = area_one_stack

    return states


def _assert_valid_move_response(
    state: GameState,
    resp,
    *,
    expect_no_fallback: bool | None = None,
    allow_search_incomplete: bool = False,
) -> dict:
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:300]}"
    data = resp.json()
    assert data["move"] is not None
    move = Move.model_validate(data["move"])
    assert _RULES_ENGINE.validate_move(state, move), f"validate_move rejected {move.type.value}"
    GameEngine.apply_move(state, move)
    ev = data.get("evaluation")
    if ev is not None:
        assert not isinstance(ev, bool) and isinstance(ev, (int, float)) and math.isfinite(ev)
    if expect_no_fallback is True:
        allowed = (None, "search_incomplete") if allow_search_incomplete else (None,)
        assert data.get("fallback_reason") in allowed, f"unexpected fallback: {data}"
    return data


@pytest.fixture
def fast_service_client(monkeypatch):
    """TestClient with capped think_time_ms and isolated AI instance cache."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_NEW_LADDER", raising=False)
    orig_get_tier = main.get_ladder_tier_config

    def _fast_tier(difficulty, board_type, num_players):
        tier = orig_get_tier(difficulty, board_type, num_players)
        return replace(tier, think_time_ms=min(tier.think_time_ms, 40))

    monkeypatch.setattr(main, "get_ladder_tier_config", _fast_tier)
    main.ai_instances.clear()
    with TestClient(main.app) as client:
        yield client, orig_get_tier
    main.ai_instances.clear()


@pytest.fixture
def temp_hex8_checkpoint(tmp_path: Path, monkeypatch) -> Path:
    """Create a small valid hex8 2p CNN checkpoint and symlink with checksums."""
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    monkeypatch.setattr(torch_utils, "_WARNED_NO_CHECKSUM", set())
    torch.manual_seed(0)
    model = HexNeuralNet_v2(
        in_channels=40,
        global_features=20,
        num_res_blocks=1,
        num_filters=16,
        board_size=9,
        hex_radius=4,
        policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=2,
    )
    path = tmp_path / "models" / "canonical_hex8_2p.pth"
    path.parent.mkdir()
    save_model_checkpoint(model, str(path), board_type=BoardType.HEX8, num_players=2)
    write_checksum_file(path)
    best_link = path.with_name("ringrift_best_hex8_2p.pth")
    best_link.symlink_to(path.name)
    write_checksum_file(best_link)
    monkeypatch.setattr(
        NeuralNetAI,
        "_base_dir",
        property(lambda _: str(tmp_path), lambda *_: None),
        raising=False,
    )
    return path


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_small_boards_all_live_levels_and_midturn_phases_under_today_rules(
    fast_service_client,
    board: BoardType,
    num_players: int,
) -> None:
    client, orig_get_tier = fast_service_client
    states = _build_midturn_states(board, num_players)
    for state in states.values():
        for level in range(1, 11):
            st = state.model_copy(update={"id": f"{state.id}-d{level}-{uuid4().hex[:6]}"})
            resp = client.post(
                "/ai/move",
                json={
                    "game_state": _as_the_site_sends(st),
                    "player_number": st.current_player,
                    "difficulty": level,
                    "seed": 7,
                },
            )
            try:
                tier = points_level(orig_get_tier(level, board, num_players), st, level)
            except KeyError:
                tier = None
            data = _assert_valid_move_response(st, resp)
            if (tier is not None and not tier.use_neural_net) or (tier is None and level == 1):
                assert data.get("fallback_reason") in (None, "search_incomplete"), (
                    f"unexpected fallback: {data}"
                )
        main.ai_instances.clear()


@pytest.mark.parametrize("board", [BoardType.SQUARE19, BoardType.HEXAGONAL])
@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_large_boards_descent_tiers_degrade_cleanly_without_checkpoints(
    fast_service_client,
    tmp_path: Path,
    monkeypatch,
    board: BoardType,
    num_players: int,
) -> None:
    """Missing checkpoints on square19/hexagonal DescentAI D3-D6 must return HTTP 200 fallback, not 500."""
    client, orig_get_tier = fast_service_client
    monkeypatch.setattr(
        NeuralNetAI,
        "_base_dir",
        property(lambda _: str(tmp_path), lambda *_: None),
        raising=False,
    )
    states = _build_midturn_states(board, num_players)
    # Exercise opening + mid-turn jump, line, area across D1, D2, D3-D6 (Descent), D7, D10.
    for phase_name in ("opening", "jump", "line", "area", "area_one_stack"):
        state = states[phase_name]
        for level in (1, 2, 3, 4, 5, 6, 7, 10):
            st = state.model_copy(update={"id": f"{state.id}-d{level}-{uuid4().hex[:6]}"})
            resp = client.post(
                "/ai/move",
                json={
                    "game_state": _as_the_site_sends(st),
                    "player_number": st.current_player,
                    "difficulty": level,
                    "seed": 7,
                },
            )
            try:
                tier = points_level(orig_get_tier(level, board, num_players), st, level)
            except KeyError:
                tier = None
            data = _assert_valid_move_response(st, resp)
            if tier is not None and tier.ai_type == AIType.DESCENT and tier.use_neural_net:
                assert data["use_neural_net"] is False
                assert data["fallback_reason"] == "requested_neural_net_unavailable"
            elif (tier is not None and not tier.use_neural_net) or (tier is None and level == 1):
                assert data["fallback_reason"] in (None, "search_incomplete")
        main.ai_instances.clear()


def test_descent_missing_checkpoint_respects_require_neural_net_and_corruption_stop(
    temp_hex8_checkpoint: Path,
    tmp_path: Path,
    monkeypatch,
    caplog,
) -> None:
    """DescentAI handles missing checkpoints cleanly, keeps require_neural_net strict, and still stops on corruption."""
    state = create_initial_state(BoardType.HEX8, 2, rules="standard")
    missing = str(tmp_path / "models" / "does_not_exist_hex8_2p.pth")

    # 1. Default mode: select_move, evaluate_position, and _batch_evaluate_positions degrade cleanly and log WARNING.
    ai_move = DescentAI(
        1,
        AIConfig(
            difficulty=6,
            think_time=40,
            rng_seed=1,
            use_neural_net=True,
            nn_model_id=missing,
            board_type="hex8",
            num_players=2,
        ),
    )
    with caplog.at_level(logging.WARNING, logger="app.ai.descent_ai"):
        move = ai_move.select_move(state)
    assert move is not None
    assert ai_move.neural_net is None and ai_move.use_neural_net is False
    assert any("falling back to heuristic evaluation" in r.getMessage() for r in caplog.records)

    ai = DescentAI(
        1,
        AIConfig(
            difficulty=6,
            think_time=40,
            rng_seed=1,
            use_neural_net=True,
            nn_model_id=missing,
            board_type="hex8",
            num_players=2,
        ),
    )
    score = ai.evaluate_position(state)
    assert isinstance(score, float) and math.isfinite(score)
    assert ai.neural_net is None and ai.use_neural_net is False

    ai_batch = DescentAI(
        1,
        AIConfig(
            difficulty=6,
            think_time=40,
            rng_seed=1,
            use_neural_net=True,
            nn_model_id=missing,
            board_type="hex8",
            num_players=2,
        ),
    )
    batch_scores = ai_batch._batch_evaluate_positions([state])
    assert len(batch_scores) == 1 and math.isfinite(batch_scores[0])
    assert ai_batch.neural_net is None and ai_batch.use_neural_net is False

    # 2. Strict mode: RINGRIFT_REQUIRE_NEURAL_NET=1 still raises FileNotFoundError.
    monkeypatch.setenv("RINGRIFT_REQUIRE_NEURAL_NET", "1")
    strict_ai = DescentAI(
        1,
        AIConfig(
            difficulty=6,
            think_time=40,
            rng_seed=1,
            use_neural_net=True,
            nn_model_id=missing,
            board_type="hex8",
            num_players=2,
        ),
    )
    with pytest.raises(FileNotFoundError):
        strict_ai.select_move(state)

    # 3. Negative control: corrupt checksum MUST still raise ModelCorruptionError even without REQUIRE_NEURAL_NET.
    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    Path(f"{temp_hex8_checkpoint}.sha256").write_text("0" * 64 + "  canonical_hex8_2p.pth\n")
    corrupt_ai = DescentAI(
        1,
        AIConfig(
            difficulty=6,
            think_time=40,
            rng_seed=1,
            use_neural_net=True,
            nn_model_id=str(temp_hex8_checkpoint),
            board_type="hex8",
            num_players=2,
        ),
    )
    with pytest.raises(ModelCorruptionError):
        corrupt_ai.select_move(state)


def test_descent_timeout_error_propagates_without_dropping_neural_net(
    monkeypatch,
    caplog,
) -> None:
    """TimeoutError (a subclass of OSError, also raised by check_search_cancelled) must propagate and keep neural_net."""
    state = create_initial_state(BoardType.HEX8, 2, rules="standard")

    class _TimeoutNet:
        def evaluate_batch(self, *_args, **_kwargs):
            raise TimeoutError("search cancelled")

    class _TimeoutBatcher:
        def evaluate(self, *_args, **_kwargs):
            raise TimeoutError("search cancelled")

        def submit(self, *_args, **_kwargs):
            raise AssertionError("should have cancelled before submit")

    def _make_ai(*, async_eval: bool = False) -> tuple[DescentAI, _TimeoutNet]:
        ai = DescentAI(
            1,
            AIConfig(
                difficulty=6,
                think_time=40,
                rng_seed=1,
                use_neural_net=False,
                board_type="hex8",
                num_players=2,
            ),
        )
        net = _TimeoutNet()
        ai.neural_net = net
        ai.nn_batcher = _TimeoutBatcher()
        ai.use_neural_net = True
        ai.enable_async_nn_eval = async_eval
        return ai, net

    with caplog.at_level(logging.WARNING, logger="app.ai.descent_ai"):
        # 1. _warm_network must not swallow TimeoutError or detach neural_net.
        ai_warm, net_warm = _make_ai()
        with pytest.raises(TimeoutError):
            ai_warm._warm_network(state)
        assert ai_warm.neural_net is net_warm and ai_warm.use_neural_net is True

        # 2. evaluate_position must propagate TimeoutError without detaching neural_net.
        ai_eval, net_eval = _make_ai()
        with pytest.raises(TimeoutError):
            ai_eval.evaluate_position(state)
        assert ai_eval.neural_net is net_eval and ai_eval.use_neural_net is True

        # 3. _batch_evaluate_positions (sync path) must propagate TimeoutError without detaching neural_net.
        ai_batch, net_batch = _make_ai()
        with pytest.raises(TimeoutError):
            ai_batch._batch_evaluate_positions([state])
        assert ai_batch.neural_net is net_batch and ai_batch.use_neural_net is True

        # 4. _batch_evaluate_positions (async path where check_search_cancelled raises TimeoutError inside try).
        ai_async, net_async = _make_ai(async_eval=True)
        calls = 0

        def _cancel_inside_try() -> None:
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise TimeoutError("cancelled during async chunk")

        monkeypatch.setattr("app.ai.descent_ai.check_search_cancelled", _cancel_inside_try)
        with pytest.raises(TimeoutError):
            ai_async._batch_evaluate_positions([state])
        assert calls == 2
        assert ai_async.neural_net is net_async and ai_async.use_neural_net is True

    assert not any("falling back to heuristic" in r.getMessage() for r in caplog.records)


def test_missing_checkpoint_two_same_seat_calls_and_valid_model_isolation(
    fast_service_client,
    temp_hex8_checkpoint: Path,
    monkeypatch,
) -> None:
    """Two consecutive same-seat calls with a missing checkpoint both report fallback and leave valid models neural."""
    client, orig_get_tier = fast_service_client
    orig_serving_path = main.serving_path
    monkeypatch.setattr(
        main,
        "serving_path",
        lambda _models_dir, tier: orig_serving_path(temp_hex8_checkpoint.parent, tier),
    )
    monkeypatch.setattr(
        main,
        "get_ladder_tier_config",
        lambda d, b, n: replace(orig_get_tier(d, b, n), think_time_ms=min(orig_get_tier(d, b, n).think_time_ms, 500)),
    )
    # 1. Two consecutive calls for the exact same game_id and seat on square19 D6 (missing checkpoint in temp_hex8 dir).
    missing_state = create_initial_state(BoardType.SQUARE19, 2, rules="standard")
    missing_state.id = f"same-seat-missing-{uuid4().hex[:6]}"
    payload = {
        "game_state": _as_the_site_sends(missing_state),
        "player_number": 1,
        "difficulty": 6,
        "seed": 7,
    }
    for _ in range(2):
        resp = client.post("/ai/move", json=payload)
        data = _assert_valid_move_response(missing_state, resp)
        assert data["use_neural_net"] is False
        assert data["fallback_reason"] == "requested_neural_net_unavailable"
        assert not main.ai_instances

    # 2. A different game/config with a valid checkpoint on disk still runs neural with no fallback.
    valid_state = create_initial_state(BoardType.HEX8, 2, rules="standard")
    valid_state.id = f"valid-model-after-missing-{uuid4().hex[:6]}"
    resp_valid = client.post(
        "/ai/move",
        json={
            "game_state": _as_the_site_sends(valid_state),
            "player_number": 1,
            "difficulty": 6,
            "ai_type": AIType.DESCENT.value,
            "seed": 7,
        },
    )
    data_valid = _assert_valid_move_response(valid_state, resp_valid, expect_no_fallback=True)
    assert data_valid["use_neural_net"] is True
    assert data_valid["model_sha256"] == checkpoint_digest(temp_hex8_checkpoint)


@pytest.mark.parametrize("override_ai", [AIType.GUMBEL_MCTS, AIType.DESCENT, AIType.MCTS])
def test_explicit_cnn_ai_type_at_minimax_tier_does_not_inherit_nnue_model_id(
    fast_service_client,
    temp_hex8_checkpoint: Path,
    monkeypatch,
    override_ai: AIType,
) -> None:
    """Explicit CNN ai_type at D5 (MINIMAX tier) must not inherit nnue_hex8_2p as its CNN checkpoint id."""
    client, orig_get_tier = fast_service_client
    monkeypatch.setattr(main, "_should_cache_ai", lambda *_: False)
    monkeypatch.setattr(
        main,
        "get_ladder_tier_config",
        lambda d, b, n: replace(orig_get_tier(d, b, n), think_time_ms=min(orig_get_tier(d, b, n).think_time_ms, 500)),
    )
    state = create_initial_state(BoardType.HEX8, 2, rules="standard")
    state.id = f"override-{override_ai.value}-{uuid4().hex[:6]}"
    resp = client.post(
        "/ai/move",
        json={
            "game_state": _as_the_site_sends(state),
            "player_number": 1,
            "difficulty": 5,
            "ai_type": override_ai.value,
            "seed": 7,
        },
    )
    data = _assert_valid_move_response(state, resp, expect_no_fallback=True)
    assert data["ai_type"] == override_ai.value
    assert data["use_neural_net"] is True
    assert data["model_id"] in {temp_hex8_checkpoint.name, "ringrift_best_hex8_2p.pth"}
    assert data["model_sha256"] == checkpoint_digest(temp_hex8_checkpoint)


def test_explicit_minimax_at_cnn_tier_does_not_inherit_cnn_model_id(
    fast_service_client,
    monkeypatch,
) -> None:
    """Explicit minimax at D7 (DESCENT tier) must not inherit ringrift_best_* CNN model_id."""
    client, _ = fast_service_client
    seen_configs: list[AIConfig] = []

    def _capture_create(ai_type, player, config, board_type):
        seen_configs.append(config)
        return main._create_ai_instance(
            AIType.RANDOM, player, AIConfig(difficulty=1, rngSeed=1), board_type=board_type
        )

    monkeypatch.setattr(main, "_create_ai_for_request", _capture_create)
    state = create_initial_state(BoardType.HEX8, 2, rules="standard")
    state.id = f"override-minimax-{uuid4().hex[:6]}"
    resp = client.post(
        "/ai/move",
        json={
            "game_state": _as_the_site_sends(state),
            "player_number": 1,
            "difficulty": 7,
            "ai_type": AIType.MINIMAX.value,
            "seed": 7,
        },
    )
    assert resp.status_code == 200, resp.text
    assert seen_configs and seen_configs[0].nn_model_id is None


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_new_ladder_all_levels_and_midturn_phases_under_today_rules(
    fast_service_client,
    monkeypatch,
    board: BoardType,
) -> None:
    client, _ = fast_service_client
    monkeypatch.setenv("RINGRIFT_NEW_LADDER", "1")
    _, rows = NEW_LADDERS[board]
    states = _build_midturn_states(board, 2)
    for phase_name in ("opening", "movement", "jump", "line", "area"):
        state = states[phase_name]
        for level in range(1, len(rows) + 1):
            st = state.model_copy(update={"id": f"nl-{state.id}-l{level}-{uuid4().hex[:6]}"})
            resp = client.post(
                "/ai/move",
                json={
                    "game_state": _as_the_site_sends(st),
                    "player_number": st.current_player,
                    "difficulty": level,
                    "seed": 7,
                },
            )
            _assert_valid_move_response(
                st, resp, expect_no_fallback=True, allow_search_incomplete=True
            )
        main.ai_instances.clear()


@pytest.mark.parametrize("mode", ["batch", "tensor"])
@pytest.mark.parametrize(
    "rules_options",
    [
        rules_for_new_game(BoardType.SQUARE8, 2, rules="standard"),
        {"scoring": "multiplier", "pointsTarget": 48, "ringsPerPlayer": 24},
        {"territoryClaim": "keep-a-stack"},
        {"territoryRules": "land-target"},
        {"landTarget": "alone"},
        {"claimStacks": "one-player"},
        {"realMoves": "played"},
        {"leaveRing": "either"},
    ],
)
def test_moves_batch_rejects_gpu_unsupported_rules_with_422(
    fast_service_client,
    mode: str,
    rules_options: dict,
) -> None:
    client, _ = fast_service_client
    base = create_initial_state(BoardType.SQUARE8, 2)
    state = GameState.model_validate({**base.model_dump(by_alias=True), "rulesOptions": rules_options})
    resp = client.post(
        "/ai/moves_batch",
        json={
            "game_states": [_as_the_site_sends(state)],
            "player_numbers": [1],
            "difficulty": 5,
            "mode": mode,
            "device": "cpu",
            "simulation_budget": 10,
        },
    )
    assert resp.status_code == 422, f"expected 422, got {resp.status_code}: {resp.text[:200]}"
    assert "GPU engine does not know" in resp.text


def test_auxiliary_endpoints_variants_turn_clock_and_forced_elimination_under_today_rules(
    fast_service_client,
    monkeypatch,
) -> None:
    client, _ = fast_service_client

    # 1. Auxiliary endpoints on mid-turn today's-rules states.
    states = _build_midturn_states(BoardType.SQUARE8, 2)
    for phase_name in ("opening", "movement", "jump", "line", "area"):
        st = states[phase_name]
        body = _as_the_site_sends(st)
        r_eval = client.post("/ai/evaluate", json={"game_state": body, "player_number": 1})
        assert r_eval.status_code == 200 and math.isfinite(r_eval.json()["score"])
        r_pos = client.post("/ai/evaluate_position", json={"game_state": body})
        assert r_pos.status_code == 200
        mv = _RULES_ENGINE.get_valid_moves(st, st.current_player)[0]
        r_rule = client.post(
            "/rules/evaluate_move",
            json={"game_state": body, "move": mv.model_dump(mode="json", by_alias=True)},
        )
        assert r_rule.status_code == 200 and r_rule.json()["valid"] is True

    # 2. All five /ai/choice/* endpoints under today's rules (including NEW_LADDER D17).
    monkeypatch.setenv("RINGRIFT_NEW_LADDER", "1")
    line_body = _as_the_site_sends(states["line"])
    choice_requests = [
        (
            "/ai/choice/line_reward_option",
            {
                "game_state": line_body,
                "player_number": 1,
                "difficulty": 17,
                "options": [
                    "option_1_collapse_all_and_eliminate",
                    "option_2_min_collapse_no_elimination",
                ],
            },
        ),
        (
            "/ai/choice/ring_elimination",
            {
                "game_state": line_body,
                "player_number": 1,
                "difficulty": 17,
                "options": [
                    {
                        "stackPosition": {"x": 0, "y": 0},
                        "capHeight": 1,
                        "totalHeight": 2,
                        "ringsToEliminate": 1,
                        "moveId": "m1",
                    }
                ],
            },
        ),
        (
            "/ai/choice/region_order",
            {
                "game_state": line_body,
                "player_number": 1,
                "difficulty": 17,
                "options": [
                    {
                        "regionId": "r1",
                        "size": 2,
                        "representativePosition": {"x": 0, "y": 0},
                        "moveId": "m1",
                    }
                ],
            },
        ),
        (
            "/ai/choice/line_order",
            {
                "game_state": line_body,
                "player_number": 1,
                "difficulty": 17,
                "options": [
                    {"lineId": "l1", "markerPositions": [{"x": 0, "y": 0}], "moveId": "m1"}
                ],
            },
        ),
        (
            "/ai/choice/capture_direction",
            {
                "game_state": line_body,
                "player_number": 1,
                "difficulty": 17,
                "options": [
                    {
                        "targetPosition": {"x": 1, "y": 0},
                        "landingPosition": {"x": 2, "y": 0},
                        "capturedCapHeight": 1,
                    }
                ],
            },
        ),
    ]
    for endpoint, payload in choice_requests:
        rc = client.post(endpoint, json=payload)
        assert rc.status_code == 200, f"{endpoint}: {rc.status_code} {rc.text[:200]}"
    assert client.get("/internal/ladder/health").status_code == 200
    monkeypatch.delenv("RINGRIFT_NEW_LADDER", raising=False)
    assert client.get("/internal/ladder/health").status_code == 200

    # 3. turn_steps_ms round-trip across opening -> movement on turn-limited tiers (D5, D7).
    for level in (5, 7):
        st = create_initial_state(BoardType.SQUARE8, 2, rules="standard")
        st.id = f"tr-clock-d{level}-{uuid4().hex[:6]}"
        r_open = client.post(
            "/ai/move",
            json={
                "game_state": _as_the_site_sends(st),
                "player_number": 1,
                "difficulty": level,
                "seed": 7,
            },
        )
        d_open = _assert_valid_move_response(
            st, r_open, expect_no_fallback=True, allow_search_incomplete=True
        )
        assert isinstance(d_open["turn_steps_ms"], dict) and d_open["turn_steps_ms"]
        st_next = GameEngine.apply_move(st, Move.model_validate(d_open["move"]))
        if st_next.current_player == 1 and st_next.current_phase == GamePhase.MOVEMENT:
            r_mov = client.post(
                "/ai/move",
                json={
                    "game_state": _as_the_site_sends(st_next),
                    "player_number": 1,
                    "difficulty": level,
                    "seed": 7,
                    "turn_steps_ms": d_open["turn_steps_ms"],
                },
            )
            d_mov = _assert_valid_move_response(
                st_next, r_mov, expect_no_fallback=True, allow_search_incomplete=True
            )
            assert isinstance(d_mov["turn_steps_ms"], dict) and len(d_mov["turn_steps_ms"]) >= 2

    # 4. Real blocked forced_elimination phase under today's rules.
    fe = create_initial_state(BoardType.SQUARE8, 2, rules="standard")
    fe.players[0].rings_in_hand = 0
    for x in range(8):
        for y in range(8):
            if (x, y) not in ((0, 0), (7, 7)):
                fe.board.collapsed_spaces[f"{x},{y}"] = 2
    fe.board.stacks["0,0"] = _stack(Position(x=0, y=0), [1, 1])
    fe.board.stacks["7,7"] = _stack(Position(x=7, y=7), [2, 2])
    fe.current_phase = GamePhase.FORCED_ELIMINATION
    fe.current_player = 1
    for level in (1, 2, 5, 10):
        s_fe = fe.model_copy(update={"id": f"tr-fe-d{level}-{uuid4().hex[:6]}"})
        r_fe = client.post(
            "/ai/move",
            json={
                "game_state": _as_the_site_sends(s_fe),
                "player_number": 1,
                "difficulty": level,
                "seed": 7,
            },
        )
        d_fe = _assert_valid_move_response(
            s_fe, r_fe, expect_no_fallback=True, allow_search_incomplete=True
        )
        assert d_fe["move"]["type"] == MoveType.FORCED_ELIMINATION.value

    # 5. The other rules a new game can have, and the claim rule for three players switched by itself.
    for board, nplayers, rules_name, opts in (
        (BoardType.SQUARE8, 2, "simple", {}),
        (BoardType.SQUARE8, 2, "expert", {}),
        (BoardType.SQUARE8, 3, "standard", {"claim_stacks": False}),
        (BoardType.SQUARE19, 2, "sudden-death", {}),
    ):
        base = create_initial_state(board, nplayers, rules=rules_name)
        ro = rules_for_new_game(board, nplayers, rules=rules_name, **opts)
        st = GameState.model_validate({**base.model_dump(by_alias=True), "rulesOptions": ro})
        st.id = f"tr-var-{rules_name}-{uuid4().hex[:6]}"
        r_var = client.post(
            "/ai/move",
            json={
                "game_state": _as_the_site_sends(st),
                "player_number": 1,
                "difficulty": 5,
                "seed": 7,
            },
        )
        _assert_valid_move_response(st, r_var)

    # 6. Rules-only square10 board is cleanly rejected with 422.
    st10 = create_initial_state(BoardType.SQUARE10, 2, rules="standard")
    r10 = client.post(
        "/ai/move",
        json={
            "game_state": _as_the_site_sends(st10),
            "player_number": 1,
            "difficulty": 5,
            "seed": 7,
        },
    )
    assert r10.status_code == 422
