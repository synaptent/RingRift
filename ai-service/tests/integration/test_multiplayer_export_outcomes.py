"""3p/4p exports keep only games that replay to a result under the current rules.

Losing seats are ranked from the final position, so a replay that stops early
or never reaches a result has no usable value target (audit of 22 Dec 2026:
half of the stopped hex8 4p games ranked the losers wrongly).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.ai.random_ai import RandomAI
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GamePhase, GameStatus, MoveType
from app.training.export_cache import _get_cache_key
from app.training.export_core import compute_multi_player_values, resolve_multiplayer_outcome
from app.training.initial_state import create_initial_state
from app.training.parallel_encoding import _encode_single_game
from app.utils.checksum_utils import compute_string_checksum
from app.utils.numpy_utils import safe_load_npz
from scripts.export_replay_dataset import main as export_main


def _play(num_players: int, seed: int, max_moves: int = 3000):
    initial = create_initial_state(board_type=BoardType.HEX8, num_players=num_players)
    ais = {
        p: RandomAI(p, AIConfig(difficulty=1, randomness=0.0, rng_seed=seed + p * 17))
        for p in range(1, num_players + 1)
    }
    state, moves = initial, []
    while state.game_status == GameStatus.ACTIVE and len(moves) < max_moves:
        move = ais[state.current_player].select_move(state)
        state = GameEngine.apply_move(state, move, trace_mode=True)
        moves.append(move)
    return initial, moves, state


@pytest.fixture(scope="module")
def finished_4p():
    initial, moves, final = _play(4, seed=5)
    assert final.game_status == GameStatus.COMPLETED
    return initial, moves, final


@pytest.fixture(autouse=True)
def _isolate_export(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    def no_manifest():
        raise RuntimeError("tests must not touch the real cluster manifest")

    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", no_manifest)
    monkeypatch.setattr("app.coordination.event_emission_helpers.safe_emit_event_async", AsyncMock(return_value=False))


def _export_sequential(tmp_path: Path, initial, moves, final, winner: int, players: int, *extra: str):
    """Values and move numbers from the sequential exporter, or None when nothing was written."""
    db_path, out = tmp_path / "games.db", tmp_path / "experimental_out.npz"
    GameReplayDB(str(db_path)).store_game(
        game_id="g",
        initial_state=initial,
        final_state=final.model_copy(update={"winner": winner, "game_status": GameStatus.COMPLETED}),
        moves=moves,
        metadata={"source": "test", "termination_reason": "territory"},
        store_history_entries=False,  # old records need not replay
        snapshot_interval=0,
    )
    export_main(
        [
            "--db", str(db_path), "--board-type", "hex8", "--num-players", str(players),
            "--output", str(out), "--encoder-version", "v2", "--board-aware-encoding",
            "--single-threaded", "--allow-noncanonical", "--no-strict", "--min-moves", "2", *extra,
        ]
    )
    if not out.exists():
        return None
    with safe_load_npz(out) as data:
        return data["values_mp"][:, :4], data["move_numbers"]


def _export_parallel(initial, moves, winner: int, players: int):
    result = _encode_single_game(
        game_data={"game_id": "g", "initial_state": initial, "moves": moves, "final_state": None, "winner": winner},
        board_type_str="hex8", num_players=players, encoder_version="v2", feature_version=2,
        history_length=3, sample_every=1, use_board_aware_encoding=True,
    )
    if not result.samples:
        return None, result.error
    return (
        np.stack([s.values_mp for s in result.samples]),
        np.asarray([s.move_number for s in result.samples]),
    ), result.error


def test_game_that_ends_earlier_now(tmp_path, finished_4p) -> None:
    """Old rules played on past the end and stored another winner.

    The replay filter leaves such a game out of an export. The encoder alone, given a
    game that is in no database, stops at the end and takes the winner of the replay.
    """
    initial, moves, final = finished_4p
    stored = final.winner % 4 + 1
    recorded = [*moves, *moves[:6]]
    expected = compute_multi_player_values(final, num_players=4)

    assert _export_sequential(tmp_path, initial, recorded, final, stored, 4) is None
    (values, move_numbers), error = _export_parallel(initial, recorded, stored, 4)

    assert error is None
    np.testing.assert_allclose(values, np.tile(expected, (len(values), 1)), atol=1e-6)
    assert move_numbers.max() < len(moves)


def test_game_that_hits_an_illegal_move_is_skipped(tmp_path, finished_4p) -> None:
    initial, moves, final = finished_4p
    at = next(i for i, m in enumerate(moves) if i > 20 and m.type == MoveType.PLACE_RING)
    broken = [*moves[:at], moves[at].model_copy(update={"placement_count": 0}), *moves[at + 1 :]]

    assert _export_sequential(tmp_path, initial, broken, final, final.winner, 4) is None
    parallel, error = _export_parallel(initial, broken, final.winner, 4)
    assert parallel is None
    assert error == "replay_unusable:illegal_move"


def test_game_that_never_reaches_a_result_is_skipped(tmp_path) -> None:
    initial, moves, final = _play(4, seed=101, max_moves=10)

    assert _export_sequential(tmp_path, initial, moves, final, 2, 4) is None
    parallel, error = _export_parallel(initial, moves, 2, 4)
    assert parallel is None
    assert error == "replay_unusable:undecided"


def test_two_player_cut_off_game_is_left_out_of_an_export(tmp_path) -> None:
    initial, moves, final = _play(2, seed=101, max_moves=10)

    assert _export_sequential(tmp_path, initial, moves, final, 2, 2) is None
    (values, _), _ = _export_parallel(initial, moves, 2, 2)  # In no database
    np.testing.assert_allclose(values, np.tile([-1.0, 1.0, 0.0, 0.0], (len(values), 1)))


@pytest.mark.parametrize(("option", "limit"), [("--max-move-index", "15"), ("--max-samples", "16")])
def test_export_limit_shortens_samples_but_not_the_label(tmp_path, finished_4p, option, limit) -> None:
    initial, moves, final = finished_4p
    values, move_numbers = _export_sequential(
        tmp_path, initial, moves, final, final.winner, 4, option, limit
    )
    if option == "--max-samples":
        assert len(move_numbers) == 16
    else:
        assert move_numbers.max() <= 15
    np.testing.assert_allclose(
        values, np.tile(compute_multi_player_values(final, num_players=4), (len(values), 1)), atol=1e-6
    )


def test_win_declared_before_the_last_payment_keeps_the_stored_winner(finished_4p) -> None:
    """Old records stop once the winner is over the threshold, with a payment still due."""
    _, _, final = finished_4p
    seat = final.winner
    owing = final.model_copy(
        update={
            "game_status": GameStatus.ACTIVE,
            "winner": None,
            "current_phase": GamePhase.TERRITORY_PROCESSING,
            "players": [
                p.model_copy(update={"eliminated_rings": final.victory_threshold})
                if p.player_number == seat
                else p.model_copy(update={"eliminated_rings": 1})
                for p in final.players
            ],
        }
    )

    resolved, reason = resolve_multiplayer_outcome(owing, seat, 4)
    assert reason is None
    assert resolved.winner == seat
    assert owing.winner is None  # the replayed state itself is left alone

    assert resolve_multiplayer_outcome(owing, seat % 4 + 1, 4) == (None, "undecided")
    still_to_move = owing.model_copy(update={"current_phase": GamePhase.MOVEMENT})
    assert resolve_multiplayer_outcome(still_to_move, seat, 4) == (None, "undecided")
    assert resolve_multiplayer_outcome(owing, seat, 4, stopped_by="illegal_move") == (None, "illegal_move")


def test_only_seat_with_material_left_has_won(finished_4p) -> None:
    """Old records also stop once nobody else has a ring left, without the three rounds (R172)."""
    initial, moves, _ = finished_4p
    state = initial
    for move in moves:
        state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
        if state.board.stacks:
            last_with_stacks = state
    seat, stack = next(
        (s.controlling_player, s) for s in last_with_stacks.board.stacks.values()
    )
    alone = last_with_stacks.model_copy(deep=True)
    alone.game_status, alone.winner = GameStatus.ACTIVE, None
    alone.current_phase = GamePhase.LINE_PROCESSING
    alone.board.collapsed_spaces.clear()
    key = next(k for k, s in last_with_stacks.board.stacks.items() if s is stack)
    alone.board.stacks = {key: stack.model_copy(update={"rings": [seat], "stack_height": 1, "cap_height": 1})}
    for player in alone.players:
        player.rings_in_hand = 0
        player.eliminated_rings = 5

    for phase in (GamePhase.LINE_PROCESSING, GamePhase.RING_PLACEMENT):
        alone.current_phase = phase
        resolved, reason = resolve_multiplayer_outcome(alone, seat, 4)
        assert reason is None
        assert (resolved.winner, resolved.game_status) == (seat, GameStatus.COMPLETED)
        assert alone.game_status == GameStatus.ACTIVE
        assert resolve_multiplayer_outcome(alone, seat % 4 + 1, 4) == (None, "undecided")
    # With one opposing ring left there is no such win.
    alone.players[seat % 4].rings_in_hand = 1
    assert resolve_multiplayer_outcome(alone, seat, 4) == (None, "undecided")


def test_out_of_range_stored_winner_is_skipped(finished_4p) -> None:
    _, _, final = finished_4p
    assert resolve_multiplayer_outcome(final, 7, 4) == (None, "invalid_winner")


def test_cached_multiplayer_exports_with_old_labels_are_not_reused(tmp_path) -> None:
    out = str(tmp_path / "out.npz")
    old = {n: compute_string_checksum(f"hex8_{n}p_{out}", algorithm="md5", truncate=16) for n in (2, 3, 4)}
    assert _get_cache_key("hex8", 2, out) == old[2]
    assert _get_cache_key("hex8", 3, out) != old[3]
    assert _get_cache_key("hex8", 4, out) != old[4]
    # Files from before places followed RR-CANON-R175 to R179.
    before = compute_string_checksum(f"hex8_3p_{out}_replayed_outcome", algorithm="md5", truncate=16)
    assert _get_cache_key("hex8", 3, out) != before


@pytest.mark.parametrize("policy", [
    {"unmapped": float("nan")}, {"unmapped": 1}, {}, [], {"unknown": 0.5, "known": 0.5},
])
def test_corrupt_db_policy_aborts_before_sampling(tmp_path, finished_4p, monkeypatch, policy):
    from app.training.mcts_labeling import build_move_key

    initial, moves, final = finished_4p
    dst = tmp_path / "experimental_out.npz"
    dst.write_bytes(b"previous")
    # Index 1 is excluded from sampling. A corrupt distribution must still fail.
    if "known" in policy:
        policy = {"unknown": 0.5, build_move_key(moves[1]): 0.5}
    monkeypatch.setattr(GameReplayDB, "get_move_probs_batch", lambda self, ids: {"g": {1: policy}})
    with pytest.raises(ValueError, match="(?i)policy|move_probs"):
        _export_sequential(tmp_path, initial, moves, final, final.winner, 4, "--sample-every", "2")
    assert dst.read_bytes() == b"previous"


def test_db_legal_named_policy_keeps_all_mass(tmp_path, finished_4p, monkeypatch):
    from app.training.mcts_labeling import build_move_key

    initial, moves, final = finished_4p
    after_placement = GameEngine.apply_move(initial, moves[0], trace_mode=True)
    choices = GameEngine.get_valid_moves(after_placement, after_placement.current_player)
    keys = list(dict.fromkeys(build_move_key(m) for m in choices))[:2]
    policy = dict(zip(keys, [2e38, 2e38], strict=True))
    placements = GameEngine.get_valid_moves(initial, initial.current_player)
    choices_at_first_cell = {m.placement_count: str(m) for m in placements if m.to == placements[0].to}
    first = {choices_at_first_cell[1]: 0.75, choices_at_first_cell[2]: 0.25}
    monkeypatch.setattr(GameReplayDB, "get_move_probs_batch", lambda self, ids: {"g": {0: first, 1: policy}})
    assert _export_sequential(tmp_path, initial, moves, final, final.winner, 4) is not None
    with safe_load_npz(tmp_path / "experimental_out.npz") as data:
        assert data["move_numbers"][0] == 0
        np.testing.assert_allclose(np.asarray(data["policy_values"][0], dtype=float), [0.75, 0.25])
        row, = np.where(data["move_numbers"] == 1)[0]
        np.testing.assert_allclose(np.asarray(data["policy_values"][row], dtype=float), [0.5, 0.5])


def test_db_cannot_substitute_bookkeeping_with_the_same_slot(tmp_path, finished_4p, monkeypatch):
    from app.ai.canonical_move_encoding import encode_move_for_board
    from app.training.search_policy import search_key

    initial, moves, final = finished_4p
    i = next(i for i, m in enumerate(moves) if m.type == MoveType.NO_LINE_ACTION)
    wrong = moves[i].model_copy(update={"type": MoveType.NO_TERRITORY_ACTION})
    assert encode_move_for_board(wrong, initial.board) == encode_move_for_board(moves[i], initial.board)
    policy = {search_key(moves[i]): 0.5, search_key(wrong): 0.5}
    monkeypatch.setattr(GameReplayDB, "get_move_probs_batch", lambda self, ids: {"g": {i: policy}})
    dst = tmp_path / "experimental_out.npz"
    dst.write_bytes(b"previous")
    with pytest.raises(ValueError, match="Unmapped or ambiguous move_probs"):
        _export_sequential(tmp_path, initial, moves, final, final.winner, 4)
    assert dst.read_bytes() == b"previous"


def test_search_targets_through_sqlite_and_jsonl(finished_4p, tmp_path):
    """Replay one synthetic game through the real recorder and all three export paths."""
    import json
    from types import SimpleNamespace

    from torch.utils.data import DataLoader

    from app.ai.canonical_move_encoding import encode_move_for_board
    from app.db.game_replay_writer import GameWriter
    from app.rules.serialization import serialize_game_state, serialize_move
    from app.training.datasets import RingRiftDataset
    from app.training.search_policy import search_key, visit_policy
    from app.training.train_step import parse_batch
    from scripts.jsonl_to_npz import convert_jsonl_to_npz

    initial, moves, final = finished_4p
    placements = GameEngine.get_valid_moves(initial, initial.current_player)
    at_cell = {m.placement_count: m for m in placements if m.to == placements[-1].to}
    one, two = at_cell[1], at_cell[2]
    ai = SimpleNamespace(get_visit_distribution=lambda: ([two, one, one], [1, 1, 2]))
    policy = visit_policy(ai)
    expected = {encode_move_for_board(one, initial.board): 0.75, encode_move_for_board(two, initial.board): 0.25}
    bookkeeping = next(i for i, m in enumerate(moves) if m.type == MoveType.NO_LINE_ACTION)
    policies = {0: policy, bookkeeping: {search_key(moves[bookkeeping]): 1.0}}
    db_path = tmp_path / "experimental_visits.db"
    db = GameReplayDB(str(db_path))
    try:
        state = initial
        with GameWriter(db, "fixture", initial, snapshot_interval=0) as writer:
            for i, move in enumerate(moves):
                after = GameEngine.apply_move(state, move, trace_mode=True)
                writer.add_move(move, state_after=after, state_before=state, move_probs=policies.get(i))
                state = after
            writer.finalize(final, metadata={"source": "test", "termination_reason": "territory"})
        assert db.get_move_probs_batch(["fixture"]) == {"fixture": policies}
    finally:
        db.close()

    sql = tmp_path / "experimental_visits.npz"
    export_main(["--db", str(db_path), "--board-type", "hex8", "--num-players", "4",
                 "--output", str(sql), "--encoder-version", "v2", "--board-aware-encoding",
                 "--single-threaded", "--allow-noncanonical", "--no-strict", "--min-moves", "2"])
    record = dict(board_type="hex8", num_players=4, initial_state=serialize_game_state(initial),
                  winner=final.winner, moves=[serialize_move(m) for m in moves])
    for i, target in policies.items():
        record["moves"][i]["mcts_policy"] = target
    src = tmp_path / "experimental_visits.jsonl"
    src.write_text(json.dumps(record) + "\n")
    paths = [sql]
    for gpu in (False, True):
        path = tmp_path / f"experimental_json_{gpu}.npz"
        convert_jsonl_to_npz([src], path, "hex8", gpu_selfplay_mode=gpu)
        paths.append(path)
    for path in paths:
        with safe_load_npz(path) as data:
            assert data["move_numbers"][0] == 0
            assert dict(zip(data["policy_indices"][0], data["policy_values"][0], strict=True)) == expected
            [row] = np.flatnonzero(data["move_numbers"] == bookkeeping)
            assert list(data["policy_indices"][row]) == [encode_move_for_board(moves[bookkeeping], initial.board)]
            assert list(data["policy_values"][row]) == [1.0]
            rows = len(data["move_numbers"])
        for multiplayer in (False, True):
            dataset = RingRiftDataset(
                str(path), board_type=BoardType.HEX8, augment_hex=False,
                use_multi_player_values=multiplayer, return_num_players=True,
            )
            assert len(dataset) == rows
            batch = parse_batch(next(iter(DataLoader(dataset, batch_size=1, num_workers=0))))
            target = batch.policy_targets[0].numpy()
            assert batch.num_players.tolist() == [4]
            assert {int(i): float(target[i]) for i in np.flatnonzero(target)} == expected



@pytest.mark.parametrize("fault", ["orphan", "bad_json", "gap"])
def test_bad_sqlite_policy_rows_block_publication(finished_4p, tmp_path, monkeypatch, fault):
    initial, moves, final = finished_4p
    original = GameReplayDB.get_move_probs_batch

    def corrupt(self, ids):
        if fault == "orphan":
            return {"g": {len(moves): {"unknown": 1.0}}}
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(tmp_path / "games.db")) as connection:
            connection.execute("UPDATE game_moves SET move_probs=? WHERE game_id='g' AND move_number=2",
                               ("{" if fault == "bad_json" else '{"unknown":1}',))
            if fault == "gap":
                connection.execute("DELETE FROM game_moves WHERE game_id='g' AND move_number=1")
            connection.commit()
        return original(self, ids)

    monkeypatch.setattr(GameReplayDB, "get_move_probs_batch", corrupt)
    out = tmp_path / "experimental_out.npz"
    out.write_bytes(b"previous")
    with pytest.raises(ValueError, match="move_probs"):
        _export_sequential(tmp_path, initial, moves, final, final.winner, 4)
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize(("flag", "width", "extractor"), [
    ("--include-heuristics", 21, "extract_heuristic_features"),
    ("--full-heuristics", 49, "extract_full_heuristic_features"),
])
def test_recompute_only_the_damaged_cached_vector(finished_4p, tmp_path, monkeypatch, flag, width, extractor):
    initial, moves, final = finished_4p
    db_path = tmp_path / "experimental_features.db"
    out = tmp_path / "experimental_features.npz"
    valid = np.full(width, 0.25, dtype=np.float32)
    recomputed = np.full(width, 0.75, dtype=np.float32)
    with GameReplayDB(str(db_path)) as db:
        db.store_game("game", initial, final, moves, store_history_entries=False, snapshot_interval=0)
        db.store_move_heuristics("game", 0, valid)
        db.store_move_heuristics("game", 1, np.full(width, np.nan, dtype=np.float32))

    monkeypatch.setattr(f"scripts.export_replay_dataset.{extractor}", lambda *args, **kwargs: recomputed)
    export_main([
        "--db", str(db_path), "--board-type", "hex8", "--num-players", "4",
        "--output", str(out), "--encoder-version", "v2", "--board-aware-encoding",
        "--single-threaded", "--allow-noncanonical", "--no-strict", "--min-moves", "2",
        "--max-move-index", "1", flag,
    ])
    with safe_load_npz(out) as data:
        np.testing.assert_array_equal(data["move_numbers"], [0, 1])
        np.testing.assert_array_equal(data["heuristics"], np.stack([valid, recomputed]))
