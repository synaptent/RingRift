"""Synthetic stored moves must keep their policy labels in replay samples."""

from __future__ import annotations

import json
import sqlite3

import pytest

from app.ai.canonical_move_encoding import encode_move_for_board
from app.db.replay_serialization import _serialize_move
from app.models import BoardState, BoardType, Move, MoveType, Position
from scripts.prioritized_replay import build_buffer_from_database


def samples(path, board_type, games):
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, game_status TEXT, winner INTEGER);
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, player INTEGER, move_json TEXT);
            """
        )
        for game_id, moves in games.items():
            conn.execute("INSERT INTO games VALUES (?,?,2,'completed',1)", (game_id, board_type.value))
            for number, (actor, raw) in enumerate(moves):
                conn.execute("INSERT INTO game_moves VALUES (?,?,?,?)", (game_id, number, actor, raw))
        conn.commit()
    finally:
        conn.close()
    buffer = build_buffer_from_database(path, capacity=32)
    return {(item.game_id, item.move_idx): (item.action, item.value_target) for item in buffer.tree.data[: len(buffer)]}


@pytest.mark.parametrize(
    ("kind", "size", "pos"),
    [
        (BoardType.SQUARE8, 8, Position(x=2, y=1)),
        (BoardType.SQUARE19, 19, Position(x=12, y=9)),
        (BoardType.HEX8, 9, Position(x=1, y=0, z=-1)),
        (BoardType.HEXAGONAL, 25, Position(x=-3, y=2, z=1)),
    ],
)
def test_serialized_move_without_action_idx_uses_the_board_encoder(tmp_path, kind, size, pos):
    board = BoardState(type=kind, size=size)
    move = Move(id="place", type=MoveType.PLACE_RING, player=1, to=pos, placement_count=2)
    expected = encode_move_for_board(move, board)
    assert expected > 0
    raw = _serialize_move(move)
    assert "action_idx" not in json.loads(raw)
    wrapped = json.dumps({"move_json": raw, "move_type": "place_ring", "player": 1})
    games = {"direct": [(1, raw)], "legacy": [(1, wrapped)]}
    assert samples(tmp_path / "synthetic.db", kind, games) == {
        ("direct", 0): (expected, 1.0),
        ("legacy", 0): (expected, 1.0),
    }


def test_preserves_explicit_indices_and_scores_consecutive_moves_by_the_recorded_player(tmp_path):
    board = BoardState(type=BoardType.SQUARE8, size=8)
    start = Position(x=1, y=0)
    place = Move(id="a", type=MoveType.PLACE_RING, player=1, to=start)
    step = Move(id="b", type=MoveType.MOVE_STACK, player=1, from_pos=start, to=Position(x=2, y=0))
    games = {
        "old": [(1, '{"action_idx":0}'), (2, '{"action_idx":27}')],
        "moves": [(1, _serialize_move(place)), (1, _serialize_move(step))],
    }
    assert samples(tmp_path / "synthetic.db", board.type, games) == {
        ("old", 0): (0, 1.0),
        ("old", 1): (27, 0.0),
        ("moves", 0): (encode_move_for_board(place, board), 1.0),
        ("moves", 1): (encode_move_for_board(step, board), 1.0),
    }


def test_unreadable_or_conflicting_games_cannot_supply_made_up_actions(tmp_path):
    valid = (1, '{"action_idx":0}')
    raw = _serialize_move(Move(id="a", type=MoveType.PLACE_RING, player=1, to=Position(x=3, y=0)))
    games = {
        "ok": [valid],
        "unreadable": [valid, (2, "{")],
        "not-move": [(1, "{}")],
        "missing-seat": [(None, '{"action_idx":2}')],
        "wrong-seat": [(2, raw)],
        "illegal-seat": [(3, '{"action_idx":1}')],
        "bad-index": [(1, '{"action_idx":true}')],
        "negative": [(1, '{"action_idx":-1}')],
        "too-large": [(1, '{"action_idx":1000000}')],
        "no-target": [valid, (1, '{"player":1,"type":"place_ring","id":"b"}')],
    }
    assert samples(tmp_path / "synthetic.db", BoardType.SQUARE8, games) == {("ok", 0): (0, 1.0)}


def test_rules_only_board_is_not_implicitly_treated_as_square19(tmp_path):
    games = {"unsupported": [(1, '{"action_idx":0}')]}
    assert samples(tmp_path / "synthetic.db", BoardType.SQUARE10, games) == {}


def test_unrepresentable_moves_never_become_the_first_placement(tmp_path, caplog):
    move = Move(id="a", type=MoveType.MOVE_STACK, player=1, from_pos=Position(x=1, y=0), to=Position(x=2, y=0))
    data = json.loads(_serialize_move(move))
    games = {
        "top": [(1, json.dumps({**data, "leaves": "top"}))],
        "bottom": [(1, json.dumps({**data, "leaves": "bottom"}))],
        "joined": [(1, json.dumps({**data, "direction": {"x": -1, "y": 0}}))],
        "outside": [(1, json.dumps({**data, "to": {"x": 30, "y": 0}}))],
        "unreadable": [(1, "{")],
        "ok": [(1, json.dumps({**data, "leaves": "top"})), (2, '{"action_idx":0}')],
    }
    assert samples(tmp_path / "synthetic.db", BoardType.SQUARE8, games) == {("ok", 1): (0, 0.0)}
    assert "unreadable games=1, unencodable moves=5" in caplog.text


def test_inline_history_uses_the_same_encodings_and_never_guesses_the_mover(tmp_path):
    path = tmp_path / "synthetic-inline.db"
    pos = Position(x=2, y=1)
    move = Move(id="place", type=MoveType.PLACE_RING, player=1, to=pos, placement_count=1)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, status TEXT, "
            "winner INTEGER, move_history TEXT)"
        )
        conn.executemany(
            "INSERT INTO games VALUES (?, 'square8', 2, 'completed', 1, ?)",
            [
                ("good", json.dumps([json.loads(_serialize_move(move)), {"player": 1, "action_idx": 0}])),
                ("bad", '[{"player":1,"action_idx":4},{"action_idx":11}]'),
                ("missing", '[{"player":1}]'),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    buffer = build_buffer_from_database(path, capacity=8)
    assert [
        (item.game_id, item.move_idx, item.action, item.value_target) for item in buffer.tree.data[: len(buffer)]
    ] == [
        ("good", 0, 30, 1.0),
        ("good", 1, 0, 1.0),
    ]
