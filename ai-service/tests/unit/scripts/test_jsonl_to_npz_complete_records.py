"""A failed event must not leave any policy or value rows in a later export."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.models import BoardType, GameStatus, MoveType
from scripts import jsonl_to_npz as exporter
from scripts.generate_final_ranking_cases import build_position


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("seats", [2, 3, 4])
@pytest.mark.parametrize("case", ["lying_snapshot", "failed_seventh", "unfinished", "late_failure", "bool_winner"])
def test_all_rows_require_a_verified_outcome(tmp_path, monkeypatch, gpu, seats, case):
    monkeypatch.setenv("RINGRIFT_MIN_MOVES", "6")
    final = build_position(1, [(0, v) for v in [30, 8, 5, 2][:seats]])

    def state(step, winner=None):
        return SimpleNamespace(
            step=step, winner=winner, current_player=1, current_phase="movement",
            board=final.board, players=final.players, move_history=[],
            game_status=GameStatus.COMPLETED if winner else GameStatus.ACTIVE,
        )

    def apply(s, m, **kwargs):
        if m.case == "failed_seventh" and s.step == 6:
            raise ValueError("illegal last move")
        return state(s.step + 1, 1 if s.step == 6 and m.case != "unfinished" else None)

    def encode(move, board):
        if move.case == "late_failure" and move.index == 6:
            raise RuntimeError("encoder error after six valid rows")
        return 1

    monkeypatch.setattr(exporter, "_game_problem", lambda record: None)  # What is left must hold without it too
    monkeypatch.setattr(exporter, "deserialize_game_state", lambda d: state(7, d["winner"]) if "winner" in d else state(0))
    monkeypatch.setattr(exporter, "parse_move", lambda m: SimpleNamespace(type=MoveType.MOVE_STACK, **m))
    monkeypatch.setattr(exporter.GameEngine, "apply_move", apply)
    monkeypatch.setattr(exporter, "encode_state_with_history", lambda *a: (np.zeros(1), np.zeros(1)))
    monkeypatch.setattr(exporter, "encode_move_for_board", encode)
    encoder = SimpleNamespace(_extract_features=lambda s: (np.zeros(1), np.zeros(1)))

    def record(kind):
        return {
            "num_players": seats, "initial_state": {"start": True}, "board_type": "square8",
            "winner": True if kind == "bool_winner" else 1,
            "final_state": {"winner": 2 if kind == "lying_snapshot" else 1},
            "moves": [{"case": kind, "index": i} for i in range(7)],
        }

    source = tmp_path / "games.jsonl"
    source.write_text("".join(json.dumps(record(k)) + "\n" for k in ("good", case, "good")))
    *columns, stats = exporter.process_jsonl_file(
        source, encoder, BoardType.SQUARE8, None, None, None, 1, 3, 0, gpu_selfplay_mode=gpu
    )
    # A completed replay overrides stale metadata. No failed or partial game contributes rows.
    kept = 3 if case == "lying_snapshot" else 2
    assert (stats.games_processed, stats.games_skipped_error) == (kept, 3 - kept)
    assert stats.positions_extracted == 7 * kept
    assert all(len(column) == 7 * kept for column in columns[:-1])
    assert columns[2] == [1.0] * (7 * kept)
    assert all(row[0] == 1.0 and row[1] < 1.0 for row in columns[3])


@pytest.mark.parametrize("winner", [0, None])
def test_completed_two_seat_draw_is_neutral_even_with_unequal_scores(winner):
    state = SimpleNamespace(winner=winner, game_status=GameStatus.COMPLETED, players=[
        SimpleNamespace(player_number=seat, eliminated_rings=seat, territory_spaces=0) for seat in (1, 2)
    ])
    resolved = exporter._verified_jsonl_outcome(state, {"winner": 1}, 2)
    assert exporter.compute_multi_player_values(resolved, 2) == [0.0] * 4
    assert exporter._compute_multi_player_values_from_winner(resolved.winner, 2) == [0.0] * 4


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("source", ["run_gpu_selfplay.py", "gpu_canonical_export.py", "other.py"])
def test_failed_simulator_game_names_the_working_route(tmp_path, monkeypatch, gpu, source):
    monkeypatch.setattr(exporter, "encode_state_with_history", lambda *a: (np.zeros(1), np.zeros(1)))
    encoder = SimpleNamespace(_extract_features=lambda s: (np.zeros(1), np.zeros(1)))
    illegal = {"type": "move_stack", "player": 1, "from": {"x": 0, "y": 0}, "to": {"x": 0, "y": 1}}
    games = tmp_path / "games.jsonl"
    games.write_text(json.dumps({
        "board_type": "square8", "num_players": 3, "winner": 1, "source": source, "moves": [illegal],
    }) + "\n")

    def convert():
        return exporter.process_jsonl_file(
            games, encoder, BoardType.SQUARE8, None, None, None, 1, 3, 0, gpu_selfplay_mode=gpu
        )

    if source == "other.py":
        assert convert()[-1].games_left_out == {"illegal_move": 1}
    else:
        with pytest.raises(exporter.ConversionError, match="import_gpu_selfplay_to_db.py, then scripts/export_replay"):
            convert()
