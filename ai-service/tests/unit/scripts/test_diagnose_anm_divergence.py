"""ANM diagnosis must inspect the game and position selected by the parity checker."""

import json
import sys
from dataclasses import replace

import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import (
    check_ts_python_replay_parity as parity,
    diagnose_anm_divergence as diagnosis,
)


def archive(tmp_path, board_type):
    path = tmp_path / f"experimental_{board_type.value}.db"
    initial = create_initial_state(board_type, num_players=2)
    state = initial
    moves = []
    states = [initial]
    for _ in range(5):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        move = (
            legal[0]
            if legal
            else GameEngine.synthesize_bookkeeping_move(
                GameEngine.get_phase_requirement(state, state.current_player), state
            )
        )
        moves.append(move)
        state = GameEngine.apply_move(state, move)
        states.append(state)
    with GameReplayDB(str(path)) as db:
        db.store_game("game", initial, state, moves)
    return path, states


def finding(k, **extra):
    return {"game_id": "game", "diverged_at": k, "mismatch_kinds": ["anm_state"], **extra}


def diagnose(tmp_path, payload):
    report = tmp_path / "gate.json"
    report.write_text(json.dumps(payload))
    diagnosis.analyze_divergence_from_gate(report, verbose=True)


def test_direct_checker_report_keeps_matching_hash_warning(tmp_path, monkeypatch, capsys):
    path, states = archive(tmp_path, BoardType.HEX8)
    report = tmp_path / "parity_results.json"

    # Use the checker's real classification and JSON writer, changing just the TS flag.
    def warning(db_path, game_id, **kwargs):
        with GameReplayDB(str(db_path), read_only=True) as db:
            py = parity.summarize_python_initial_state(db, game_id)
        ts = replace(py, is_anm=not py.is_anm)
        return parity.GameParityResult(str(db_path), game_id, "good", None, 5, 5, 0, py, ts, ["anm_state"])

    monkeypatch.setattr(parity, "check_game_parity", warning)
    monkeypatch.setattr(sys, "argv", ["check", "--db", str(path), "--compact", "--summary-json", str(report)])
    monkeypatch.setitem(sys.modules, "app.distributed.event_helpers", None)
    monkeypatch.setitem(sys.modules, "app.coordination.event_router", None)
    with pytest.raises(SystemExit) as exit_info:
        parity.main()
    assert exit_info.value.code == 1  # Matching-hash warnings still block a canonical pass.
    assert json.loads(report.read_text())["games_with_anm_warning_only"] == 1
    capsys.readouterr()
    diagnosis.analyze_divergence_from_gate(report)
    out = capsys.readouterr().out
    assert "ANM failures: 0" in out and "ANM warnings: 1" in out
    assert "Warning 1: game @ k=0" in out
    assert f"Phase: {states[0].current_phase}" in out


@pytest.mark.parametrize("k", [0, 1, 2, 5])
def test_gate_uses_opening_or_post_move_and_row_database(tmp_path, k, capsys):
    other, _ = archive(tmp_path, BoardType.SQUARE8)
    path, states = archive(tmp_path, BoardType.HEXAGONAL)
    entry = finding(k, db_path=str(path), mismatch_kinds=["anm_state", "state_hash"])
    diagnose(tmp_path, {"db_path": str(other), "parity_summary": {"semantic_divergences": [entry]}})
    out = capsys.readouterr().out
    expected = states[k]
    assert f"Board type: {expected.board.type}" in out
    assert f"Phase: {expected.current_phase}" in out
    assert f"Player: {expected.current_player}" in out
    assert "ANM failures: 1" in out


def test_shards_keep_separate_games_and_counts(tmp_path, capsys):
    first, opening = archive(tmp_path, BoardType.SQUARE8)
    second, post = archive(tmp_path, BoardType.HEX8)
    shards = [
        {"db": str(first), "summary": {"semantic_divergences": [finding(0), finding(0, mismatch_kinds=["winner"])]}},
        {"db": str(second), "summary": {"semantic_divergences": [], "anm_warning_only_divergences": [finding(1)]}},
    ]
    diagnose(tmp_path, {"parity_summary": {"per_db": shards}})
    out = capsys.readouterr().out
    assert "Total failures: 2" in out
    assert "ANM failures: 1" in out and "ANM warnings: 1" in out
    assert f"Board type: {opening[0].board.type}" in out and f"Board type: {post[1].board.type}" in out


def test_missing_archive_is_not_replaced_by_another_game(tmp_path, capsys):
    path, states = archive(tmp_path, BoardType.SQUARE8)
    missing = tmp_path / "absent.db"
    entries = [finding(0, db_path=str(missing)), finding(1)]
    diagnose(tmp_path, {"db_path": str(path), "parity_summary": {"semantic_divergences": entries}})
    out = capsys.readouterr().out
    assert "ERROR" in out and not missing.exists()
    assert out.count("Python Analysis:") == 1 and f"Phase: {states[1].current_phase}" in out


@pytest.mark.parametrize("k", [None, -1, True, 6])
def test_unavailable_steps_never_fall_back_to_another_position(tmp_path, capsys, k):
    path, _ = archive(tmp_path, BoardType.SQUARE8)
    diagnose(tmp_path, {"db_path": str(path), "parity_summary": {"semantic_divergences": [finding(k)]}})
    out = capsys.readouterr().out
    assert "ERROR" in out and "Python Analysis:" not in out


def test_direct_move_index_is_still_zero_based(tmp_path, monkeypatch, capsys):
    path, states = archive(tmp_path, BoardType.HEX8)

    def readonly(db_path, **kwargs):
        assert kwargs.get("read_only") is True
        return GameReplayDB(db_path, **kwargs)

    monkeypatch.setattr(diagnosis, "GameReplayDB", readonly)
    diagnosis.analyze_single_game(str(path), "game", 0)
    assert f'"current_phase": "{states[1].current_phase}"' in capsys.readouterr().out


@pytest.mark.parametrize("report", [{"error": "no_db_produced"}, {"per_db": []}, None])
def test_an_incomplete_report_is_not_a_clean_diagnosis(tmp_path, capsys, report):
    diagnose(tmp_path, {"parity_summary": report})
    out = capsys.readouterr().out
    assert "ERROR" in out and "No ANM" not in out


def test_empty_report_never_opens_an_archive(tmp_path, capsys):
    diagnose(tmp_path, {"semantic_divergences": [finding(0, mismatch_kinds=["state_hash"])]})
    out = capsys.readouterr().out
    assert "Total failures: 1" in out and "No ANM" in out and "ERROR" not in out


def test_cli_does_not_create_a_missing_database(tmp_path, monkeypatch):
    path = tmp_path / "missing.db"
    monkeypatch.setattr(sys, "argv", ["diagnose", "--db", str(path), "--game-id", "game", "--move-index", "0"])
    with pytest.raises(SystemExit) as exit_info:
        diagnosis.main()
    assert exit_info.value.code != 0
    assert not path.exists()


def test_changed_archive_is_not_presented_as_the_recorded_position(tmp_path, capsys):
    path, _ = archive(tmp_path, BoardType.HEX8)
    row = finding(2, db_path=str(path), python_summary={"state_hash": "different"})
    diagnose(tmp_path, {"semantic_divergences": [row]})
    out = capsys.readouterr().out
    assert "ERROR" in out and "Python Analysis:" not in out


def test_cap_prioritizes_failures_and_counts_unshown_warnings(tmp_path, capsys):
    path, _ = archive(tmp_path, BoardType.HEX8)
    diagnose(
        tmp_path,
        {
            "db_path": str(path),
            "semantic_divergences": [finding(2)],
            "anm_warning_only_divergences": [finding(i) for i in (0, 1, 5)],
        },
    )
    out = capsys.readouterr().out
    assert "ANM warnings: 3" in out and "Failure 1: game @ k=2" in out
    assert out.count("Python Analysis:") == 3 and "k=5" not in out
