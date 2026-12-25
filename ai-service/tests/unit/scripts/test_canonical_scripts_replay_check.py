"""The scripts started by hand only let games into a canonical database that pass the replay check, or refuse."""

from __future__ import annotations

import sqlite3
import sys
from unittest.mock import MagicMock

import pytest

from app.coordination import canonical_replay_check, pulled_databases
from app.coordination.canonical_schema import is_canonical
from app.training.replay_filter import REPLAY_FILTER_VERSION
from scripts import (
    consolidate_hexagonal,
    consolidate_jsonl_databases,
    generate_canonical_selfplay,
    merge_game_dbs,
    scan_canonical_games,
)
from scripts.scan_canonical_games import ScanConfig, ValidationResult
from tests.unit.coordination.test_canonical_replay_check import (  # game and _nothing_seen_yet are fixtures
    CANONICAL,
    DAMAGE,
    _failures,
    _make,
    _marks,
    _merge,
    _nothing_seen_yet,
    _sql,
    game,
)


@pytest.fixture
def canonical(tmp_path):
    (tmp_path / "canonical").mkdir()
    return tmp_path / "canonical" / CANONICAL


@pytest.fixture
def scan(tmp_path, canonical, monkeypatch):
    """Run the scanner without its other checks, which need Node.js."""
    monkeypatch.setattr(
        scan_canonical_games, "fast_validate_game", lambda _db, game_id: ValidationResult(game_id, "candidate")
    )

    def scan(skip_ts_parity=True, **settings):
        return scan_canonical_games.run_scanner(
            ScanConfig(
                source_dirs=[tmp_path / "in"], target_dir=canonical.parent, state_file=tmp_path / "state.json",
                skip_ts_parity=skip_ts_parity, **settings,
            )
        )

    return scan


@pytest.mark.parametrize("existing", [False, True])
def test_jsonl_script_leaves_out_failing_games(tmp_path, canonical, game, existing):
    if existing:  # Made by a daemon, with the trigger that wants moves before their game
        _merge("pulled", canonical, _make(tmp_path / "other.db", game, "old"))
    _make(tmp_path / "in" / "a" / "jsonl_aggregated.db", game, "good", *DAMAGE)
    before = (tmp_path / "in" / "a" / "jsonl_aggregated.db").read_bytes()

    result = consolidate_jsonl_databases.consolidate_config("hex8", 2, tmp_path / "in", canonical.parent)

    assert result.games_added == 1
    assert result.merge_stats[0].games_left_out == {reason: reason for reason in DAMAGE}
    assert not result.merge_stats[0].errors
    assert _marks(canonical) == {"good": REPLAY_FILTER_VERSION, **({"old": REPLAY_FILTER_VERSION} if existing else {})}
    assert _failures(canonical) == {reason: reason for reason in DAMAGE}
    assert (tmp_path / "in" / "a" / "jsonl_aggregated.db").read_bytes() == before
    # The trigger is back
    with pytest.raises(sqlite3.IntegrityError, match="fewer than 5 moves"):
        _sql(
            canonical,
            "INSERT INTO games (game_id, board_type, num_players, created_at, game_status, total_moves, total_turns) "
            "VALUES ('x', 'hex8', 2, '', 'completed', 9, 9)",
        )


def test_jsonl_script_makes_nothing_in_a_dry_run(tmp_path, canonical, game):
    _make(tmp_path / "in" / "jsonl_aggregated.db", game, "good")
    consolidate_jsonl_databases.consolidate_config("hex8", 2, tmp_path / "in", canonical.parent, dry_run=True)
    assert not canonical.exists()


@pytest.mark.parametrize("batch_size", [1, 100])
def test_scanner_leaves_out_failing_games(tmp_path, canonical, game, scan, batch_size):
    _make(tmp_path / "in" / "a.db", game, "good", *DAMAGE)
    # A better record of the same game, in a file that is looked at later
    better = _make(tmp_path / "in" / "b.db", game, "other_winner")
    _sql(better, "UPDATE games SET winner = 3 - winner")

    summary = scan(batch_size=batch_size)

    assert (summary.games_migrated, summary.games_failed_replay, summary.errors) == (2, len(DAMAGE), 0)
    assert summary.configs_updated == {"hex8_2p": 2}
    assert _marks(canonical) == dict.fromkeys(("good", "other_winner"), REPLAY_FILTER_VERSION)
    assert _sql(canonical, "SELECT DISTINCT parity_status FROM games") == [("passed",)]


def test_scanner_adds_to_a_database_made_by_a_daemon(tmp_path, canonical, game, scan):
    _merge("data", canonical, _make(tmp_path / "other.db", game, "old"))
    _make(tmp_path / "in" / "a.db", game, "good", "incomplete")
    assert scan().games_migrated == 1
    assert _marks(canonical) == dict.fromkeys(("old", "good"), REPLAY_FILTER_VERSION)
    assert _sql(canonical, "SELECT parity_status FROM games WHERE game_id = 'good'") == [("passed",)]


def test_scanner_looks_again_at_a_database_it_could_not_migrate(tmp_path, canonical, game, scan):
    _make(tmp_path / "in" / "a.db", game, "good")
    canonical.write_bytes(b"This is no database. " * 100)
    assert scan().errors == 1
    canonical.unlink()
    assert scan().games_migrated == 1
    assert scan().games_migrated == 0


def test_scanner_makes_nothing_in_a_dry_run(tmp_path, canonical, game, scan):
    _make(tmp_path / "in" / "a.db", game, "good")
    assert scan(dry_run=True, checkpoint_interval=1).games_migrated == 1
    assert not canonical.exists()
    assert not (tmp_path / "state.json").exists()
    assert scan().games_migrated == 1  # It is only a preview


@pytest.mark.parametrize("step", ["check", "copy"])
def test_scanner_looks_again_at_a_game_that_an_error_kept_out(tmp_path, canonical, game, scan, monkeypatch, step):
    _make(tmp_path / "in" / "a.db", game, "good")
    with monkeypatch.context() as patched:
        if step == "check":  # The check breaks off
            patched.setattr(canonical_replay_check, "find_problem", MagicMock(side_effect=MemoryError))
        else:  # The game passes, but can't be copied
            patched.setattr(pulled_databases, "copy_game_data", MagicMock(side_effect=OSError))
        summary = scan()
    assert (summary.games_migrated, summary.games_failed_replay + summary.errors) == (0, 1)
    assert scan().games_migrated == 1


@pytest.mark.parametrize("step", ["inventory", "fast_validate_game", "full_validate_game"])
def test_scanner_looks_again_after_an_error_before_the_check(tmp_path, canonical, game, scan, monkeypatch, step):
    source = _make(tmp_path / "in" / "a.db", game, "good")
    monkeypatch.setattr(
        scan_canonical_games, "full_validate_game", lambda _db, game_id: ValidationResult(game_id, "canonical")
    )
    with monkeypatch.context() as patched:
        if step == "inventory":  # Another program holds the file after it was found
            found = scan_canonical_games.discover_source_databases([source.parent])
            patched.setattr(scan_canonical_games, "discover_source_databases", lambda _dirs: found)
            patched.setattr(scan_canonical_games.sqlite3, "connect", MagicMock(side_effect=sqlite3.OperationalError))
        else:
            patched.setattr(scan_canonical_games, step, lambda _db, game_id: ValidationResult(game_id, "error", "x"))
        summary = scan(skip_ts_parity=False)
    assert (summary.games_migrated, summary.errors + summary.candidates_ts_error) == (0, 1)
    assert scan(skip_ts_parity=False).games_migrated == 1


def test_scanner_finds_every_game_of_a_database_without_total_moves(tmp_path, game):
    source = _make(tmp_path / "in" / "a.db", game, "a", "b", "c")
    _sql(source, "CREATE TABLE plain AS SELECT game_id, board_type, num_players FROM games",
         "DROP TABLE games", "ALTER TABLE plain RENAME TO games")
    found = list(scan_canonical_games.inventory_games(source, scan_canonical_games.ScanState()))
    assert {info.game_id for info in found} == {"a", "b", "c"}
    assert all(info.total_moves > 5 for info in found)


def test_games_of_other_hosts_are_checked(tmp_path, canonical, game):
    sources = [_make(tmp_path / "a.db", game, "good"), _make(tmp_path / "b.db", game, "other_winner")]
    result = generate_canonical_selfplay.merge_distributed_dbs(sources, canonical, reset_db=False)
    assert result["returncode"] == 1
    assert list(result["problems"]) == [str(sources[1])]
    assert _marks(canonical) == {"good": REPLAY_FILTER_VERSION}


@pytest.mark.parametrize("by_link", [False, True])
def test_merge_game_dbs_refuses_a_canonical_database(tmp_path, canonical, game, monkeypatch, capsys, by_link):
    source = _make(tmp_path / "a.db", game, "good")
    output = canonical
    if by_link:
        _make(canonical, game, "old")
        output = tmp_path / "all.db"
        output.symlink_to(canonical)
    before = canonical.read_bytes() if by_link else None

    monkeypatch.setattr(sys, "argv", ["merge_game_dbs.py", "--db", str(source), "--output", str(output)])
    with pytest.raises(SystemExit) as stopped:
        merge_game_dbs.main()

    assert stopped.value.code == 2
    assert "replay check" in capsys.readouterr().err
    assert (canonical.read_bytes() if by_link else None) == before
    assert canonical.exists() == by_link


def test_consolidate_hexagonal_refuses(tmp_path, game, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _make(tmp_path / "data" / "games" / "hex8_3p.db", game, "good")
    target = _make(tmp_path / "data" / "games" / "canonical_hexagonal_2p.db", game, "old")
    before = target.read_bytes()
    with pytest.raises(SystemExit, match="replay check"):
        consolidate_hexagonal.main()
    with pytest.raises(SystemExit, match="replay check"):
        consolidate_hexagonal.ensure_canonical_exists("data/games/canonical_square8_2p.db", str(target))
    assert target.read_bytes() == before
    assert sorted(target.parent.glob("*.db")) == sorted([source, target])


@pytest.mark.parametrize(
    ("name", "expected"),
    [("canonical_hex8_2p.db", True), ("Canonical_hex8.db", True), ("selfplay.db", False), ("my_canonical_.db", False)],
)
def test_is_canonical(tmp_path, name, expected):
    assert is_canonical(tmp_path / name) == expected
