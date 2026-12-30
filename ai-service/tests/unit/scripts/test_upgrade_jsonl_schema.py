"""File-level regressions for the legacy JSONL schema upgrade command."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from scripts import upgrade_jsonl_schema as upgrade

OLD = b'{"id":"before","board_size":8,"victory_type":"territory","num_players":2}\n'
CURRENT = b'{ "id":"kept", "board_type":"hex8", "termination_reason":"status:completed:lps" }\r\n'


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, upgrade.__file__, *args], capture_output=True, text=True, timeout=10)


def test_in_place_preserves_every_record_and_keeps_an_exact_backup(tmp_path):
    path = tmp_path / "games.jsonl"
    original = OLD + CURRENT + OLD
    path.write_bytes(original)
    path.chmod(0o640)
    result = run_cli("--input", path, "--in-place")
    assert result.returncode == 0, result.stderr
    rows = path.read_bytes().splitlines(keepends=True)
    assert len(rows) == 3
    assert rows[1] == CURRENT
    for raw in (rows[0], rows[2]):
        game = json.loads(raw)
        assert game["id"] == "before"
        assert game["board_type"] == "square8"
        assert game["termination_reason"] == "status:completed:territory"
    assert path.stat().st_mode & 0o777 == 0o640
    assert (tmp_path / "games.jsonl.bak").read_bytes() == original
    assert "Games upgraded: 2" in result.stdout
    assert run_cli("--input", path, "--in-place").returncode == 0
    assert path.read_bytes() == b"".join(rows)
    assert len(list(tmp_path.iterdir())) == 2


def test_directory_upgrade_does_not_reuse_an_older_backup(tmp_path):
    path = tmp_path / "nested" / "games.jsonl"
    path.parent.mkdir()
    path.write_bytes(OLD)
    backup = path.with_suffix(".jsonl.bak")
    backup.write_bytes(CURRENT)
    result = run_cli("--input-dir", tmp_path, "--in-place")
    assert result.returncode == 0, result.stderr
    assert backup.read_bytes() == CURRENT
    assert (path.parent / "games.jsonl.bak.1").read_bytes() == OLD
    assert json.loads(path.read_bytes())["_schema_version"] == "v2"


@pytest.mark.parametrize(
    "bad",
    [
        b"not json",
        b"null",
        b"[]",
        b"\xff",
        b'{"id":1,"id":2}',
        b'{"board_type":"hex8","termination_reason":"status:completed:lps","x":NaN}',
    ],
)
@pytest.mark.parametrize("in_place", [True, False])
def test_late_damage_never_publishes_a_partial_file(tmp_path, bad, in_place):
    path = tmp_path / "games.jsonl"
    dest = tmp_path / "copy.jsonl"
    original = OLD + bad + b"\n" + CURRENT
    path.write_bytes(original)
    args = ("--in-place",) if in_place else ("--output", dest)
    result = run_cli("--input", path, *args)
    assert result.returncode != 0
    assert "games.jsonl:2" in result.stderr
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_null_optional_fields_do_not_drop_an_old_game(tmp_path):
    path = tmp_path / "input.jsonl"
    dest = tmp_path / "sub" / "output.jsonl"
    path.write_text(
        json.dumps(
            {
                "board_size": 25,
                "board_type": None,
                "termination_reason": None,
                "config": None,
                "victory_type": "lps",
                "moves": [{"player": 2}],
            }
        )
    )
    result = run_cli("--input", path, "--output", dest)
    assert result.returncode == 0, result.stderr
    row = json.loads(dest.read_bytes())
    assert row["board_type"] == "hexagonal"
    assert row["termination_reason"] == "status:completed:lps"
    assert row["num_players"] == 2


def test_dry_run_and_colliding_outputs_never_modify_data(tmp_path):
    path = tmp_path / "source.jsonl"
    path.write_bytes(OLD)
    dest = tmp_path / "existing.jsonl"
    dest.write_bytes(CURRENT)
    alias = tmp_path / "alias.jsonl"
    os.link(path, alias)
    assert run_cli("--input", path, "--in-place", "--dry-run").returncode == 0
    assert not (tmp_path / "source.jsonl.bak").exists()
    for target in (path, alias, dest):
        result = run_cli("--input", path, "--output", target)
        assert result.returncode != 0
        assert path.read_bytes() == OLD
        assert dest.read_bytes() == CURRENT


def test_write_error_is_not_a_skipped_game(tmp_path, monkeypatch):
    path = tmp_path / "games.jsonl"
    path.write_bytes(OLD + OLD)
    dest = tmp_path / "output.jsonl"
    stats = Counter()

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError, match="disk full"):
        upgrade.process_file(path, dest, stats)
    assert list(tmp_path.iterdir()) == [path]
    assert not stats["upgraded"]


@pytest.mark.parametrize(
    ("metadata", "board"),
    [
        ({"board_size": 9}, "hex8"),
        ({"config": {"board_size": 19}}, "square19"),
        ({"initial_state": {"board": {"type": "hexagonal", "size": 25}}}, "hexagonal"),
        ({"initial_state": {"board": {"size": 9}}}, "hex8"),
        ({"board_size": 10}, "square10"),
        ({"initial_state": {"boardType": "square19"}}, "square19"),
        ({"config": {"board_type": "square25"}}, "hexagonal"),
    ],
)
def test_short_opening_respects_explicit_geometry(metadata, board):
    move = {"player": 1, "to": {"x": 2, "y": 2}}
    game = upgrade.upgrade_game({**metadata, "moves": [move]})
    assert game["board_type"] == board
    assert game.get("num_players") != 1
    assert game["moves"] == [move]


def test_failed_replacement_keeps_the_original_and_its_backup(tmp_path, monkeypatch):
    path = tmp_path / "games.jsonl"
    path.write_bytes(OLD)
    stats = Counter()

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        upgrade.process_file(path, path, stats, in_place=True)
    assert path.read_bytes() == OLD
    assert (tmp_path / "games.jsonl.bak").read_bytes() == OLD
    assert not stats["total"]


def test_change_while_converting_keeps_the_new_data(tmp_path, monkeypatch):
    path = tmp_path / "games.jsonl"
    path.write_bytes(OLD)
    transform = upgrade.upgrade_game

    def concurrent_append(game):
        with path.open("ab") as stream:
            stream.write(CURRENT)
        return transform(game)

    monkeypatch.setattr(upgrade, "upgrade_game", concurrent_append)
    with pytest.raises(ValueError, match="changed during upgrade"):
        upgrade.process_file(path, path, Counter(), in_place=True)
    assert path.read_bytes() == OLD + CURRENT
    assert list(tmp_path.iterdir()) == [path]


def test_missing_in_place_input_creates_nothing(tmp_path):
    result = run_cli("--input", tmp_path / "missing" / "games.jsonl", "--in-place")
    assert result.returncode != 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("old", "reason"), [("timeout", "timeout"), ("ring_elimination", "elimination")])
def test_keep_known_unprefixed_termination(old, reason):
    game = upgrade.upgrade_game({"termination_reason": old, "winner": 2})
    assert game["termination_reason"] == f"status:completed:{reason}"


def test_keep_legacy_tiebreak_precedence_with_a_string_config():
    game = upgrade.upgrade_game(
        {
            "config": "hex8_2p",
            "board_size": 9,
            "termination_reason": "stalemate",
            "victory_type": "stalemate",
            "stalemate_tiebreaker": "territory",
        }
    )
    assert game["board_type"] == "hex8"
    assert game["termination_reason"] == "status:completed:territory"
    assert game["config"] == "hex8_2p"
