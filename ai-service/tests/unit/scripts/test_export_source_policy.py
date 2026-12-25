"""Source selection with no game replay, real database, training or worker pool."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
PARALLEL = ROOT / "scripts/export_replay_dataset_parallel.py"


def functions(file, *names, **scope):
    tree = ast.parse(file.read_text())
    body = [node for node in tree.body if getattr(node, "name", "") in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(file), "exec"), scope)
    return scope


def row(name, source="selfplay", **fields):
    return dict(game_id=name, source=source, game_status="completed", num_players=2, **fields)


@pytest.fixture
def select(tmp_path, monkeypatch):
    # The games here are plain objects, each another one
    monkeypatch.setattr("app.training.equal_games.game_key", lambda *_: object())
    monkeypatch.setattr("app.training.replay_filter.with_right_board_size", lambda state: state)

    class Reader:
        unreadable_games = {}

        def __init__(self, path):
            self.rows = inputs[path]

        def close(self):
            pass

        def query_games(self, *, limit, offset=0, **kwargs):
            return self.rows[offset : offset + limit]

        def iterate_games(self, **kwargs):
            for meta in self.query_games(**kwargs):
                if not meta.get("missing"):
                    yield meta, object(), [object()]

    inputs = {}
    scope = functions(PARALLEL, "load_games_from_db", os=os, logger=Mock(), GameReplayDB=Reader)

    def invoke(*databases, **kwargs):
        inputs.clear()
        for index, database in enumerate(databases):
            path = tmp_path / f"experimental_{index}"
            path.touch()
            inputs[str(path)] = database
        games = scope["load_games_from_db"](list(inputs), None, 2, **kwargs)
        return [game["game_id"] for game in games]

    return invoke


@pytest.mark.parametrize("include", [None, {"all"}, {"human"}, {"selfplay"}])
def test_human_exclusion(select, include):
    records = [
        row("a", "human_vs_ai"),
        row("b", metadata_json='{"playerTypes":["human","ai"]}'),
        row("c", metadata_json={"players": [{"playerType": "Human"}]}),
        row("d", metadata_json={"players": [{"type": "human"}]}),
        row("e", metadata_json={"source": "human"}),
        row("f", excluded_from_training="yes"),
        row("g", metadata_json={"excluded_from_training": 1}),
        row("h", "quarantine"),
    ]
    assert select(records, include_sources=include) == []


def test_no_category_filter_still_rejects_humans(select):
    assert select([row("human", "human"), row("cup", "tournament")]) == ["cup"]


def test_sandbox_requires_trusted_parity_and_all_ai(select):
    ai = {"playerTypes": ["ai", "ai"], "parity_status": "passed"}
    records = [
        row("client", "sandbox", metadata_json=ai),
        row("short", "sandbox", metadata_json={"playerTypes": ["ai"]}, parity_status="passed"),
        row("mixed", "sandbox", metadata_json={"playerTypes": ["ai", "other"]}, parity_status="passed"),
        row("verified", "sandbox", metadata_json=json.dumps(ai), parity_status="passed"),
    ]
    assert select(records) == ["verified"]
    assert select(records, include_sources={"selfplay"}) == []


@pytest.mark.parametrize(
    "include,exclude,expected",
    [
        ({"selfplay"}, None, ["clean", "empty", "unknown"]),
        ({"all"}, {"tournament"}, ["clean", "empty", "unknown", "trial"]),
        ({"selfplay", "tournament"}, {"selfplay"}, ["cup"]),
        (set(), None, []),
        (None, {"gauntlet"}, ["clean", "empty", "unknown", "cup"]),
    ],
)
def test_categories(select, include, exclude, expected):
    records = [
        row("clean"),
        row("empty", ""),
        row("unknown", "other", metadata_json="{"),
        row("cup", "", metadata_json={"source": "TOURNAMENT"}),
        row("trial", "gauntlet"),
        row("person", "human"),
    ]
    assert select(records, include_sources=include, exclude_sources=exclude) == expected


def test_cap_counts_accepted_across_databases(select):
    first = [dict(row("incomplete"), game_status="active"), row("bad", "human"), row("ok")]
    assert select(first, [row("two"), row("extra")], max_games=2, require_completed=True) == ["ok", "two"]


def test_rejected_duplicate_stays_seen(select):
    assert select([row("x", "human")], [row("x"), row("y")]) == ["y"]
    assert select([row("x"), row("y")], [row("x", "human")]) == ["y"]


def test_cap_after_multiple_pages(select):
    skipped = [row(str(i), "human", missing=(i == 0)) for i in range(1050)]
    assert select([*skipped, row("last")], max_games=1) == ["last"]


@pytest.mark.parametrize("experimental", [False, True])
def test_direct_cli(monkeypatch, experimental):
    export = Mock()
    scope = functions(
        PARALLEL,
        "main",
        argparse=argparse,
        Path=Path,
        BOARD_TYPE_MAP={"square8": None},
        enforce_canonical_sources=Mock(),
        export_parallel=export,
    )
    args = [
        "export",
        "--db",
        "experimental_a",
        "--board-type",
        "square8",
        "--num-players",
        "2",
        "--output",
        "experimental_a.npz",
    ]
    monkeypatch.setattr(sys, "argv", args + (["--allow-noncanonical"] if experimental else []))
    scope["main"]()
    assert export.call_args.kwargs["include_sources"] == (None if experimental else {"selfplay"})
