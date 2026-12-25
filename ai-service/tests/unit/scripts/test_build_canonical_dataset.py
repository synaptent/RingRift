"""Canonical rebuilds must preserve the live file up to successful publication."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from app.models import BoardType

from .test_export_replay_dataset_publication import (
    ROOT,
    STAMP,
    parallel as parallel,
    publication as publication,
)


@pytest.fixture
def rebuild(parallel, tmp_path, monkeypatch):
    def stub(name, **members):
        monkeypatch.setitem(sys.modules, name, NS(**members))

    board = NS(value="square8")
    gate = Mock()
    stub("app.training.data_quality", validate_database_for_export=lambda *a, **kw: (True, "fixture"))
    info = NS(has_any_move_data=True, has_inline_moves=False, invalid_count=0, total_games=1)
    stub("app.db.move_data_validator", MIN_MOVES_REQUIRED=1, MoveDataValidator=NS(validate_database=lambda p: info))
    stub("scripts.export_replay_dataset_parallel", export_parallel=parallel.call)
    source = ast.parse((ROOT / "scripts/export_replay_dataset.py").read_text())
    names = {"_parse_args", "_build_source_filters_from_args", "main"}
    functions = [node for node in source.body if getattr(node, "name", "") in names]
    scope = {
        "argparse": argparse,
        "os": os,
        "sys": sys,
        "Path": Path,
        "BOARD_TYPE_MAP": {"square8": board},
        "BoardType": BoardType,
        "_enforce_canonical_db_policy": Mock(),
        "enforce_canonical_sources": gate,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "replay_child", "exec"), scope)
    stub("export_replay_dataset", main=scope["main"])
    validate = Mock(return_value={"ok": True})
    stub("app.training.canonical_sources", validate_canonical_sources=validate)
    spec = importlib.util.spec_from_file_location("wrapper", ROOT / "scripts/build_canonical_dataset.py")
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    monkeypatch.setattr(wrapper, "time", NS(strftime=lambda _: STAMP), raising=False)
    live = tmp_path / "experimental_output.npz"
    source_path = tmp_path / "canonical_marker.db"

    def run(append=False, pending=False):
        return wrapper.run_export(
            "square8",
            2,
            source_path,
            live,
            registry_path=tmp_path / "registry",
            allow_pending_gate=pending,
            legacy_maxn_encoding=False,
            append=append,
        )

    def archives():
        return sorted(tmp_path.glob("*.archived_*"))

    return NS(run=run, live=live, archives=archives, wrapper=wrapper, gate=gate, validate=validate, source=source_path)


@pytest.mark.parametrize("case", ["fresh", "prior", "collision"])
def test_rebuild(rebuild, parallel, case):
    live = rebuild.live
    if case != "fresh":
        live.write_bytes(b"old")
    previous = Path(f"{live}.archived_{STAMP}")
    if case == "collision":
        previous.write_bytes(b"previous")
    assert rebuild.run() == 0
    with parallel.np.load(live, allow_pickle=False) as result:
        parallel.np.testing.assert_array_equal(result["values"], parallel.arrays["values"])
    expected = {"fresh": [], "prior": [b"old"], "collision": [b"previous", b"old"]}
    assert [p.read_bytes() for p in rebuild.archives()] == expected[case]


@pytest.mark.parametrize(
    "case",
    ["status", "exception", "exit", "pending", "write", "validate", "replace", "games", "samples", "append", "link"],
)
def test_failed_rebuild(rebuild, parallel, monkeypatch, case):
    live = rebuild.live
    live.write_bytes(b"old")
    fail = Mock(side_effect=OSError("fixture"))
    if case == "status":
        rebuild.wrapper.export_main = Mock(return_value=1)
    elif case == "exception":
        rebuild.wrapper.export_main = fail
    elif case == "exit":
        rebuild.wrapper.export_main = Mock(side_effect=SystemExit(17))
    elif case == "pending":
        rebuild.gate.side_effect = SystemExit(17)
    elif case == "write":
        monkeypatch.setattr(parallel.np, "savez_compressed", fail)
    elif case == "validate":
        save = parallel.np.savez_compressed
        monkeypatch.setattr(parallel.np, "savez_compressed", lambda f, **kw: save(f, incomplete=[1]))
    elif case == "replace":
        monkeypatch.setattr(os, "replace", fail)
    elif case == "link":
        monkeypatch.setattr(os, "link", fail)
    elif case == "games":
        parallel.load.return_value = []
    elif case == "samples":
        parallel.encode.return_value = ([], [])
    if case in ("status", "games", "samples"):
        assert rebuild.run() == 1
    elif case in ("pending", "exit", "append"):
        with pytest.raises(SystemExit) as exc:
            rebuild.run(append=case == "append", pending=case == "pending")
        if case != "append":
            assert exc.value.code == 17
        if case == "pending":
            assert "pending_gate" in rebuild.validate.call_args.kwargs["allowed_statuses"]
            assert rebuild.gate.call_args.kwargs["allowed_statuses"] == ["canonical"]
    else:
        with pytest.raises(ValueError if case == "validate" else OSError):
            rebuild.run()
    assert live.read_bytes() == b"old"
    assert not rebuild.archives()
    assert list(live.parent.iterdir()) == [live]


def test_direct_export_keeps_nonarchiving_default(rebuild, parallel):
    rebuild.live.write_bytes(b"old")
    assert (
        rebuild.wrapper.export_main(
            [
                "--db",
                str(rebuild.source),
                "--output",
                str(rebuild.live),
                "--board-type",
                "square8",
                "--num-players",
                "2",
            ]
        )
        == 0
    )
    assert parallel.run(rebuild.live) == 2
    assert not rebuild.archives()
