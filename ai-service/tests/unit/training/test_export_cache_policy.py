"""Exercise real cache records without touching configured game or cache paths."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setitem(sys.modules, "app.utils.paths", SimpleNamespace(DATA_DIR=tmp_path, ensure_dir=lambda p: p))
    spec = importlib.util.spec_from_file_location("private_cache", root / "app/training/export_cache.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    obj = module.ExportCache(tmp_path / "cache")
    monkeypatch.setattr(module, "get_export_cache", lambda: obj)
    dbs = []
    for name in ["one", "two"]:
        db = tmp_path / f"experimental_{name}.db"
        conn = sqlite3.connect(db)
        conn.execute("create table games(game_id,board_type,num_players)")
        conn.execute("insert into games values (?, 'square8', 2)", (name,))
        conn.commit()
        conn.close()
        dbs.append(str(db))
    output = tmp_path / "experimental_markers.npz"
    output.write_bytes(b"marker-a")
    args = {"db_paths": dbs, "output_path": str(output), "board_type": "square8", "num_players": 2}
    return module, obj, args, output


def test_replaced_output_same_mtime(cache):
    module, obj, args, output = cache
    # Probe the legacy behavior on old code as well.
    if hasattr(module, "EXPORT_CONTEXT_VERSION"):
        args["export_context"] = {"exporter": "parallel"}
    obj.record_export(**args)
    assert not obj.needs_export(**args)
    stamp = output.stat().st_mtime_ns
    replacement = output.with_suffix(".tmp")
    replacement.write_bytes(b"marker-b")
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(output)
    obj.record_export(**args, history_length=8)
    assert obj.needs_export(**args)


def test_legacy_and_unguarded(cache):
    module, obj, args, _ = cache
    module.record_export(**args)
    assert not module.needs_export(**args)
    guarded = dict(args, export_context={"exporter": "serial"})
    assert module.needs_export(**guarded)
    module.record_export(**guarded)
    assert not module.needs_export(**guarded)
    assert not obj.get_delta_info(**args)["needs_full_export"]
    module.record_export(**args)
    assert module.needs_export(**guarded)


@pytest.mark.parametrize("case", ["same", "reverse", "remove", "add", "force", "delta"])
def test_inputs(cache, case):
    _, obj, args, _ = cache
    args["export_context"] = {"exporter": "parallel", "include": ["selfplay"]}
    original = args["db_paths"]
    if case == "add":
        args["db_paths"] = original[:1]
    obj.record_export(**args)
    assert not obj.needs_export(**args)
    if case == "delta":
        obj.record_exported_games(original[0], ["marker"], args["output_path"], "square8", 2, 1)
    args["db_paths"] = {"reverse": original[::-1], "remove": original[:1]}.get(case, original)
    assert obj.needs_export(**args, force=case == "force") == (case != "same")


@pytest.mark.parametrize(
    "context",
    [
        {"include": ["selfplay"]},
        {"include": []},
        {"include": None},
        {"completed": True},
        {"quality": 0.1011},
        {"exporter": "parallel"},
    ],
)
def test_policy_change(cache, context):
    _, obj, args, _ = cache
    prior = {"exporter": "serial", "include": ["selfplay", "tournament"], "completed": False, "quality": 0.101}
    obj.record_export(**args, export_context=prior)
    assert not obj.needs_export(**args, export_context=prior)
    assert obj.needs_export(**args, export_context={**prior, **context})


@pytest.mark.parametrize("field", ["export_context", "ordered_db_paths", "output_identity", "source_identity"])
def test_incomplete_guard(cache, field):
    _, obj, args, _ = cache
    args["export_context"] = {"exporter": "serial"}
    obj.record_export(**args)
    (record,) = obj.cache_dir.glob("export_*.json")
    data = json.loads(record.read_text())
    assert field in data
    data[field] = False
    record.write_text(json.dumps(data))
    assert obj.needs_export(**args)
    del data[field]
    record.write_text(json.dumps(data))
    assert obj.needs_export(**args)


def test_no_serial_samples_do_not_certify_previous_output():
    """Run the empty-return branch and the CLI's publication check in isolation."""
    import ast
    from unittest.mock import Mock

    path = Path(__file__).resolve().parents[3] / "scripts/export_replay_dataset.py"
    functions = {fn.name: fn for fn in ast.parse(path.read_text()).body if isinstance(fn, ast.FunctionDef)}
    library = path.parents[1] / "app/training/replay_export.py"
    library_body = ast.parse(library.read_text()).body
    wrapper = next(node for node in library_body
                   if isinstance(node, ast.FunctionDef) and node.name == "export_replay_dataset_multi")
    assert any(
        isinstance(n, ast.Return)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "_export_replay_dataset_multi"
        for n in ast.walk(wrapper)
    )
    multi = next(node for node in library_body
                 if isinstance(node, ast.FunctionDef) and node.name == "_export_replay_dataset_multi")
    (empty,) = [n for n in multi.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not features_list"]
    main = functions["main"]
    start = next(
        i
        for i, n in enumerate(main.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "export_replay_dataset_multi"
    )
    module = ast.parse("def invoke(): pass")
    module.body[0].body = main.body[start : start + 2] + ast.parse("cache.record_export()").body
    (result,) = [n for n in empty.body if isinstance(n, ast.Return)]
    assert ast.literal_eval(result.value) is False
    marker = Mock()
    scope = {
        "export_replay_dataset_multi": Mock(return_value=False),
        "result_counts": SimpleNamespace(total_games=0, total_samples=0),
        "db_paths": [],
        "board_type": None,
        "args": SimpleNamespace(num_players=2, output="experimental_previous.npz"),
        "options": {},
        "cache": marker,
    }
    exec(compile(module, "publication_gate", "exec"), scope)
    assert scope["invoke"]() == 1
    marker.record_export.assert_not_called()


@pytest.mark.parametrize("case", ["missing", "older", "wal", "during"])
def test_changed_source(cache, case):
    _, obj, args, _ = cache
    args["export_context"] = {"exporter": "serial"}
    source = Path(args["db_paths"][0])
    writer = sqlite3.connect(source)
    try:
        if case == "wal":
            assert writer.execute("pragma journal_mode=wal").fetchone()[0] == "wal"
            writer.execute("pragma wal_autocheckpoint=0")
        stamp = source.stat().st_mtime_ns
        obj.record_export(**args)
        assert not obj.needs_export(**args)
        assert not obj.needs_export(**args)
        snapshot = obj.capture_sources(args["db_paths"])
        if case == "missing":
            source.unlink()
        elif case == "older":
            replacement = source.with_suffix(".new")
            replacement.write_bytes(Path(args["db_paths"][1]).read_bytes())
            os.utime(replacement, ns=(stamp, stamp - 2_000_000_000))
            replacement.replace(source)
        else:
            writer.execute("update games set game_id='changed'")
            writer.commit()
            if case == "wal":
                assert source.stat().st_mtime_ns == stamp
                assert Path(str(source) + "-wal").stat().st_size > 0
            else:
                obj.record_export(**args, source_snapshot=snapshot)
        assert obj.needs_export(**args)
    finally:
        writer.close()


def test_source_guard_mismatch_precedes_sql(cache, monkeypatch):
    module, obj, args, _ = cache
    args["export_context"] = {"exporter": "parallel"}
    module.record_export(**args)
    snapshot = obj.capture_sources(args["db_paths"])
    Path(args["db_paths"][0]).unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("a stale or missing source must be rejected before opening SQLite")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    assert module.needs_export(**args)
    module.record_export(**args, source_snapshot=snapshot)
    assert module.needs_export(**args)


@pytest.mark.parametrize("change", ["removed", "replaced"])
def test_late_recorder_preserves_competing_cache_entry(cache, change, caplog):
    module, obj, args, output = cache
    a = dict(args, export_context={"exporter": "parallel", "filter": "A"})
    b = dict(args, export_context={"exporter": "parallel", "filter": "B"})
    original = module._file_identity(output)
    replacement = output.with_suffix(".new")
    replacement.write_bytes(b"marker-b")
    replacement.replace(output)
    module.record_export(**b, output_identity=module._file_identity(output))
    (path,) = obj.cache_dir.glob("export_*.json")
    prior = path.read_bytes()
    if change == "removed":
        output.unlink()
    module.record_export(**a, output_identity=original)
    assert "published output changed or missing" in caplog.text
    assert path.read_bytes() == prior
    assert obj.needs_export(**a)
    if change == "replaced":
        assert not obj.needs_export(**b)
