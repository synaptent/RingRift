"""Exercise NPZ publication using only small byte markers and local files."""

import ast
import errno
import importlib.util
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
STAMP = "20000101_000000"


@pytest.fixture
def publication():
    spec = importlib.util.spec_from_file_location("publication", ROOT / "app/utils/npz_publication.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = SimpleNamespace(strftime=lambda _: STAMP)
    return module


def write(temp):
    temp.write_bytes(b"new")


def validate(temp):
    assert temp.read_bytes() == b"new"


def test_first_publication(publication, tmp_path):
    live = tmp_path / "test.npz"
    assert publication.publish_npz(live, write, validate, archive_existing=True) is None
    assert live.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [live]


@pytest.mark.parametrize("archive", [True, False])
def test_live_during_preparation(publication, tmp_path, archive):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")
    events = []

    def save(temp):
        assert temp.parent.samefile(tmp_path) and temp.suffix == ".partial"
        assert live.read_bytes() == b"old"
        events.append("write")
        write(temp)

    def check(temp):
        assert live.read_bytes() == b"old"
        assert not list(tmp_path.glob("*.archived_*"))
        events.append("validate")
        validate(temp)

    previous = publication.publish_npz(live, save, check, archive_existing=archive)
    assert events == ["write", "validate"]
    assert live.read_bytes() == b"new"
    if archive:
        assert previous == Path(f"{live}.archived_{STAMP}")
        assert previous.read_bytes() == b"old"
    else:
        assert previous is None and list(tmp_path.iterdir()) == [live]


def test_archive_collision(publication, tmp_path):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")
    stem = f"{live}.archived_{STAMP}"
    for suffix in ("", "_1"):
        Path(stem + suffix).write_bytes(b"prior")
    previous = publication.publish_npz(live, write, validate, archive_existing=True)
    assert previous == Path(stem + "_2")
    assert previous.read_bytes() == b"old"
    assert live.read_bytes() == b"new"
    for suffix in ("", "_1"):
        assert Path(stem + suffix).read_bytes() == b"prior"


@pytest.mark.parametrize(
    ("stage", "error"), [("write", OSError), ("validate", ValueError), ("write", KeyboardInterrupt)]
)
def test_failure_before_archive(publication, tmp_path, stage, error):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")

    def fail(temp):
        temp.write_bytes(b"incomplete")
        raise error

    with pytest.raises(error):
        publication.publish_npz(
            live, fail if stage == "write" else write, fail if stage == "validate" else validate, archive_existing=True
        )
    assert live.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [live]


def test_lock_contention(publication, tmp_path):
    fcntl = pytest.importorskip("fcntl")
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")
    lock = tmp_path / "test.npz.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(publication.ExportBusyError):
            publication.publish_npz(live, lambda _: pytest.fail("wrote while busy"), validate, archive_existing=True)
        assert lock.stat().st_ino == os.fstat(handle.fileno()).st_ino
    assert live.read_bytes() == b"old"
    assert set(tmp_path.iterdir()) == {live, lock}


@pytest.mark.parametrize("code", [errno.EPERM, errno.EXDEV, errno.ENOTSUP])
def test_link_denied(publication, tmp_path, monkeypatch, code):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")

    def fail(src, dst):
        raise OSError(code, "link denied", src)

    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError, match=r"test\.npz") as error:
        publication.publish_npz(live, write, validate, archive_existing=True)
    assert error.value.errno == code
    assert live.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [live]


@pytest.mark.parametrize("link", [True, False])
def test_replace_failure(publication, tmp_path, monkeypatch, link):
    live = tmp_path / "test.npz"
    if link:
        live.symlink_to("target")
    live.write_bytes(b"old")
    prior = Path(f"{live}.archived_{STAMP}")
    prior.write_bytes(b"prior")
    before = set(tmp_path.iterdir())

    def fail(src, dst):
        assert live.read_bytes() == b"old"
        assert Path(f"{prior}_1").read_bytes() == b"old"
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        publication.publish_npz(live, write, validate, archive_existing=True)
    assert live.read_bytes() == b"old" and live.is_symlink() == link
    assert prior.read_bytes() == b"prior"
    assert set(tmp_path.iterdir()) == before


def test_relative_symlink(publication, tmp_path):
    live = tmp_path / "test.npz"
    target = tmp_path / "target"
    target.write_bytes(b"old")
    live.symlink_to(target.name)
    archive = publication.publish_npz(live, write, validate, archive_existing=True)
    assert archive.is_symlink() and os.readlink(archive) == target.name
    assert target.read_bytes() == b"old"
    assert not live.is_symlink() and live.read_bytes() == b"new"


def test_sequential_exporter_wiring():
    source = (ROOT / "app/training/replay_export.py").read_text()
    parsed = ast.parse(source).body
    (wrapper,) = [n for n in parsed if getattr(n, "name", "") == "export_replay_dataset_multi"]
    wrapper_calls = [ast.unparse(n.func) for n in ast.walk(wrapper) if isinstance(n, ast.Call)]
    assert "contextlib.closing" in wrapper_calls
    assert "_export_replay_dataset_multi" in wrapper_calls
    (function,) = [n for n in parsed if getattr(n, "name", "") == "_export_replay_dataset_multi"]
    calls = [n for n in ast.walk(function) if isinstance(n, ast.Call)]
    assert not any(ast.unparse(n.func) == "os.rename" for n in calls)
    (publish,) = [n for n in calls if ast.unparse(n.func) == "publish_npz"]
    (disk,) = [n for n in calls if ast.unparse(n.func) == "_check_disk_space_for_export"]
    assert disk.lineno < publish.lineno
    keywords = {kw.arg: ast.unparse(kw.value) for kw in publish.keywords}
    assert keywords["archive_existing"] == "not append"
    assert keywords["require_absent"] == "append and (not existing_output)"
    assert keywords["on_published"] == "on_published"
    (validate_fn,) = [n for n in function.body if getattr(n, "name", "") == "validate"]
    (check,) = [n for n in validate_fn.body if isinstance(n, ast.Try) and n.orelse]
    assert [ast.unparse(h.type) for h in check.handlers] == ["ImportError", "Exception"]
    (reject,) = [n for stmt in check.orelse for n in ast.walk(stmt) if isinstance(n, ast.Raise)]
    assert "validation rejected" in ast.unparse(reject)
    for handler in check.handlers:
        (guard,) = [n for n in handler.body if isinstance(n, ast.If)]
        assert ast.unparse(guard.test) == "append and existing_output"
        assert len(guard.body) == 1 and isinstance(guard.body[0], ast.Raise)
    assert sum(isinstance(n, ast.Raise) for n in ast.walk(validate_fn)) == 3


def test_ambiguous_replace_keeps_only_surviving_backup(publication, tmp_path, monkeypatch):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")

    def fail(src, dst):
        live.unlink()
        raise OSError("missing output")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="missing output"):
        publication.publish_npz(live, write, validate, archive_existing=True)
    assert Path(f"{live}.archived_{STAMP}").read_bytes() == b"old"


def test_exhausted_archive_names(publication, tmp_path, monkeypatch):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")
    attempts = []

    def collide(src, dst):
        attempts.append(dst)
        raise FileExistsError

    monkeypatch.setattr(os, "link", collide)
    with pytest.raises(FileExistsError):
        publication.publish_npz(live, write, validate, archive_existing=True)
    assert len(attempts) == len(set(attempts)) == 100
    assert live.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [live]


def test_preserve_mode(publication, tmp_path):
    live = tmp_path / "mode.npz"
    live.write_bytes(b"old")
    live.chmod(0o644)
    publication.publish_npz(live, write, validate, archive_existing=True)
    assert stat.S_IMODE(live.stat().st_mode) == 0o644


@pytest.mark.parametrize("action", ["create", "SIGTERM", "SIGKILL"])
def test_isolated_staging(tmp_path, action):
    # Change the umask and interrupt only the disposable child writing these markers.
    live = tmp_path / "test.npz"
    if action != "create":
        live.write_bytes(b"old")
    child = """
import os, runpy, signal, sys
os.umask(0o027)
publish = runpy.run_path(sys.argv[1])["publish_npz"]
def write(temp):
    temp.write_bytes(b"marker")
    if sys.argv[3] != "create":
        os.kill(os.getpid(), getattr(signal, sys.argv[3]))
publish(sys.argv[2], write, lambda temp: None, archive_existing=True)
"""
    result = subprocess.run(
        [sys.executable, "-IB", "-c", child, str(ROOT / "app/utils/npz_publication.py"), str(live), action],
        cwd=tmp_path,
        timeout=10,
        check=False,
    )
    if action == "create":
        assert result.returncode == 0
        assert stat.S_IMODE(live.stat().st_mode) == 0o640
    else:
        assert result.returncode == -getattr(signal, action)
        assert live.read_bytes() == b"old"
        assert list(tmp_path.glob("*.npz")) == [live]


@pytest.fixture
def parallel(publication, monkeypatch):
    """Run just the save path, with no real encoder, DB, cache or worker."""
    import __future__

    import itertools
    import json
    import time
    from unittest.mock import MagicMock, Mock

    import numpy as np

    from app.training.equal_games import Tally
    from app.training.replay_filter import REPLAY_FILTER_VERSION, filter_marks, left_out_report

    # The games here are plain objects, each another one
    monkeypatch.setattr("app.training.equal_games.game_key", lambda *_, number=itertools.count(): f"game {next(number)}")
    monkeypatch.setattr("app.training.replay_filter.with_right_board_size", lambda state: state)
    source = (ROOT / "scripts/export_replay_dataset_parallel.py").read_text()
    (function,) = [node for node in ast.parse(source).body if getattr(node, "name", "") == "export_parallel"]
    arrays = {
        "features": np.ones((2, 3, 4, 4), dtype=np.float32), "values": np.array([1, -1]),
        "game_ids": np.array(["one", "one"]),
    }
    encoder = MagicMock()
    encode = encoder.return_value.__enter__.return_value.encode_games_batch
    encode.return_value = ([object(), object()], [])
    stub = SimpleNamespace(ParallelEncoder=encoder, samples_to_arrays=lambda _: arrays.copy())
    monkeypatch.setitem(sys.modules, "app.training.parallel_encoding", stub)
    monkeypatch.setitem(sys.modules, "app.utils.npz_publication", publication)
    cache = Mock()
    cache.needs_export.return_value = True
    load = Mock(return_value=[
        {"key": "key of one", "used_id": "one"}, {"key": "cut off", "used_id": "two"}, {"key": "failed"},
    ])
    scope = {
        "json": json,
        "os": os,
        "np": np,
        "time": time,
        "Path": Path,
        "logger": Mock(),
        "load_games_from_db": load,
        "get_export_cache": lambda: cache,
        "REPLAY_FILTER_VERSION": REPLAY_FILTER_VERSION,
        "Tally": Tally,
        "filter_marks": filter_marks,
        "left_out_report": left_out_report,
    }
    code = compile(
        ast.Module(body=[function], type_ignores=[]), "parallel_save", "exec", __future__.annotations.compiler_flag
    )
    exec(code, scope)

    def run(live):
        return scope["export_parallel"]([], SimpleNamespace(value="square8"), 2, str(live), use_cache=True)

    return SimpleNamespace(
        run=run, call=scope["export_parallel"], load=load, cache=cache, encode=encode, np=np, arrays=arrays
    )


@pytest.mark.parametrize(("name", "actual"), [("x", "x.npz"), ("x.npz", "x.npz"), ("x.NPZ", "x.NPZ.npz")])
def test_parallel_published_before_cache(parallel, tmp_path, name, actual):
    result = tmp_path / actual
    result.write_bytes(b"old")

    def inspect(**kwargs):
        assert kwargs["output_path"] == str(result)
        assert kwargs["samples_exported"] == 2
        with parallel.np.load(result, allow_pickle=False) as data:
            for key, expected in parallel.arrays.items():
                parallel.np.testing.assert_array_equal(data[key], expected)
            assert data["board_type"].item() == "square8"
            assert data["in_channels"].item() == 3
            assert data["export_version"].item() == "2.1"
            assert data["game_keys"].item() == '{"key of one": "one"}'
            assert data["board_size"].item() == 4

    parallel.cache.record_export.side_effect = inspect
    assert parallel.run(tmp_path / name) == 2
    parallel.cache.record_export.assert_called_once()
    assert list(tmp_path.iterdir()) == [result]


@pytest.mark.parametrize("case", ["error", "interrupt", "missing_key", "replace"])
def test_parallel_failure_preserves_output(parallel, tmp_path, monkeypatch, case):
    result = tmp_path / "marker.npz"
    result.write_bytes(b"old")
    save = parallel.np.savez_compressed

    def faulty(output, **kwargs):
        if case == "missing_key":
            return save(output, values=kwargs["values"])
        if isinstance(output, str | Path):
            Path(output).write_bytes(b"partial")
        else:
            output.write(b"partial")
        if case == "interrupt":
            raise KeyboardInterrupt
        raise OSError("interrupted write")

    def fail_replace(*args):
        raise OSError("replace failed")

    if case == "replace":
        monkeypatch.setattr(os, "replace", fail_replace)
    else:
        monkeypatch.setattr(parallel.np, "savez_compressed", faulty)
    error = {"interrupt": KeyboardInterrupt, "missing_key": ValueError}.get(case, OSError)
    with pytest.raises(error):
        parallel.run(result)
    assert result.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [result]
    parallel.cache.record_export.assert_not_called()


def test_parallel_symlink_target_and_old_inode(parallel, tmp_path):
    live = tmp_path / "alias.npz"
    target = tmp_path / "target"
    target.write_bytes(b"old")
    live.symlink_to(target.name)
    other = tmp_path / "other"
    os.link(target, other)
    assert parallel.run(live) == 2
    assert live.is_symlink() and live.samefile(target)
    with parallel.np.load(target, allow_pickle=False) as data:
        parallel.np.testing.assert_array_equal(data["values"], parallel.arrays["values"])
    assert other.read_bytes() == b"old"


@pytest.mark.parametrize("case", ["cache", "empty", "no_samples"])
def test_parallel_early_return(parallel, tmp_path, case):
    result = tmp_path / "marker.npz"
    result.write_bytes(b"prior")
    if case == "cache":
        parallel.cache.needs_export.return_value = False
    elif case == "empty":
        parallel.load.return_value = []
    else:
        parallel.encode.return_value = ([], [])
    assert parallel.run(result) == (0 if case == "cache" else None)
    assert result.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [result]
    parallel.cache.record_export.assert_not_called()


def test_parallel_lock_on_effective_path(parallel, publication, tmp_path):
    fcntl = pytest.importorskip("fcntl")
    target = tmp_path / "target.npz"
    target.write_bytes(b"old")
    (tmp_path / "alias.npz").symlink_to(target.name)
    with (tmp_path / "target.npz.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(publication.ExportBusyError):
            parallel.run(tmp_path / "alias")
        assert target.read_bytes() == b"old"
        assert (tmp_path / "alias.npz").is_symlink()
        parallel.cache.record_export.assert_not_called()


def test_parallel_refuses_non_file(parallel, tmp_path):
    target = tmp_path / "directory.npz"
    target.mkdir()
    with pytest.raises(ValueError, match="regular NPZ"):
        parallel.run(target)
    assert target.is_dir()
    parallel.cache.record_export.assert_not_called()


@pytest.fixture
def dispatch(monkeypatch):
    """Exercise the CLI's parallel branch with an inert exporter."""
    from unittest.mock import Mock

    source = (ROOT / "scripts/export_replay_dataset.py").read_text()
    (main,) = [node for node in ast.parse(source).body if getattr(node, "name", "") == "main"]
    (branch,) = [node for node in main.body if isinstance(node, ast.If) and ast.unparse(node.test) == "use_parallel"]
    module = ast.parse("def invoke(args, use_parallel=True, db_paths=(), board_type=None): pass")
    module.body[0].body = [branch]
    scope = {"os": os, "Path": Path, "include_sources": {"selfplay"}, "exclude_sources": {"gauntlet"}}
    scope["archive_existing"] = False
    exec(compile(module, "parallel_dispatch", "exec"), scope)

    def publish(**kwargs):
        name = kwargs["output_path"]
        Path(name if name.endswith(".npz") else name + ".npz").write_bytes(b"replacement")
        return 2

    exporter = Mock(side_effect=publish)
    monkeypatch.setitem(
        sys.modules, "scripts.export_replay_dataset_parallel", SimpleNamespace(export_parallel=exporter)
    )

    def invoke(path, append=True, *, use_cache=False):
        args = SimpleNamespace(
            output=str(path),
            append=append,
            workers=2,
            num_players=2,
            encoder_version="v3",
            history_length=3,
            feature_version=2,
            sample_every=1,
            max_games=None,
            require_completed=True,
            min_moves=None,
            max_moves=None,
            board_aware_encoding=True,
            no_require_moves=False,
            use_cache=use_cache,
            force_export=False,
            include_heuristics=False,
            full_heuristics=False,
        )
        return scope["invoke"](args, board_type=SimpleNamespace(value="square8"))

    return SimpleNamespace(invoke=invoke, exporter=exporter)


@pytest.mark.parametrize("name", ["x.npz", "x", "link.npz", "x.NPZ"])
def test_refuse_parallel_append(dispatch, tmp_path, name):
    live = tmp_path / ("x.NPZ.npz" if name == "x.NPZ" else "x.npz")
    live.write_bytes(b"old")
    requested = tmp_path / name
    if name == "link.npz":
        requested.symlink_to(live.name)
    before = set(tmp_path.iterdir())
    try:
        dispatch.invoke(requested)
    except SystemExit as error:
        assert error.code and "cannot append" in str(error) and "--output" in str(error)
        assert str(requested if requested.is_symlink() else live) in str(error)
    else:
        pytest.fail(f"export calls={dispatch.exporter.call_count}, live={live.read_bytes()!r}")
    dispatch.exporter.assert_not_called()
    assert set(tmp_path.iterdir()) == before
    assert live.read_bytes() == b"old"
    if name == "link.npz":
        assert requested.is_symlink() and os.readlink(requested) == live.name


@pytest.mark.parametrize("append", [True, False])
def test_parallel_create_or_explicit_replace(dispatch, tmp_path, append):
    live = tmp_path / "x.npz"
    if not append:
        live.write_bytes(b"old")
    assert dispatch.invoke(live, append=append) == 0
    dispatch.exporter.assert_called_once()
    assert live.read_bytes() == b"replacement"


@pytest.mark.parametrize("result", [0, 1, 2, 255, 256, 257, 2**70])
def test_success_count_is_zero_exit(dispatch, tmp_path, result):
    dispatch.exporter.side_effect = None
    dispatch.exporter.return_value = result
    status = dispatch.invoke(tmp_path / "test.npz")
    assert type(status) is int and status == 0


@pytest.mark.parametrize("result", [None, -1, True, False, 2.0, "2"])
def test_non_count_is_failed_exit(dispatch, tmp_path, result):
    dispatch.exporter.side_effect = None
    dispatch.exporter.return_value = result
    status = dispatch.invoke(tmp_path / "test.npz")
    assert type(status) is int and status == 1


@pytest.mark.parametrize("error", [OSError("write error"), SystemExit(17)])
def test_parallel_error_propagates(dispatch, tmp_path, error):
    dispatch.exporter.side_effect = error
    with pytest.raises(type(error)) as caught:
        dispatch.invoke(tmp_path / "test.npz")
    assert caught.value is error


@pytest.mark.parametrize("case", ["publish", "cache", "empty", "no_samples"])
def test_parallel_exit_after_save(dispatch, parallel, tmp_path, case):
    live = tmp_path / "test.npz"
    live.write_bytes(b"old")
    dispatch.exporter.side_effect = parallel.call
    if case == "cache":
        parallel.cache.needs_export.return_value = False
    elif case == "empty":
        parallel.load.return_value = []
    elif case == "no_samples":
        parallel.encode.return_value = ([], [])

    status = dispatch.invoke(live, append=False, use_cache=True)
    if case == "publish":
        with parallel.np.load(live, allow_pickle=False) as data:
            parallel.np.testing.assert_array_equal(data["values"], parallel.arrays["values"])
        parallel.cache.record_export.assert_called_once()
        assert parallel.cache.record_export.call_args.kwargs["samples_exported"] == 2
        child = subprocess.run(
            [sys.executable, "-IB", "-c", "import sys; raise SystemExit(int(sys.argv[1]))", str(status)],
            cwd=tmp_path,
            timeout=10,
            check=False,
        )
        assert child.returncode == 0
    else:
        assert live.read_bytes() == b"old"
        parallel.cache.record_export.assert_not_called()
    assert type(status) is int and status == (0 if case in ("publish", "cache") else 1)

def test_dispatch_forwards_source_filters(dispatch, parallel, tmp_path):
    dispatch.exporter.side_effect = parallel.call
    assert dispatch.invoke(tmp_path / "test.npz", append=False) == 0
    assert parallel.load.call_args.kwargs["include_sources"] == {"selfplay"}
    assert parallel.load.call_args.kwargs["exclude_sources"] == {"gauntlet"}


@pytest.mark.parametrize(
    ("result", "expected"),
    [("2", 0), ("0", 0), ("None", 1), ("-1", 1), ("True", 1), ("False", 1), ("2.0", 1), ("'2'", 1),
     ("SystemExit(17)", 17), ("RuntimeError('probe')", 1)],
)
def test_parallel_cli_process_status(tmp_path, result, expected):
    """Exercise the actual main and process exit statement with an inert exporter."""
    module = ast.parse((ROOT / "scripts/export_replay_dataset_parallel.py").read_text())
    main, = [node for node in module.body if getattr(node, "name", "") == "main"]
    entry = module.body[-1]
    assert isinstance(entry, ast.If) and "__main__" in ast.unparse(entry.test)
    stub = """
import argparse
from pathlib import Path
BOARD_TYPE_MAP = {"square8": None}
def enforce_canonical_sources(*args, **kwargs): pass
def export_parallel(**kwargs):
    result = RESULT
    if isinstance(result, BaseException):
        raise result
    return result
"""
    command = stub.replace("RESULT", result) + ast.unparse(main) + "\n" + ast.unparse(entry)
    proc = subprocess.run(
        [sys.executable, "-IB", "-c", command, "--db", "experimental_a", "--output", "experimental_a.npz",
         "--board-type", "square8", "--num-players", "2"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=False,
    )
    assert proc.returncode == expected, proc.stderr
    if result.startswith("RuntimeError"):
        assert "RuntimeError: probe" in proc.stderr
    else:
        assert not proc.stderr


def _isolated_cache(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("isolated_cache", ROOT / "app/training/export_cache.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setitem(sys.modules, "app.utils.paths", SimpleNamespace(DATA_DIR=tmp_path, ensure_dir=lambda p: p))
    spec.loader.exec_module(module)
    return module.ExportCache(tmp_path / "cache")


@pytest.mark.parametrize(("name", "actual"), [("x", "x.npz"), ("x.NPZ", "x.NPZ.npz"), ("x.npz", "x.npz")])
@pytest.mark.parametrize("unrelated", [False, True])
def test_cache_tracks_only_published_npz(parallel, tmp_path, monkeypatch, name, actual, unrelated):
    cache = _isolated_cache(tmp_path, monkeypatch)
    monkeypatch.setitem(parallel.call.__globals__, "get_export_cache", lambda: cache)
    requested, output = tmp_path / name, tmp_path / actual
    if unrelated:
        if requested == output:
            target = tmp_path / "real"
            target.write_bytes(b"prior")
            requested.symlink_to(target)
        else:
            requested.write_bytes(b"unrelated")
    assert parallel.run(requested) == 2
    assert output.is_file()
    assert parallel.run(requested) == 0
    if unrelated and requested != output:
        output.unlink()
        assert parallel.run(requested) == 2
        assert output.is_file()
    assert parallel.run(output) == 0
    assert len(list(cache.cache_dir.glob("export_*.json"))) == 1
    if unrelated and requested != output:
        assert requested.read_bytes() == b"unrelated"
        requested.write_bytes(b"changed unrelated")
        assert parallel.run(requested) == 0
    output.write_bytes(b"changed")
    assert parallel.run(requested) == 2
    if output.is_symlink():
        assert output.resolve() == tmp_path / "real"
        output.resolve().unlink()
    else:
        output.unlink()
    assert parallel.run(requested) == 2
    assert output.is_file()
    if unrelated and requested != output:
        assert requested.read_bytes() == b"changed unrelated"


def test_release_cannot_split_lock(publication, tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    live = tmp_path / "output.npz"
    sidecar = tmp_path / "output.npz.lock"
    unlink = Path.unlink
    holders = []

    def try_lock():
        handle = sidecar.open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
        else:
            holders.append(handle)

    def release(path, *args, **kwargs):
        if path != sidecar:
            return unlink(path, *args, **kwargs)
        try_lock()
        unlink(path, *args, **kwargs)
        try_lock()

    monkeypatch.setattr(Path, "unlink", release)
    try:
        publication.publish_npz(live, write, validate, archive_existing=False)
        assert live.read_bytes() == b"new"
        assert len(holders) == 1
    finally:
        for handle in holders:
            handle.close()


def test_opened_before_unlink_cannot_publish_on_orphan(publication, tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    live = tmp_path / "output.npz"
    sidecar = tmp_path / "output.npz.lock"
    original = fcntl.flock
    retired = []
    entered = []

    def interleave(handle, mode):
        if not retired and mode & fcntl.LOCK_EX:
            # The current publisher retires the sidecar while this open descriptor waits.
            with sidecar.open("a") as owner:
                original(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                sidecar.unlink()
                retired.append(True)
        return original(handle, mode)

    def probe(temp):
        with sidecar.open("a") as contender:
            try:
                original(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                entered.append(True)
        write(temp)

    monkeypatch.setattr(fcntl, "flock", interleave)
    publication.publish_npz(live, probe, validate, archive_existing=False)
    assert retired and not entered
    assert live.read_bytes() == b"new"
    assert not sidecar.exists()


def test_busy_writer_and_stale_sidecar_recovery(publication, tmp_path):
    live = tmp_path / "output.npz"
    sidecar = tmp_path / "output.npz.lock"
    sidecar.touch()

    def probe(temp):
        before = sidecar.stat()
        with pytest.raises(publication.ExportBusyError):
            publication.publish_npz(live, write, validate, archive_existing=False)
        assert os.path.samestat(before, sidecar.stat())
        write(temp)

    publication.publish_npz(live, probe, validate, archive_existing=False)
    publication.publish_npz(live, write, validate, archive_existing=False)
    assert list(tmp_path.iterdir()) == [live]


def test_repeated_sidecar_replacement_fails_closed(publication, tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    live = tmp_path / "output.npz"
    sidecar = tmp_path / "output.npz.lock"
    original = fcntl.flock
    attempts = []

    def replace(handle, mode):
        attempts.append(handle)
        assert len(attempts) <= 3
        sidecar.unlink()
        sidecar.write_bytes(b"next owner")
        return original(handle, mode)

    monkeypatch.setattr(fcntl, "flock", replace)
    with pytest.raises(publication.ExportBusyError):
        publication.publish_npz(live, write, validate, archive_existing=False)
    assert attempts and all(handle.closed for handle in attempts)
    assert not live.exists()
    assert sidecar.read_bytes() == b"next owner"


@pytest.mark.parametrize(
    ("cache", "archive", "error"),
    [
        (True, False, "Game B: partial:1/3"),
        (False, False, "Game B: partial:1/3"),
        (False, True, "Game B: partial:1/3"),
        (True, True, "Chunk error: timeout"),
    ],
)
def test_mixed_errors_preserve_target(parallel, tmp_path, cache, archive, error):
    target = tmp_path / "result.npz"
    target.write_bytes(b"prior")
    ino = target.stat().st_ino
    parallel.encode.return_value = ([object(), object()], [error])
    result = parallel.call(
        [], SimpleNamespace(value="square8"), 2, str(target), use_cache=cache, archive_existing=archive, max_samples=1
    )
    assert result is None
    assert target.stat().st_ino == ino and target.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [target]
    parallel.cache.record_export.assert_not_called()


def test_mixed_errors_cold_target_and_bounded_log(parallel, tmp_path):
    target = tmp_path / "missing" / "result.npz"
    errors = ["Game B: partial:1/3", "Chunk error: " + "x" * 1000, "other", "fourth"]
    parallel.encode.return_value = ([object()], errors)
    assert parallel.run(target) is None
    assert not target.parent.exists()
    parallel.cache.record_export.assert_not_called()
    log = parallel.call.__globals__["logger"].error
    log.assert_called_once()
    fmt, *args = log.call_args.args
    text = fmt % tuple(args)
    assert "4" in text and "partial:1/3" in text and "no output" in text.lower()
    assert "fourth" not in text and len(text) < 640


def test_mixed_errors_fail_dispatch(dispatch, parallel, tmp_path):
    target = tmp_path / "result.npz"
    dispatch.exporter.side_effect = parallel.call
    parallel.encode.return_value = ([object()], ["Game B: partial:1/3"])
    assert dispatch.invoke(target, append=False, use_cache=True) == 1
    assert not target.exists()
    parallel.cache.record_export.assert_not_called()


@pytest.mark.parametrize("warm", [True, False])
def test_mixed_errors_cache_recovery(parallel, tmp_path, monkeypatch, warm):
    import sqlite3

    cache = _isolated_cache(tmp_path, monkeypatch)
    monkeypatch.setitem(parallel.call.__globals__, "get_export_cache", lambda: cache)
    source = tmp_path / "synthetic.sqlite"
    conn = sqlite3.connect(source)
    try:
        conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER)")
        conn.execute("INSERT INTO games VALUES ('A', 'square8', 2)")
        conn.commit()
    finally:
        conn.close()
    target = tmp_path / "result.npz"

    def run(force=False):
        return parallel.call(
            [str(source)], SimpleNamespace(value="square8"), 2, str(target), use_cache=True, force_export=force
        )

    def snapshot():
        return {p.relative_to(tmp_path): (p.stat().st_ino, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}

    if warm:
        assert run() == 2
    prior = snapshot()
    parallel.encode.return_value = ([object()], ["Game B: partial:1/3"])
    assert run(force=warm) is None
    assert snapshot() == prior
    parallel.encode.reset_mock()
    parallel.encode.return_value = ([object(), object()], [])
    assert run() == (0 if warm else 2)
    assert parallel.encode.call_count == (0 if warm else 1)
    assert run() == 0
    assert parallel.encode.call_count == (0 if warm else 1)
    with parallel.np.load(target, allow_pickle=False) as data:
        for key, expected in parallel.arrays.items():
            parallel.np.testing.assert_array_equal(data[key], expected)


@pytest.mark.parametrize("case", ["clean", "warm", "missing", "cold", "cap", "direct"])
@pytest.mark.parametrize("players", [2, 3, 4])
def test_required_sources_before_publication(parallel, tmp_path, monkeypatch, case, players):
    """Use the actual loader and cache, with one synthetic sample per source."""
    import __future__

    import sqlite3

    cache = _isolated_cache(tmp_path, monkeypatch)
    a, b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    for source in (a, b):
        conn = sqlite3.connect(source)
        try:
            conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER)")
            conn.execute("INSERT INTO games VALUES (?, 'square8', ?)", (source.stem, players))
            conn.commit()
        finally:
            conn.close()

    opened = []
    failure = sqlite3.OperationalError("transient synthetic failure")
    fail = False

    class Reader:
        unreadable_games = {}

        def __init__(self, path):
            self.key = Path(path).stem
            opened.append(self.key)
            if fail and self.key == "b":
                raise failure

        def close(self):
            pass

        def iterate_games_with_probs(self, **kwargs):
            for record in self.iterate_games(**kwargs):
                yield *record, {}

        def iterate_games(self, **kwargs):
            yield {"game_id": self.key, "source": "selfplay"}, object(), [object()]

        def query_games(self, **kwargs):
            return []

    scope = parallel.call.__globals__
    scope.update(GameReplayDB=Reader, get_export_cache=lambda: cache)
    path = ROOT / "scripts/export_replay_dataset_parallel.py"
    body = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", "") == "load_games_from_db"]
    exec(compile(ast.Module(body, []), str(path), "exec", __future__.annotations.compiler_flag), scope)
    parallel.encode.side_effect = lambda games, *args, **kwargs: ([g["game_id"] for g in games], [])
    monkeypatch.setattr(
        sys.modules["app.training.parallel_encoding"],
        "samples_to_arrays",
        lambda ids: {"features": parallel.np.zeros((len(ids), 1, 4, 4)), "game_ids": parallel.np.asarray(ids)},
    )
    target = tmp_path / "out.npz"
    args = ([str(a), str(b)], SimpleNamespace(value="square8"), players)

    def run(force=False):
        return parallel.call(
            *args, str(target), use_cache=True, force_export=force, max_games=1 if case == "cap" else None
        )

    def snapshot():
        return {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    if case == "direct":
        fail = True
        for missing in (False, True):
            if missing:
                b.unlink()
            assert [g["game_id"] for g in scope["load_games_from_db"](*args)] == ["a"]
        return

    if case in ("warm", "missing"):
        assert run() == 2
    if case == "missing":
        b.unlink()
    fail = case in ("warm", "cold")
    if case in ("warm", "missing", "cold"):
        before = snapshot()
        if case == "missing":
            with pytest.raises(FileNotFoundError, match=r"b\.sqlite"):
                run(force=True)
        else:
            with pytest.raises(sqlite3.OperationalError) as exc:
                run(force=case == "warm")
            assert exc.value is failure
        assert snapshot() == before
        if case == "missing":
            return
        fail = False

    opened.clear()
    expected = ["a"] if case == "cap" else ["a", "b"]
    assert run(force=case == "warm") == len(expected)
    assert opened == ["a", "b"]  # Also with a cap: b could hold a better copy
    with parallel.np.load(target, allow_pickle=False) as data:
        assert data["game_ids"].tolist() == expected
    opened.clear()
    assert run() == 0
    assert opened == []


@pytest.mark.parametrize("when", ["never", "after_publish", "before_cache_save"])
def test_cache_belongs_to_publisher(parallel, publication, monkeypatch, tmp_path, when):
    cache = _isolated_cache(tmp_path, monkeypatch)
    monkeypatch.setitem(parallel.call.__globals__, "get_export_cache", lambda: cache)
    live = tmp_path / "result.npz"
    publish = publication.publish_npz
    save = cache._save_cache_entry

    def replace_output():
        with parallel.np.load(live) as data:
            replacement = dict(data)
        replacement["values"] = parallel.np.array([-1, 1])

        def write_other(path):
            with path.open("wb") as stream:
                parallel.np.savez_compressed(stream, **replacement)

        publish(live, write_other, lambda path: validate_values(path, [-1, 1]), archive_existing=False)

    def validate_values(path, expected):
        with parallel.np.load(path, allow_pickle=False) as data:
            assert data["values"].tolist() == expected

    def after_publish(*args, **kwargs):
        result = publish(*args, **kwargs)
        replace_output()
        return result

    def before_save(*args, **kwargs):
        replace_output()
        return save(*args, **kwargs)

    with monkeypatch.context() as hook:
        if when == "after_publish":
            hook.setattr(publication, "publish_npz", after_publish)
        elif when == "before_cache_save":
            hook.setattr(cache, "_save_cache_entry", before_save)
        assert parallel.run(live) == 2

    replaced = when != "never"
    validate_values(live, [-1, 1] if replaced else [1, -1])
    parallel.encode.reset_mock()
    assert parallel.run(live) == (2 if replaced else 0)
    assert parallel.encode.call_count == int(replaced)
    validate_values(live, [1, -1])
    assert parallel.run(live) == 0


@pytest.mark.parametrize("case", ["new", "replace", "archive", "symlink"])
def test_cache_stat_matches_published_output(parallel, publication, tmp_path, monkeypatch, case):
    target = tmp_path / "sample.npz"
    live = target
    if case != "new":
        target.write_bytes(b"old")
    if case == "symlink":
        live = tmp_path / "alias.npz"
        live.symlink_to(target.name)
    observed = []
    real = publication.publish_npz

    def observe(*args, **kwargs):
        capture = kwargs["on_published"]

        def inspect(info):
            assert Path(str(target) + ".lock").exists()
            assert not observed
            observed.append(info)
            capture(info)

        kwargs["on_published"] = inspect
        return real(*args, **kwargs)

    monkeypatch.setattr(publication, "publish_npz", observe)
    assert parallel.call(
        [], SimpleNamespace(value="square8"), 2, str(live), use_cache=True, archive_existing=case == "archive"
    ) == 2
    info = live.stat()
    assert observed == [info]
    assert parallel.cache.record_export.call_args.kwargs["output_identity"] == [
        info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino
    ]
    assert live.is_symlink() == (case == "symlink")
    assert [p.read_bytes() for p in tmp_path.glob("*.archived_*")] == ([b"old"] if case == "archive" else [])


def test_missing_publication_stat_skips_cache_without_losing_archive(parallel, publication, tmp_path, monkeypatch):
    target = tmp_path / "result.npz"
    target.write_bytes(b"before")
    real = os.fstat
    failed = []

    def fail_published(fd):
        info = real(fd)
        if os.path.samestat(info, target.stat()):
            failed.append(fd)
            raise OSError("synthetic observation failure")
        return info

    monkeypatch.setattr(publication.os, "fstat", fail_published)
    assert parallel.call(
        [], SimpleNamespace(value="square8"), 2, str(target), use_cache=True, archive_existing=True
    ) == 2
    assert len(failed) == 1
    with pytest.raises(OSError) as exc:
        real(failed[0])
    assert exc.value.errno == errno.EBADF
    parallel.cache.record_export.assert_not_called()
    assert [p.read_bytes() for p in tmp_path.glob("*.archived_*")] == [b"before"]
    with parallel.np.load(target, allow_pickle=False) as data:
        assert data["values"].tolist() == [1, -1]


def test_parallel_cache_without_identity_marker_rebuilds_once(parallel, tmp_path, monkeypatch):
    import json

    cache = _isolated_cache(tmp_path, monkeypatch)
    monkeypatch.setitem(parallel.call.__globals__, "get_export_cache", lambda: cache)
    live = tmp_path / "result.npz"
    assert parallel.run(live) == 2
    (path,) = cache.cache_dir.glob("export_*.json")
    entry = json.loads(path.read_text())
    version, context = json.loads(entry["export_context"])
    assert context.pop("publication_identity_version") == 2
    entry["export_context"] = json.dumps([version, context], sort_keys=True, separators=(",", ":"))
    path.write_text(json.dumps(entry))
    parallel.encode.reset_mock()
    assert parallel.run(live) == 2
    assert parallel.run(live) == 0
    assert parallel.encode.call_count == 1


def _serial_request(cache, export, source):
    """Execute the serial CLI from option selection to cache recording, before events."""
    script = (ROOT / "scripts/export_replay_dataset.py").read_text()
    body = next(f.body for f in ast.parse(script).body if getattr(f, "name", "") == "main")
    start = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "options")
    end = next(i + 1 for i, n in enumerate(body) if isinstance(n, ast.If) and "cache.record_export(" in ast.unparse(n))
    module = ast.parse("def request(args, board_type='square8', include_sources=None, exclude_sources=None): pass")
    module.body[0].body = body[start:end]
    assert "safe_emit_event_async" not in ast.unparse(module)
    from app.training.replay_filter import REPLAY_FILTER_VERSION

    scope = {
        "REPLAY_FILTER_VERSION": REPLAY_FILTER_VERSION,
        "db_paths": [str(source)],
        "get_export_cache": lambda: cache,
        "export_replay_dataset_multi": export,
        "np": pytest.importorskip("numpy"),
        "os": os,
        "sys": sys,
    }
    exec(compile(module, "serial_export", "exec"), scope)
    return scope["request"]


@pytest.mark.parametrize("case", ["clean", "before_record", "competitor", "after_record", "missing", "old", "disabled"])
def test_serial_cache_belongs_to_publisher(publication, tmp_path, monkeypatch, case):
    import json
    import sqlite3

    np = pytest.importorskip("numpy")
    source = tmp_path / "source.db"
    db = sqlite3.connect(source)
    try:
        db.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, completed INTEGER)")
    finally:
        db.close()
    cache = _isolated_cache(tmp_path, monkeypatch)
    live = tmp_path / "export.npz"
    calls = []
    competing_record = []

    def entry():
        (path,) = cache.cache_dir.glob("export_*.json")
        return path

    def publish(count, callback=None):
        def save(temp):
            with temp.open("wb") as stream:
                np.savez_compressed(stream, values=np.arange(count))

        publication.publish_npz(live, save, lambda _: None, archive_existing=True, on_published=callback)

    def export(*, sample_every, on_published=None, **kwargs):
        calls.append(sample_every)
        if case == "disabled":
            assert on_published is None
        count = 2 if sample_every == 1 else 3
        publish(count, None if case == "missing" else on_published)
        kwargs["report"].total_samples = count
        kwargs["report"].total_games = 1
        if calls == [1]:
            if case == "before_record":
                publish(3)
            elif case == "competitor":
                assert invoke(2) is None
                competing_record.append(entry().read_bytes())
        return True

    request = _serial_request(cache, export, source)

    def invoke(interval=1):
        return request(
            SimpleNamespace(
                output=str(live), board_type="square8", num_players=2, use_cache=case != "disabled",
                force_export=False, history_length=3, feature_version=2, sample_every=interval,
                max_games=None, max_samples=None, require_completed=False, min_moves=None, max_moves=None,
                max_move_index=None, no_rank_aware_values=False, parity_fixtures_dir=None, exclude_recovery=False,
                board_aware_encoding=True, append=False, encoder_version="default", no_require_moves=False,
                min_quality=None, min_elo=None, include_heuristics=False, full_heuristics=False,
                strict=False, quality_weighted=False, quality_tier=None,
            )
        )

    assert invoke() is None
    if case == "after_record":
        publish(3)
    replaced = case in ("before_record", "after_record", "competitor")
    with np.load(live) as data:
        assert len(data["values"]) == (3 if replaced else 2)
    if case in ("missing", "disabled"):
        assert not list(cache.cache_dir.glob("export_*.json"))
        return
    if case == "competitor":
        assert entry().read_bytes() == competing_record[0]
        assert invoke(2) == 0
    if case == "old":
        record = json.loads(entry().read_text())
        context = json.loads(record["export_context"])
        context[1].pop("publication_identity_version", None)
        record["export_context"] = json.dumps(context, sort_keys=True, separators=(",", ":"))
        entry().write_text(json.dumps(record))
    if replaced or case == "old":
        assert invoke() is None
    assert invoke() == 0
    assert calls == {"clean": [1], "competitor": [1, 2, 1]}.get(case, [1, 1])
    with np.load(live) as data:
        assert data["values"].tolist() == [0, 1]
    assert json.loads(entry().read_text())["samples_exported"] == 2


@pytest.mark.parametrize(
    "case",
    ["missing_globals", "missing_features", "truncated", "shape", "shape_without_mp", "create", "rebuild", "match",
     "late", "dangling", "missing_game_ids", "newly_reserved"],
)
def test_serial_append_guard(tmp_path, publication, case, monkeypatch):
    """Isolate the existing-file join before staging, without encoding games."""
    np = pytest.importorskip("numpy")
    path = tmp_path / "output.npz"
    source = (ROOT / "app/training/replay_export.py").read_text()
    body = next(n.body for n in ast.parse(source).body if getattr(n, "name", "") == "_export_replay_dataset_multi")
    monkeypatch.setitem(sys.modules, "app.utils.npz_publication", publication)
    nodes = [n for n in body if isinstance(n, ast.Assign)
             and ast.unparse(n.targets[0]) in ("existing_output", "expected_output")]
    nodes += [n for n in body if isinstance(n, ast.If) and ast.unparse(n.test) == "append and existing_output"]
    code = compile(ast.Module(body=nodes, type_ignores=[]), "serial_append", "exec")

    def arrays(markers, channels):
        rows = np.asarray(markers)
        return {
            "features": np.zeros((len(rows), channels, 8, 8), dtype=np.float32),
            "game_ids": np.asarray([f"game-{row}" for row in markers]),
            "globals": rows[:, None],
            "values": rows,
            "policy_indices": rows[:, None],
            "policy_values": np.ones((len(rows), 1)),
            "values_mp": np.zeros((len(rows), 4)),
            "num_players": np.full(len(rows), 2),
        }

    if case not in ("create", "late", "dangling"):
        prior = arrays([1, 2], 56 if case.startswith("shape") else 40)
        if case.startswith("missing_"):
            del prior[case.removeprefix("missing_")]
        if case == "shape_without_mp":
            del prior["values_mp"]
            del prior["num_players"]
        np.savez_compressed(path, **prior)
        if case == "truncated":
            path.write_bytes(path.read_bytes()[:-50])
        before = path.read_bytes(), path.stat().st_ino

    scope = {"np": np, "os": os, "output_path": str(path), "append": case != "rebuild"}
    scope["save_kwargs"] = arrays([3, 4, 5], 40)
    scope["reserved"] = {"game-1"} if case == "newly_reserved" else set()
    if case == "newly_reserved":
        with pytest.raises(ValueError, match="now excluded"):
            exec(code, scope)
        assert (path.read_bytes(), path.stat().st_ino) == before
        return
    if case == "dangling":
        path.symlink_to("missing.npz")
        prior_link = path.lstat()
    if case in ("late", "dangling", "create", "rebuild", "match"):
        exec(code, scope)
        assert scope["save_kwargs"]["values"].tolist() == ([1, 2, 3, 4, 5] if case == "match" else [3, 4, 5])
    else:
        with pytest.raises(ValueError, match="--output") as caught:
            exec(code, scope)
        assert str(path) in str(caught.value)
        assert caught.value.__cause__ is not None
    if case not in ("create", "late", "dangling"):
        assert (path.read_bytes(), path.stat().st_ino) == before
    if case not in ("create", "rebuild", "late", "dangling"):
        return

    if case == "late":
        before = _other_writer(publication, path)
    published = []
    scope.update(publish_npz=publication.publish_npz, on_published=published.append, write=write, validate=validate)
    (publish,) = [n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "archived"]
    save = compile(ast.Module(body=[publish], type_ignores=[]), "serial_publish", "exec")
    if case in ("late", "dangling"):
        with pytest.raises(FileExistsError, match="--output"):
            exec(save, scope)
            if case == "late":
                assert path.read_bytes() == before[0]
        assert not published
        assert list(tmp_path.iterdir()) == [path]
        if case == "late":
            assert (path.read_bytes(), path.stat().st_ino) == before
        else:
            assert os.path.samestat(path.lstat(), prior_link) and os.readlink(path) == "missing.npz"
    else:
        exec(save, scope)
        assert len(published) == 1 and path.read_bytes() == b"new"
        if case == "rebuild":
            assert scope["archived"].read_bytes() == before[0]


def _other_writer(publication, target):
    def check(temp):
        assert temp.read_bytes() == b"competing export"

    publication.publish_npz(target, lambda temp: temp.write_bytes(b"competing export"), check, archive_existing=False)
    return target.read_bytes(), target.stat().st_ino


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("compete", [False, True])
def test_parallel_append_late_file(dispatch, parallel, publication, tmp_path, alias, compete):
    live = requested = tmp_path / "out.npz"
    if alias:
        requested = tmp_path / "alias.npz"
        requested.symlink_to(live.name)
    receipts = []

    def load(*args, **kwargs):
        if compete:
            receipts.append(_other_writer(publication, live))
        return [{}]

    parallel.load.side_effect = load
    dispatch.exporter.side_effect = parallel.call
    if compete:
        with pytest.raises(FileExistsError, match="--output"):
            dispatch.invoke(requested, append=True, use_cache=True)
            assert live.read_bytes() == receipts[0][0]
        assert receipts == [(live.read_bytes(), live.stat().st_ino)]
        parallel.cache.record_export.assert_not_called()
    else:
        assert dispatch.invoke(requested, append=True, use_cache=True) == 0
        parallel.cache.record_export.assert_called_once()
    if alias:
        assert requested.is_symlink() and os.readlink(requested) == live.name
    assert set(tmp_path.iterdir()) == {live, requested}


@pytest.mark.parametrize("kind", ["regular", "alias", "dangling"])
def test_create_only_rejects_directory_entry(publication, tmp_path, kind):
    live = tmp_path / "out.npz"
    other = tmp_path / "other.npz"
    if kind == "regular":
        live.write_bytes(b"prior")
    else:
        if kind == "alias":
            other.write_bytes(b"prior")
        live.symlink_to(other.name)
    snapshot = set(tmp_path.iterdir())
    prior = live.lstat()
    with pytest.raises(FileExistsError, match="--output") as caught:
        publication.publish_npz(
            live, lambda _: pytest.fail("staged"), validate, archive_existing=True,
            require_absent=True, on_published=lambda _: pytest.fail("notified")
        )
    assert str(live) in str(caught.value)
    assert set(tmp_path.iterdir()) == snapshot
    assert os.path.samestat(prior, live.lstat())
    if kind != "regular":
        assert live.is_symlink() and os.readlink(live) == other.name
    if kind != "dangling":
        assert live.read_bytes() == b"prior"


@pytest.mark.parametrize(
    ("mode", "fault"),
    [(mode, fault) for mode in ("existing", "new", "rebuild") for fault in ("missing", "error")]
    + [("existing", "invalid"), ("existing", "valid")],
)
def test_serial_append_validation(tmp_path, publication, monkeypatch, mode, fault):
    """An existing append target has no recovery archive if validation fails."""
    np = pytest.importorskip("numpy")
    source = (ROOT / "app/training/replay_export.py").read_text()
    body = next(n.body for n in ast.parse(source).body if getattr(n, "name", "") == "_export_replay_dataset_multi")
    (validate_fn,) = [n for n in body if getattr(n, "name", "") == "validate"]
    (publish,) = [n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "archived"]
    code = compile(ast.Module(body=[validate_fn, publish], type_ignores=[]), "serial_validation", "exec")

    name = "app.coordination.npz_validation"
    spec = importlib.util.spec_from_file_location(name, ROOT / "app/coordination/npz_validation.py")
    validator = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, validator)
    spec.loader.exec_module(validator)
    monkeypatch.setitem(sys.modules, "app.training", None)

    def save(path, markers, moves):
        with path.open("wb") as stream:
            np.savez_compressed(
                stream, features=np.zeros((len(markers), 40, 8, 8), dtype=np.float32),
                values=np.asarray(markers, dtype=np.float32), policy_indices=np.zeros((len(markers), 1)),
                move_numbers=np.arange(moves),
            )

    live = tmp_path / "test.npz"
    if mode != "new":
        save(live, [1, 2], 2)
        publication.publish_npz(live, lambda p: save(p, [8, 9], 2), lambda p: None, archive_existing=False)
        assert validator.validate_npz_structure(live).valid
        before = live.read_bytes(), live.stat().st_ino

    def fail(path):
        raise RuntimeError("injected validator failure")

    if fault == "missing":
        monkeypatch.setitem(sys.modules, name, None)
    elif fault == "error":
        monkeypatch.setattr(validator, "validate_npz_structure", fail)

    published = []
    moves = 3 if mode == "existing" and fault != "valid" else 5
    scope = dict(
        Path=Path, np=np, output_path=str(live), append=mode != "rebuild", existing_output=mode != "new",
        publish_npz=publication.publish_npz, on_published=published.append, expected_output=None,
        write=lambda path: save(path, [1, 2, 3, 4, 5], moves),
    )
    if mode == "existing" and fault != "valid":
        with pytest.raises(ValueError) as caught:
            exec(code, scope)
        if fault == "invalid":
            assert "validation rejected" in str(caught.value)
        else:
            assert "validation could not run" in str(caught.value)
            assert isinstance(caught.value.__cause__, ImportError if fault == "missing" else RuntimeError)
        assert (live.read_bytes(), live.stat().st_ino) == before
        assert not published
        assert list(tmp_path.iterdir()) == [live]
    else:
        exec(code, scope)
        assert len(published) == 1
        with np.load(live) as data:
            assert data["values"].tolist() == [1, 2, 3, 4, 5]
        if mode == "rebuild":
            assert scope["archived"].read_bytes() == before[0]
        else:
            assert scope["archived"] is None


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("warm", [False, True])
def test_read_error_after_first_row_never_certifies_partial_sources(
    parallel, tmp_path, monkeypatch, players, warm
):
    import __future__
    import sqlite3

    cache = _isolated_cache(tmp_path, monkeypatch)
    a, b = (tmp_path / name for name in ("a.sqlite", "b.sqlite"))
    for db in (a, b):
        conn = sqlite3.connect(db)
        try:
            conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER)")
            conn.executemany("INSERT INTO games VALUES (?, 'square8', ?)",
                             [(db.stem + str(i), players) for i in (1, 2)])
            conn.commit()
        finally:
            conn.close()

    fail = False
    emitted = []

    class Reader:
        unreadable_games = {}

        def __init__(self, path):
            self.path = path

        def close(self):
            pass

        def iterate_games_with_probs(self, **kwargs):
            for record in self.iterate_games(**kwargs):
                yield *record, {}

        def iterate_games(self, **kwargs):
            conn = sqlite3.connect(self.path)
            try:
                for (game_id,) in conn.execute("SELECT game_id FROM games ORDER BY game_id"):
                    emitted.append(game_id)
                    yield {"game_id": game_id, "source": "selfplay"}, object(), [object()]
                    if fail and game_id == "b1":
                        raise sqlite3.OperationalError("second source interrupted")
            finally:
                conn.close()

    scope = parallel.call.__globals__
    scope.update(GameReplayDB=Reader, get_export_cache=lambda: cache)
    path = ROOT / "scripts/export_replay_dataset_parallel.py"
    body = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", "") == "load_games_from_db"]
    exec(compile(ast.Module(body, []), str(path), "exec", __future__.annotations.compiler_flag), scope)
    parallel.encode.side_effect = lambda games, *args, **kwargs: ([g["game_id"] for g in games], [])
    monkeypatch.setattr(sys.modules["app.training.parallel_encoding"], "samples_to_arrays",
                        lambda ids: {"features": parallel.np.zeros((len(ids), 1, 4, 4)),
                                     "game_ids": parallel.np.asarray(ids)})
    target = tmp_path / "out.npz"

    def run(paths=(a, b), output=target, force=False):
        return parallel.call([str(db) for db in paths], SimpleNamespace(value="square8"), players,
                             str(output), use_cache=True, force_export=force)

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    if warm:
        assert run() == 4
    before = snapshot()
    fail = True
    emitted.clear()
    with pytest.raises(sqlite3.OperationalError, match="second source"):
        run(force=warm)
    assert emitted == ["a1", "a2", "b1"]
    assert snapshot() == before
    fail = False
    assert run() == (0 if warm else 4)
    cold = tmp_path / "cold.npz"
    assert run(output=cold) == 4
    with parallel.np.load(target) as out, parallel.np.load(cold) as reference:
        assert out["game_ids"].tolist() == reference["game_ids"].tolist() == ["a1", "a2", "b1", "b2"]
    assert run(paths=(a,)) == 2
    with parallel.np.load(target) as out:
        assert out["game_ids"].tolist() == ["a1", "a2"]


@pytest.mark.parametrize("missing", [False, True])
def test_serial_open_failure_is_fatal(tmp_path, missing):
    import sqlite3

    source = (ROOT / "app/training/replay_export.py").read_text()
    fn = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "_export_replay_dataset_multi")
    loop = next(n for n in fn.body if isinstance(n, ast.For) and "db_idx" in ast.unparse(n.target))
    end = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.ImportFrom)
               and n.module == "app.db.move_data_validator")
    loop.body = loop.body[:end]
    code = compile(ast.Module([loop], []), "open_sources", "exec")
    a, b = tmp_path / "a", tmp_path / "b"
    a.touch()
    if not missing:
        b.touch()

    def open_db(path):
        if path == b:
            raise sqlite3.OperationalError("source B failed")
        return object()

    with pytest.raises(FileNotFoundError if missing else sqlite3.OperationalError):
        exec(code, {"os": os, "db_paths": [a, b], "readers": None, "_open_db_with_retry": open_db,
                    "_is_db_locked_error": lambda _: False})


@pytest.mark.parametrize("explicit", [True, False])
def test_cli_does_not_silently_shrink_requested_inputs(explicit):
    source = (ROOT / "scripts/export_replay_dataset.py").read_text()
    fn = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "main")
    assignments = {ast.unparse(n.targets[0]): n for n in fn.body if isinstance(n, ast.Assign)}
    loop = next(n for n in fn.body if isinstance(n, ast.For) and "validate_database_for_export" in ast.unparse(n))
    args = SimpleNamespace(db_paths=["a", "b"] if explicit else ["a"], board_type="square8", num_players=3)
    scope = dict(args=args, db_paths=["a", "b"], os=os,
                 validate_database_for_export=lambda path, **kw: (path == "a", "read failure"))
    prog = compile(ast.Module([assignments["required_sources"], assignments["valid_db_paths"], loop], []),
                   "source_validation", "exec")
    if explicit:
        with pytest.raises(ValueError, match="b: read failure"):
            exec(prog, scope)
    else:
        exec(prog, scope)
        assert scope["valid_db_paths"] == ["a"]


@pytest.mark.parametrize("case", [
    "match", "old_short", "new_short", "missing", "wrong_board", "damaged",
    "replaced", "during_stage", "stale_checksums", "wrong_count", "ragged_policy",
])
def test_full_append_keeps_every_seat_and_metadata_row(publication, tmp_path, case):
    import numpy as np

    from app.training.data_quality import embed_checksums_in_save_kwargs

    def rows(ids, time):
        count = len(ids)
        result = {k: np.asarray(ids) for k in (
            "values", "move_numbers", "total_game_moves", "phases", "victory_types",
            "engine_modes", "move_types", "opponent_elo", "generator_elo", "quality_score",
            "opponent_types", "sample_weights", "timestamps"
        )}
        result.update(
            features=np.zeros((count, 40, 8, 8)), globals=np.zeros((count, 7)),
            policy_indices=np.zeros((count, 1), dtype=object),
            policy_values=np.ones((count, 1), dtype=object),
            values_mp=np.zeros((count, 4)), num_players=np.full(count, 3),
            heuristics=np.zeros((count, 21)), board_type=np.asarray("square8"),
            metadata=np.asarray(dict(game_count=1, newest_game_time=time, sample_count=count)),
            max_policy_index=np.asarray(max(ids)),
        )
        return result

    live = tmp_path / "live.npz"
    prior, new = rows([8, 9], "2026-02-01"), rows([3, 4, 5], "2026-01-01")
    if case == "old_short":
        prior["timestamps"] = np.asarray([8])
    if case == "new_short":
        new["opponent_elo"] = np.asarray([3])
    if case == "missing":
        del new["heuristics"]
    if case == "wrong_board":
        prior["board_type"] = np.asarray("hex8")
    if case == "wrong_count":
        prior["metadata"].item()["sample_count"] = 8
    if case == "ragged_policy":
        new["policy_indices"] = np.ones((3, 2), dtype=object)
        new["policy_values"] = np.full((3, 2), 0.5, dtype=object)
    embed_checksums_in_save_kwargs(prior)
    if case == "stale_checksums":
        prior["values"][0] = 33
    np.savez_compressed(live, **prior)
    if case == "damaged":
        live.write_bytes(live.read_bytes()[:-30])
    before = live.read_bytes()
    if case not in ("match", "replaced", "during_stage", "ragged_policy"):
        with pytest.raises(ValueError, match="--output"):
            publication.join_replay_rows(live, new)
        assert live.read_bytes() == before
        return
    merged, expected = publication.join_replay_rows(live, new)
    assert all(len(v) == 5 for v in merged.values() if v.ndim)
    assert merged["metadata"].item() == dict(
        sample_count=5, game_count=2, newest_game_time="2026-02-01"
    )
    assert merged["values"].tolist() == [8, 9, 3, 4, 5]
    assert merged["opponent_types"].tolist() == [8, 9, 3, 4, 5]
    assert merged["max_policy_index"].item() == 9
    if case == "ragged_policy":
        assert [len(r) for r in merged["policy_indices"]] == [1, 1, 2, 2, 2]

    def replace():
        replacement = tmp_path / "new"
        replacement.write_bytes(b"other publisher")
        os.replace(replacement, live)

    def write(path):
        with path.open("wb") as f:
            np.savez_compressed(f, **embed_checksums_in_save_kwargs(merged))
        if case == "during_stage":
            replace()

    def commit():
        publication.publish_npz(live, write, lambda _: None, archive_existing=False, expected_output=expected)

    if case in ("replaced", "during_stage"):
        if case == "replaced":
            replace()
        with pytest.raises(publication.ExportBusyError):
            commit()
        assert live.read_bytes() == b"other publisher"
    else:
        commit()
        with np.load(live) as data:
            assert data["values"].tolist() == [8, 9, 3, 4, 5]
    assert list(tmp_path.iterdir()) == [live]


@pytest.mark.parametrize("flag,value", [
    ("max_move_index", 0), ("parity_fixtures_dir", "fixtures"), ("exclude_recovery", True),
    ("no_rank_aware_values", True), ("min_quality", 0), ("min_elo", 900),
    ("quality_tier", "quality"), ("quality_weighted", True),
])
def test_serial_filter_dispatch(flag, value):
    from app.training.export_source_policy import needs_serial_options

    args = SimpleNamespace(max_move_index=None, parity_fixtures_dir=None, exclude_recovery=False,
                           no_rank_aware_values=False, min_quality=None, min_elo=None,
                           quality_tier="bootstrap", quality_weighted=False)
    assert not needs_serial_options(args)
    setattr(args, flag, value)
    assert needs_serial_options(args)


def test_search_policy_cannot_become_one_hot(dispatch, parallel, tmp_path):
    import __future__

    from app.training.export_source_policy import RequiresSerialPolicy

    class Reader:
        unreadable_games = {}

        def __init__(self, path):
            pass

        def close(self):
            pass

        def iterate_games_with_probs(self, **kwargs):
            yield {"game_id": "good"}, object(), [object()], {}
            yield {"game_id": "soft"}, object(), [object()], {1: {"x": 0.2, "y": 0.3, "z": 0.5}}

    scope = parallel.call.__globals__
    scope.update(GameReplayDB=Reader)
    script = ROOT / "scripts/export_replay_dataset_parallel.py"
    body = [n for n in ast.parse(script.read_text()).body if getattr(n, "name", "") == "load_games_from_db"]
    exec(compile(ast.Module(body, []), str(script), "exec", __future__.annotations.compiler_flag), scope)
    target = tmp_path / "existing.npz"
    target.write_bytes(b"good")
    with pytest.raises(RequiresSerialPolicy, match="--workers 1"):
        parallel.call([str(script)], SimpleNamespace(value="square8"), 3, str(target), use_cache=False)
    parallel.encode.assert_not_called()
    assert target.read_bytes() == b"good"
    dispatch.exporter.side_effect = RequiresSerialPolicy("policy")
    # Falling through this isolated branch enters the serial exporter in main().
    assert dispatch.invoke(target, append=False) is None
    assert target.read_bytes() == b"good"
