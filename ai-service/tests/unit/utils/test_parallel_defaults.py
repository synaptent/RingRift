"""Unit tests for app.utils.parallel_defaults env parsing and bounds validation."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from app.utils import parallel_defaults


def _double(value: int) -> int:
    return value * 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", None),
        ("   ", None),
        ("not-a-number", None),
        ("0", None),
        ("-4", None),
        ("4", 4),
    ],
)
def test_import_with_ringrift_max_workers_env_never_crashes(
    raw: str, expected: int | None
) -> None:
    """Importing parallel_defaults (loaded by app.main) must survive bad RINGRIFT_MAX_WORKERS."""
    ai_service_root = Path(parallel_defaults.__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ai_service_root)
    env["RINGRIFT_MAX_WORKERS"] = raw

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.utils.parallel_defaults as m; print(repr(m.MAX_WORKERS_OVERRIDE))",
        ],
        cwd=ai_service_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == repr(expected)


@pytest.mark.parametrize("raw", ["   ", "invalid", "1.5"])
def test_get_parallel_games_default_falls_back_on_invalid_env(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raw: str,
) -> None:
    """Whitespace or non-integer RINGRIFT_MAX_PARALLEL_GAMES falls back instead of crashing."""
    monkeypatch.setenv("RINGRIFT_MAX_PARALLEL_GAMES", raw)
    monkeypatch.delenv("RINGRIFT_IS_COORDINATOR", raising=False)

    with caplog.at_level(logging.WARNING, logger="app.utils.parallel_defaults"):
        result = parallel_defaults.get_parallel_games_default()

    assert isinstance(result, int)
    assert result >= 2
    if raw.strip():
        assert any("RINGRIFT_MAX_PARALLEL_GAMES" in rec.message for rec in caplog.records)


def test_get_parallel_games_default_honors_valid_env_int(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RINGRIFT_MAX_PARALLEL_GAMES", "6")
    assert parallel_defaults.get_parallel_games_default() == 6
    monkeypatch.setenv("RINGRIFT_MAX_PARALLEL_GAMES", "0")
    assert parallel_defaults.get_parallel_games_default() == 1


@pytest.mark.parametrize("bad_workers", [0, -2, True, False])
def test_parallel_map_rejects_invalid_max_workers(bad_workers: int | bool) -> None:
    """Zero, negative, or bool max_workers must raise ValueError instead of falling through or crashing."""
    with pytest.raises(ValueError, match="max_workers"):
        parallel_defaults.parallel_map_threads(_double, [1, 2], max_workers=bad_workers)
    with pytest.raises(ValueError, match="max_workers"):
        parallel_defaults.parallel_map_processes(_double, [1, 2], max_workers=bad_workers)
    with pytest.raises(ValueError, match="max_workers"):
        parallel_defaults.parallel_map_unordered(_double, [1, 2], max_workers=bad_workers)


def test_parallel_map_threads_and_unordered_work_with_valid_workers() -> None:
    assert parallel_defaults.parallel_map_threads(_double, [1, 2, 3], max_workers=2) == [2, 4, 6]
    assert sorted(
        parallel_defaults.parallel_map_unordered(_double, [1, 2, 3], max_workers=2)
    ) == [2, 4, 6]


@pytest.mark.parametrize("bad_limit", [0, -1, True, False])
def test_parallel_async_rejects_invalid_max_concurrent_without_deadlock_or_warning(
    bad_limit: int | bool,
) -> None:
    """max_concurrent <= 0 (Semaphore(0) deadlock) or bool raises ValueError and closes coroutines."""

    async def _sample(value: int) -> int:
        return value + 1

    async def _run() -> None:
        coros = [_sample(1), _sample(2)]
        with pytest.raises(ValueError, match="max_concurrent"):
            await asyncio.wait_for(
                parallel_defaults.parallel_async(coros, max_concurrent=bad_limit),
                timeout=1.0,
            )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        asyncio.run(_run())
    unawaited = [w for w in caught if "was never awaited" in str(w.message)]
    assert unawaited == []


def test_parallel_async_honors_positive_max_concurrent() -> None:
    async def _sample(value: int) -> int:
        await asyncio.sleep(0)
        return value * 3

    result = asyncio.run(
        parallel_defaults.parallel_async([_sample(i) for i in range(4)], max_concurrent=2)
    )
    assert result == [0, 3, 6, 9]
