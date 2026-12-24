"""Exercise the aggregate report with in-memory location results only."""

import sys

import pytest

from scripts import cluster_cleanup_orphan_games as cleanup

pytestmark = pytest.mark.asyncio
LOCATIONS = ("local", "cluster", "s3", "owc")


@pytest.fixture
def locations(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("No discovery, database or subprocess calls in report tests")

    monkeypatch.setattr(cleanup.subprocess, "run", unexpected)
    monkeypatch.setattr(cleanup.sqlite3, "connect", unexpected)
    monkeypatch.setattr(cleanup, "get_cluster_nodes", unexpected)
    monkeypatch.setattr(cleanup, "find_local_databases", unexpected)
    calls = []
    results = {}

    def report(name, dry_run):
        calls.append((name, dry_run))
        return results[name]

    async def cluster(dry_run):
        return report("cluster", dry_run)

    monkeypatch.setattr(cleanup, "cleanup_local", lambda base_dir, dry_run: report("local", dry_run))
    monkeypatch.setattr(cleanup, "cleanup_cluster", cluster)
    monkeypatch.setattr(cleanup, "cleanup_s3", lambda dry_run: report("s3", dry_run))
    monkeypatch.setattr(cleanup, "cleanup_owc", lambda dry_run: report("owc", dry_run))
    return results, calls


@pytest.mark.parametrize(("execute", "found"), [(False, 1), (False, 0), (True, 1)])
async def test_partial_result_fails_even_without_candidates(locations, monkeypatch, capsys, execute, found):
    results, calls = locations
    results["local"] = cleanup.CleanupStats(
        location="local",
        databases_processed=1,
        orphans_found=found,
        orphans_removed=found if execute else 0,
        errors=["broken.db: unsupported layout"],
    )
    mode = "--execute" if execute else "--dry-run"
    monkeypatch.setattr(sys, "argv", ["cleanup", "--location", "local", mode])
    with pytest.raises(SystemExit) as failure:
        await cleanup.main()
    assert failure.value.code == 1
    assert calls == [("local", not execute)]
    out = capsys.readouterr().out
    assert "broken.db: unsupported layout" in out
    totals = out.split("TOTALS:")[1]
    assert "Databases: 1" in totals and f"Orphans found: {found}" in totals
    assert "Errors: 1" in totals and "incomplete" in totals.lower()
    assert "--execute" not in out
    if execute:
        assert "Orphans removed: 1" in totals


@pytest.mark.parametrize("failed", LOCATIONS)
async def test_one_failed_location_blocks_the_entire_preview(locations, monkeypatch, capsys, failed):
    results, calls = locations
    for name in LOCATIONS:
        results[name] = cleanup.CleanupStats(location=name, orphans_found=1)
    results[failed].errors.extend(["first", "second"])
    monkeypatch.setattr(sys, "argv", ["cleanup", "--location", "all"])
    with pytest.raises(SystemExit) as failure:
        await cleanup.main()
    assert failure.value.code == 1
    assert calls == [(name, True) for name in LOCATIONS]
    out = capsys.readouterr().out
    assert all(f"{name.upper()}:" in out for name in LOCATIONS)
    totals = out.split("TOTALS:")[1]
    assert "Orphans found: 4" in totals and "Errors: 2" in totals
    for message in ("first", "second"):
        assert (message in out) == (failed == "local")
    assert "--execute" not in out


@pytest.mark.parametrize(("execute", "found"), [(False, 1), (False, 0), (True, 1)])
async def test_clean_summary(locations, monkeypatch, capsys, execute, found):
    results, calls = locations
    results["local"] = cleanup.CleanupStats(location="local", orphans_found=found)
    monkeypatch.setattr(sys, "argv", ["cleanup", "--location", "local"] + (["--execute"] if execute else []))
    await cleanup.main()
    assert calls == [("local", not execute)]
    out = capsys.readouterr().out
    assert "Errors: 0" in out and "incomplete" not in out.lower()
    assert ("--execute" in out) == (found > 0 and not execute)
