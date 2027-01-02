"""An old date on published data warns on a pull request and fails the daily run."""

import importlib
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = json.loads((ROOT / "docs/data/results_snapshot.json").read_text(encoding="utf-8"))
# The published charts show the real training date, so it stays and "today" follows it.
TODAY = date.fromisoformat(SNAPSHOT["training_as_of"]) + timedelta(days=500)
LIMITS = {"check_results_evidence": 30, "check_reviewer_surface": 45, "check_ai_surface": 45}
MISSING = object()


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(TODAY.year, TODAY.month, TODAY.day)


@pytest.fixture(params=LIMITS)
def check(request, tmp_path, monkeypatch, capsys):
    """Run one script on copies of its files, with the given date and changes."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = importlib.import_module(request.param)
    monkeypatch.setattr(module, "date", FixedDate)
    names = [name for name in ("SNAPSHOT_PATH", "MANIFEST_PATH") if hasattr(module, name)]

    def run(as_of, *options, change=None):
        for name in names:
            data = json.loads((ROOT / "docs/data" / getattr(module, name).name).read_text(encoding="utf-8"))
            for part, key in ((data, "as_of"), (data.get("replay_check", {}), "date")):
                if as_of is MISSING:
                    part.pop(key, None)
                elif key in part:
                    part[key] = as_of
            if change and name == "MANIFEST_PATH":
                change(data)
            copy = tmp_path / getattr(module, name).name
            copy.write_text(json.dumps(data), encoding="utf-8")
            monkeypatch.setattr(module, name, copy)
        monkeypatch.setattr("sys.argv", [request.param, *options])
        status = module.main()
        captured = capsys.readouterr()
        return status, captured.out, captured.err

    run.script = request.param
    return run


def days_ago(days):
    return (TODAY - timedelta(days=days)).isoformat()


def test_date_at_the_limit_passes_in_both_modes(check):
    limit = days_ago(LIMITS[check.script])
    for options in ([], ["--freshness-only"]):
        status, out, err = check(limit, *options)
        assert (status, err) == (0, "")
        assert "stale" not in out


def test_date_past_the_limit_warns_on_changes_and_fails_daily(check):
    too_old = days_ago(LIMITS[check.script] + 1)

    status, out, err = check(too_old)
    assert (status, err) == (0, "")
    assert "::warning::" in out and "is stale" in out and "::error::" not in out

    status, out, _ = check(too_old, "--freshness-only")
    assert status == 1
    assert "::error::" in out and "is stale" in out


@pytest.mark.parametrize(
    "as_of",
    [MISSING, None, "", "15 June 2027", "2027-02-30", days_ago(-1)],
    ids=["missing", "null", "empty", "not-iso", "impossible", "future"],
)
def test_missing_unreadable_and_future_dates_fail_in_both_modes(check, as_of):
    status, _, err = check(as_of)
    assert status == 1 and "as_of" in err

    status, out, _ = check(as_of, "--freshness-only")
    assert status == 1 and "::error::" in out and "as_of" in out


@pytest.mark.parametrize("age", [0, 400], ids=["new", "old"])
def test_wrong_content_still_fails_whatever_the_date(check, age):
    def spoil(data):
        if check.script == "check_results_evidence":
            data["repo_verifiable_claims"].clear()
        elif check.script == "check_reviewer_surface":
            data["must_read"].append("docs/NO_SUCH_FILE.md")
        else:
            data["supported_ai_surfaces"][0]["path"] = "ai-service/no_such_folder"

    status, _, err = check(days_ago(age), change=spoil)
    assert status == 1
    assert "check failed" in err


@pytest.mark.parametrize("check", ["check_results_evidence"], indirect=True)
@pytest.mark.parametrize("options", [[], ["--freshness-only"]], ids=["change", "daily"])
def test_different_dates_in_the_two_result_files_fail(check, options):
    status, out, err = check(days_ago(1), *options, change=lambda data: data.update(as_of=days_ago(2)))
    assert status == 1
    assert "does not match evidence manifest" in out + err


def test_failure_says_who_does_what(check):
    _, out, _ = check(days_ago(400), "--freshness-only")
    assert "A maintainer must" in out
    heading = "Renew the published dates"
    assert heading in out
    guide = (ROOT / "docs/REVIEWER_GUIDE.md").read_text(encoding="utf-8")
    assert f"## {heading}\n" in guide


def test_daily_workflow_checks_all_three_dates():
    workflow = (ROOT / ".github/workflows/results-freshness.yml").read_text(encoding="utf-8")
    for script in LIMITS:
        assert f"python3 scripts/{script}.py --freshness-only\n" in workflow
