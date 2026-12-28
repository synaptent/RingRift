"""Small fixtures for the diff check and the per-shard Playwright summary."""

import json
import subprocess
import sys

import pytest

from scripts import check_browser_attempts as browser
from scripts import check_code_health as health

BASELINE = {"largest_noncanonical_modules": [{"path": "src/big.ts", "lines": 5}]}


def errors(name, before, after):
    return health.check_changes({name: (before, after)}, BASELINE)


def test_hotspots_and_files_outside_the_top_list():
    lines = "code\n"
    assert errors("src/big.ts", lines * 3, lines * 4)
    assert not errors("src/big.ts", lines * 7, lines * 6)
    assert errors("src/other.ts", lines * 6, lines * 7)
    assert errors("src/new.ts", "", lines * 6)
    assert not errors("src/new.ts", "", lines * 5)
    assert not errors("src/shared/engine/engine.ts", "", lines * 6)
    assert not errors("src/server/gen.ts", "", "// @generated\n" + lines * 6)
    assert not errors("ai-service/app/rules/example.py", "", lines * 6)


def test_python_markers_keep_scope_conditions_and_multiplicity():
    path = "ai-service/tests/test_example.py"
    code = "@pytest.mark.skipif(\n    flag, reason='offline')\ndef test_one():\n    self.skipTest('x')\n"
    assert not errors(path, code, "\n" + code)
    assert not errors(path, code, "")
    assert errors(path, code, code.replace("one", "two"))
    assert errors(path, code, code.replace("flag", "True"))
    assert errors(path, code, code + "    self.skipTest('x')\n")
    assert errors(path, "", "@unittest.expectedFailure\ndef test_it(): pass")


def test_typescript_markers_include_title_scope_and_repetitions():
    path = "tests/demo.test.tsx"
    code = "test('a', () => { test.skip(\n  offline, 'reason'); });"
    assert not errors(path, code, "// it.todo('x')\n" + code)
    assert errors(path, code, code.replace("offline", "true"))
    assert errors(path, code, code.replace("'a'", "'b'"))
    assert errors(path, code, code + code)
    assert errors(path, "", "it.todo('x');")
    assert errors(path, "", "test.skip.each<number>([0])('case', () => {});")
    assert errors(path, "", "xdescribe('a', () => {});")
    assert not errors(path, code, "")
    predicate = "test.skip(({ browserName }) => browserName === 'webkit', 'offline');"
    assert errors(path, predicate, predicate.replace("webkit", "chromium"))
    assert errors(path, "", "test.fail(true, 'known issue');")
    assert errors(path, "", "it.failing('case', () => {});")
    assert not errors(path, "it.skip('a', () => {});", "it.skip('a', () => work());")


def test_git_base_not_candidate_snapshot_controls_growth(tmp_path, monkeypatch, capsys):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    snapshot = tmp_path / "docs/data/code_health_baseline.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(json.dumps(BASELINE))
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
    snapshot.write_text(json.dumps({"largest_noncanonical_modules": [{"path": "other", "lines": 100}]}))
    (tmp_path / "src").mkdir()
    (tmp_path / "src/new file.ts").write_text("line\n" * 6)
    git("add", ".")
    monkeypatch.setattr(health, "ROOT", tmp_path)
    monkeypatch.setattr(health, "SNAPSHOT", snapshot)
    monkeypatch.setattr(sys, "argv", ["check", "--base", "HEAD"])
    assert health.main() == 1
    assert "src/new file.ts: 6 lines exceeds 5" in capsys.readouterr().err


def report(outcome, *attempts, expected="passed"):
    test = {
        "status": outcome,
        "expectedStatus": expected,
        "results": [{"retry": i, "status": status} for i, status in enumerate(attempts)],
    }
    stats = dict.fromkeys(("expected", "skipped", "unexpected", "flaky"), 0)
    stats[outcome] = 1
    return {
        "errors": [],
        "stats": stats,
        "suites": [{"specs": [], "suites": [{"specs": [{"tests": [test]}]}]}],
    }


def test_browser_first_attempts_and_skips():
    data = report("flaky", "timedOut", "passed")
    data["suites"].extend(report("skipped", "skipped")["suites"])
    data["stats"]["skipped"] += 1
    summary = browser.summarize(data)
    assert summary["first_attempts"] == {"timedOut": 1, "skipped": 1}
    assert summary["retry_assisted_passes"] == 1
    assert browser.summarize(report("expected", "passed"))["retry_assisted_passes"] == 0
    surprise = report("unexpected", "passed", expected="failed")
    assert browser.summarize(surprise)["unexpected_passes"] == 1


def test_browser_exit_status_and_privacy(tmp_path, capsys):
    path = tmp_path / "attempts.json"
    assert browser.main(path) == 1
    path.write_text("{")
    assert browser.main(path) == 1
    data = report("flaky", "failed", "passed")
    data["suites"][0]["title"] = "private test input"
    path.write_text(json.dumps(data))
    assert browser.main(path) == 0
    output = capsys.readouterr().out
    assert "::warning::" in output and "private test input" not in output
    path.write_text(json.dumps(report("unexpected", "failed")))
    assert browser.main(path) == 1


def test_incomplete_results_are_not_clean_runs():
    partial = report("expected", "passed")
    partial["stats"]["expected"] = 2
    for data in (
        partial,
        report("expected"),
        report("skipped", "skipped"),
        report("unexpected", "interrupted"),
        report("expected", "passed") | {"errors": [{"message": "global error"}]},
    ):
        with pytest.raises(ValueError):
            browser.summarize(data)
