"""Synthetic sources only: no application imports or repository-wide scan."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("code_health_baseline", ROOT / "scripts/code_health_baseline.py")
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)


def write_sources(root: Path, files: dict[str, str]) -> list[Path]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8")
    return list(map(Path, files))


def test_snapshot_is_checkout_and_traversal_independent(tmp_path):
    files = {
        "src/client/z.ts": "export const z = 1;\n",
        "src/client/a.ts": "export const a = 2;\r\n",
        "tests/example.test.ts": "it.todo('later');\n",
        "ai-service/app/isolated.py": "raise RuntimeError('never import')\n",
    }
    first = tmp_path / "first"
    second = tmp_path / "second"
    left = health.measure(first, write_sources(first, files))
    right = health.measure(second, write_sources(second, files)[::-1])
    output = health.serialize(left)
    assert output == health.serialize(right)
    assert str(tmp_path) not in output
    assert output.endswith("\n")
    assert json.loads(output)["browser_first_attempt_flakes"] == {"status": "unavailable"}
    assert left["summary"] == {
        "marker_sites": 1,
        "direct_import_candidates": 1,
        "unparsed_python_files": 0,
        "production_modules": 3,
    }
    assert [row["path"] for row in left["largest_noncanonical_modules"]] == [
        "ai-service/app/isolated.py", "src/client/a.ts", "src/client/z.ts",
    ]


def test_import_candidates_account_for_relative_local_and_external_references(tmp_path):
    paths = write_sources(tmp_path, {
        "ai-service/app/pkg/__init__.py": "from . import relative\n",
        "ai-service/app/pkg/relative.py": "def use():\n    from .. import local\n",
        "ai-service/app/local.py": "import app.called\n",
        "ai-service/app/called.py": "",
        "ai-service/app/from_script.py": "",
        "ai-service/scripts/check.py": "from app.from_script import thing\n",
        "ai-service/app/only_self.py": "import app.only_self\n",
        "ai-service/app/no_refs.py": "",
        "ai-service/app/main.py": "",
        "ai-service/app/run_cli.py": "",
        "ai-service/app/entry.py": "if __name__ == '__main__':\n    pass\n",
        "ai-service/scripts/bad.py": "from app import (\n",
    })
    assert health.import_surface(tmp_path, paths) == {
        "candidates": ["ai-service/app/no_refs.py", "ai-service/app/only_self.py"],
        "unparsed": ["ai-service/scripts/bad.py"],
    }


def test_static_sites_are_not_runtime_outcome_counts(tmp_path):
    paths = write_sources(tmp_path, {
        "tests/e2e/demo.ts": (
            "// test.skip('comment')\n"
            "test.describe.skip('group', () => {});\n"
            "  test.fixme(condition);\n"
            "it.skip.each(values)('case', fn);\n"
            "const message = 'it.todo';\n"
            "xit('pending', fn);\n"
        ),
        "ai-service/tests/test_demo.py": (
            "# pytest.skip()\n"
            "@pytest.mark.skipif(False, reason='conditional')\n"
            "def test_case():\n    pytest.skip('fixture')\n"
        ),
    })
    report = health.measure(tmp_path, paths)
    assert [(row["line"], row["kind"]) for row in report["static_test_markers"]] == [
        (2, "skipif"), (4, "skip"), (2, "skip"), (3, "fixme"), (4, "skip"), (6, "skip"),
    ]
    assert report["largest_noncanonical_modules"] == []


def test_pytestmark_counts_a_whole_module_as_one_source_site(tmp_path):
    paths = write_sources(tmp_path, {
        "ai-service/tests/test_demo.py": (
            "import pytest\n"
            "pytestmark = pytest.mark.skip(reason='module disabled')\n"
            "def test_first(): pass\n"
            "def test_second(): pass\n"
        ),
        "ai-service/tests/test_gpu.py": (
            "import pytest\n"
            "pytestmark=pytest.mark.skipif(False, reason='conditional')\n"
        ),
        "ai-service/tests/test_list.py": (
            "import pytest\n"
            "pytestmark = [pytest.mark.skip(reason='in a list')]\n"
        ),
        "ai-service/tests/test_other.py": (
            "# pytestmark = pytest.mark.skip(reason='old')\n"
            "not_pytestmark = pytest.mark.skip(reason='not applied')\n"
        ),
    })
    assert health.measure(tmp_path, paths)["static_test_markers"] == [
        {"path": "ai-service/tests/test_demo.py", "line": 2, "kind": "skip"},
        {"path": "ai-service/tests/test_gpu.py", "line": 2, "kind": "skipif"},
        {"path": "ai-service/tests/test_list.py", "line": 2, "kind": "skip"},
    ]


def test_hotspot_scope_and_cutoff(tmp_path):
    files = {f"src/client/file{i:02}.ts": "a\n" * i for i in range(1, 28)}
    files.update({
        name: "x\n" * 99 for name in (
            "src/shared/engine/rules.ts", "src/shared/types/game.ts", "src/generated/models.ts",
            "src/client/sample.gen.ts", "src/server/types.d.ts", "src/client/demo.spec.tsx",
            "ai-service/app/game_engine/core.py", "ai-service/app/rules/test.py",
            "ai-service/app/models/core.py", "ai-service/app/ai/archive/old.py",
        )
    })
    files["src/server/api.ts"] = "// @generated\n" + "x\n" * 100
    files["src/client/manual.ts"] = "const text = 'automatically generated';\n"
    report = health.measure(tmp_path, write_sources(tmp_path, files))
    assert report["summary"]["production_modules"] == 28
    rows = report["largest_noncanonical_modules"]
    assert len(rows) == 25
    assert rows[0] == {"path": "src/client/file27.ts", "lines": 27}
    assert rows[-1] == {"path": "src/client/file03.ts", "lines": 3}


def test_inventory_respects_git_and_missing_inputs(tmp_path, monkeypatch):
    write_sources(tmp_path, {"src/tracked space.ts": "", "src/ignored.ts": ""})
    (tmp_path / "src/link.ts").symlink_to("ignored.ts")

    def listing(command, cwd):
        assert cwd == tmp_path
        assert command[:3] == ["git", "ls-files", "-z"]
        return b"src/tracked space.ts\0src/link.ts\0src/data.json\0tests/missing.ts\0"

    monkeypatch.setattr(health.subprocess, "check_output", listing)
    paths = health.tracked_sources(tmp_path)
    assert paths == [Path("src/tracked space.ts"), Path("tests/missing.ts")]
    with pytest.raises(FileNotFoundError):
        health.measure(tmp_path, paths)


def test_stdout_matches_refresh_and_preserves_existing_snapshot(tmp_path, monkeypatch, capsysbinary):
    paths = write_sources(tmp_path, {"tests/example.test.ts": "it.todo('later');\n"})
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_bytes(b"prior")
    monkeypatch.setattr(health, "ROOT", tmp_path)
    monkeypatch.setattr(health, "SNAPSHOT", snapshot)
    monkeypatch.setattr(health, "tracked_sources", lambda root: paths)
    monkeypatch.setattr(sys, "argv", ["baseline", "--stdout"])
    if sys.version_info[:2] != (3, 11):
        with pytest.raises(SystemExit, match="python3.11"):
            health.main()
        assert snapshot.read_bytes() == b"prior"
        return
    health.main()
    output = capsysbinary.readouterr().out
    assert json.loads(output)["summary"]["marker_sites"] == 1
    assert snapshot.read_bytes() == b"prior"
    monkeypatch.setattr(sys, "argv", ["baseline"])
    health.main()
    assert snapshot.read_bytes() == output
    assert capsysbinary.readouterr().out == b""
