"""Regression tests for scripts/check_layer_violations.py."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import check_layer_violations


def test_python_fallback_detects_bare_scripts_imports_and_ignores_similar_prefixes(
    tmp_path: Path,
) -> None:
    """Bare `import scripts` / `from scripts import ...` must be flagged without matching `scripts_*`."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    bad_file = app_root / "bad.py"
    bad_file.write_text(
        "\n".join(
            [
                "import scripts",
                "import scripts as s",
                "from scripts import helper",
                "from scripts.sub import thing",
                "import scripts_helper",
                "from scripts_utils.sub import ok",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Non-Python file with matching text must not be scanned.
    (app_root / "README.md").write_text("from scripts.sub import docs_example\n", encoding="utf-8")

    with patch.object(check_layer_violations.shutil, "which", return_value=None):
        violations = check_layer_violations._find_layer_violations(app_root)

    assert violations == [
        (bad_file, 1, "import scripts"),
        (bad_file, 2, "import scripts as s"),
        (bad_file, 3, "from scripts import helper"),
        (bad_file, 4, "from scripts.sub import thing"),
    ]


def test_rg_invocation_uses_word_boundary_and_python_glob(tmp_path: Path) -> None:
    """ripgrep scan must restrict to *.py files and use a real word boundary regex."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    captured_cmd: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="")

    with (
        patch.object(check_layer_violations.shutil, "which", return_value="/usr/bin/rg"),
        patch.object(check_layer_violations.subprocess, "run", side_effect=fake_run),
    ):
        violations = check_layer_violations._find_layer_violations(app_root)

    assert violations == []
    assert "-g" in captured_cmd
    glob_idx = captured_cmd.index("-g")
    assert captured_cmd[glob_idx + 1] == "*.py"
    assert "--no-heading" in captured_cmd
    assert "--with-filename" in captured_cmd
    assert "--color=never" in captured_cmd
    assert check_layer_violations._IMPORT_RE.pattern in captured_cmd
    assert r"\\b" not in check_layer_violations._IMPORT_RE.pattern


def test_rg_error_falls_back_to_python_scanner_instead_of_false_pass(tmp_path: Path) -> None:
    """A ripgrep error (exit code 2) must fall back to Python scanning rather than returning []."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    bad_file = app_root / "leak.py"
    bad_file.write_text("from scripts import leaked\n", encoding="utf-8")

    err_proc = subprocess.CompletedProcess(["rg"], returncode=2, stdout="", stderr="io error")
    with (
        patch.object(check_layer_violations.shutil, "which", return_value="/usr/bin/rg"),
        patch.object(check_layer_violations.subprocess, "run", return_value=err_proc),
    ):
        violations = check_layer_violations._find_layer_violations(app_root)

    assert violations == [(bad_file, 1, "from scripts import leaked")]


def test_rg_oserror_falls_back_to_python_scanner(tmp_path: Path) -> None:
    """An OSError executing ripgrep must fall back to Python scanning."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    bad_file = app_root / "leak.py"
    bad_file.write_text("import scripts\n", encoding="utf-8")

    with (
        patch.object(check_layer_violations.shutil, "which", return_value="/usr/bin/rg"),
        patch.object(
            check_layer_violations.subprocess, "run", side_effect=OSError("exec failed")
        ),
    ):
        violations = check_layer_violations._find_layer_violations(app_root)

    assert violations == [(bad_file, 1, "import scripts")]


def test_rg_parses_matches_cleanly(tmp_path: Path) -> None:
    """ripgrep matches on exit code 0 are parsed into (Path, lineno, stripped_line) tuples."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    hit_file = app_root / "hit.py"
    ok_proc = subprocess.CompletedProcess(
        ["rg"],
        returncode=0,
        stdout=f"{hit_file}:7:    import scripts\n",
        stderr="",
    )

    with (
        patch.object(check_layer_violations.shutil, "which", return_value="/usr/bin/rg"),
        patch.object(check_layer_violations.subprocess, "run", return_value=ok_proc),
    ):
        violations = check_layer_violations._find_layer_violations(app_root)

    assert violations == [(hit_file, 7, "import scripts")]


def test_main_rejects_unexpected_bare_scripts_import(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() reports unexpected bare `import scripts` violations and exits 1."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    (app_root / "offender.py").write_text("import scripts\n", encoding="utf-8")

    with (
        patch.object(check_layer_violations.shutil, "which", return_value=None),
        patch.object(check_layer_violations, "_ALLOWED_EXISTING_VIOLATIONS", set()),
    ):
        rc = check_layer_violations.main(ai_service_root=tmp_path)

    assert rc == 1
    out = capsys.readouterr().out
    assert "app/offender.py:1: import scripts" in out
