"""An older Python is refused with a clear message, before anything is installed or started."""

import os
import runpy
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("project", ["pyproject.toml", "../packages/ringrift-env/pyproject.toml"])
def test_the_project_files_require_311(project):
    assert tomllib.loads((AI_SERVICE / project).read_text())["project"]["requires-python"] == ">=3.11"


@pytest.mark.parametrize(("version", "refused"), [((3, 10, 13), True), ((3, 11, 0), False), ((3, 14, 4), False)])
def test_the_service_does_not_start_on_an_older_python(monkeypatch, version, refused):
    monkeypatch.setattr(sys, "version_info", version)
    if refused:
        with pytest.raises(RuntimeError, match=r"needs Python 3\.11 or newer"):
            runpy.run_path(str(AI_SERVICE / "app/__init__.py"))
    else:
        runpy.run_path(str(AI_SERVICE / "app/__init__.py"))


def _old_python(path: Path) -> None:
    """Stands in for Python 3.10 and notes everything it is asked to do."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '#!/bin/bash\necho "$*" >> "$CALLS"\n[ "$1" = --version ] && echo "Python 3.10.13" && exit 0\nexit 1\n'
    )
    path.chmod(0o755)


@pytest.mark.parametrize("script", ["setup.sh", "run.sh"])
def test_the_scripts_stop_if_the_python_of_the_environment_was_removed(tmp_path, script):
    """The name python alone would then find another one and go on."""
    shutil.copy(AI_SERVICE / script, tmp_path)
    (tmp_path / "venv/bin").mkdir(parents=True)
    (tmp_path / "venv/bin/activate").write_text("")
    (tmp_path / "venv/bin/python").symlink_to(tmp_path / "removed")
    # Each call of pip or python by its name is noted and does nothing
    calls = tmp_path / "calls"
    for name in ("pip", "python"):
        tool = tmp_path / "bin" / name
        tool.parent.mkdir(exist_ok=True)
        tool.write_text(f'#!/bin/bash\necho "{name} $*" >> "{calls}"\n')
        tool.chmod(0o755)
    env = {"PATH": f"{tmp_path}/bin:{Path(sys.executable).parent}:{os.environ['PATH']}"}

    result = subprocess.run(["bash", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)

    assert result.returncode == 1, result.stdout
    assert "rename the folder venv" in result.stdout
    assert not calls.exists()


@pytest.mark.parametrize("script", ["setup.sh", "run.sh"])
@pytest.mark.parametrize("has_venv", [False, True])
def test_the_scripts_stop_on_an_older_python(tmp_path, script, has_venv):
    if script == "run.sh" and not has_venv:
        pytest.skip("run.sh asks for setup.sh first")
    folder = tmp_path / "ai-service"
    folder.mkdir()
    shutil.copy(AI_SERVICE / script, folder)
    _old_python(tmp_path / "bin/python3")
    if has_venv:
        _old_python(folder / "venv/bin/python")
        (folder / "venv/bin/activate").write_text(f'PATH="{folder}/venv/bin:$PATH"\n')
    calls = tmp_path / "calls"
    env = {"PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "CALLS": str(calls)}

    result = subprocess.run(["bash", script], cwd=folder, env=env, capture_output=True, text=True, timeout=30)

    assert result.returncode == 1
    assert "needs Python 3.11 or newer" in result.stdout
    assert "Python 3.10.13" in result.stdout
    # Only asked for its version: nothing was created, installed or started
    assert all(call.startswith(("-c import sys", "--version")) for call in calls.read_text().splitlines())
    assert (folder / "venv").exists() is has_venv


@pytest.mark.parametrize("newer", [None, "python3.12"])
def test_setting_up_another_computer_needs_a_newer_python(tmp_path, newer):
    """No connection is made: a stand-in answers for the other computer, whose python3 is 3.10."""
    calls = tmp_path / "calls"
    ssh = tmp_path / "ssh"
    ssh.write_text(f"""#!/bin/bash
echo "${{@: -1}}" >> "{calls}"
case "${{@: -1}}" in
    *--version*) echo 3.10 ;;
    "which {newer} "*) exit 0 ;;
    which*|"test -x"*) exit 1 ;;
esac
""")
    ssh.chmod(0o755)
    timeout = tmp_path / "timeout"
    timeout.write_text('#!/bin/bash\nshift\nexec "$@"\n')
    timeout.chmod(0o755)

    result = subprocess.run(
        ["bash", str(AI_SERVICE / "scripts/cluster_setup.sh"), "setup", "nowhere.invalid"],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path)},
        capture_output=True, text=True, timeout=30,
    )

    asked = calls.read_text()
    assert result.returncode == (0 if newer else 1), result.stdout + result.stderr
    assert ("No Python 3.11 or newer found" in result.stdout + result.stderr) is (newer is None)
    assert ("rm -rf venv" in asked) is ("pip install" in asked) is (newer is not None)
    assert newer is None or f"{newer} -m venv venv" in asked
