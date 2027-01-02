"""Every program that our code, services, schedules and workflows name must be in Git.

Starting a missing program often fails without anyone noticing, because the caller
ignores the error. This looks for ``scripts/….py``, ``scripts/….sh`` and ``-m app.…``
or ``-m scripts.…`` in Python strings, shell scripts, services, schedules, workflows,
Dockerfiles and package.json. It can't see a path that is put together from parts, or
a module name that is stored without ``-m``. Outside Python it also misses a module if
``-m`` and the name are on separate lines, as in a ``.plist``. A second call to a known
missing program in the same file isn't noticed. A program counts as present even if it
exists only in the other ``scripts`` folder (main folder or ``ai-service``).
"""

from __future__ import annotations

import ast
import os
import posixpath
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]

# Calls that can't work. Repair them, then delete the line. Never add a new call.
KNOWN = """
ai-service/app/config/unified_config.py scripts/run_regression_tests.py
ai-service/app/config/unified_config.py scripts/train_nnue_policy_curriculum.py
ai-service/app/coordination/multi_provider_orchestrator.py -m app.selfplay.worker
ai-service/app/coordination/recovery_orchestrator.py -m app.p2p.orchestrator
ai-service/app/distributed/vast_cpu_pipeline.py scripts/merge_databases.py
ai-service/app/execution/backends.py scripts/run_unified_tournament.py
ai-service/app/providers/aws_manager.py -m app.p2p.orchestrator
ai-service/app/providers/hetzner_manager.py -m app.p2p.orchestrator
ai-service/app/providers/lambda_manager.py -m app.p2p.orchestrator
ai-service/deploy/systemd/shadow-tournament.service scripts/shadow_tournament_service.py
ai-service/scripts/auto_deploy_models.py -m scripts.run_model_tournament
ai-service/scripts/cluster_activator.py -m app.distributed.p2p_worker
ai-service/scripts/deploy_p2p_cluster.py -m app.p2p.p2p_orchestrator
ai-service/scripts/node_resilience.py scripts/run_hybrid_selfplay.py
ai-service/scripts/overnight_orchestrator.sh scripts/run_hybrid_selfplay.py
ai-service/scripts/periodic_harvest.sh scripts/train_model.py
ai-service/scripts/resource_aware_router.py scripts/run_hybrid_selfplay.py
ai-service/scripts/run_data_pipeline.py ai-service/scripts/aggregate_jsonl_to_db.py
ai-service/scripts/smart_work_router.py scripts/cmaes_distributed.py
# Kept on purpose for a repair. These programs say what is missing and stop before the call.
ai-service/scripts/ab_test_gpu_training_quality.py scripts/run_hybrid_selfplay.py
ai-service/scripts/weekly_gauntlet.py -m app.gauntlet.runner
"""

# Names that start nothing missing, each with the reason.
FALSE_ALARMS = {
    "ai-service/scripts/cluster_vast_setup.sh ai-service/scripts/setup_env.sh": "creates it on the other computer",
    "ai-service/scripts/cluster_vast_setup.sh scripts/setup_env.sh": "creates it on the other computer",
    "ai-service/scripts/deploy_p2p_autorestart.py scripts/p2p_supervisor_loop.sh": "creates it on the other computer",
    "ai-service/scripts/p2p/loops/job_loops.py scripts/gpu_selfplay_runner.py": "searches for running programs",
    "ai-service/scripts/p2p/loops/job_loops.py scripts/run_hybrid_selfplay.py": "searches for running programs",
    "ai-service/scripts/p2p/loops/job_loops.py scripts/run_self_play.py": "searches for running programs",
    "ai-service/scripts/p2p/orchestrators/job_orchestrator.py -m app.training.selfplay": "searches for running programs",
    "ai-service/scripts/p2p_cluster_status.py scripts/deploy_p2p.py": "only prints it as a hint",
    "ai-service/scripts/run_10hour_cluster_push.py scripts/launch_cluster_push.sh": "writes it with --generate-script",
    "ai-service/scripts/run_10hr_cluster_automation.sh scripts/sync_cluster_data.py": "starts it only if it exists",
    "ai-service/scripts/run_2000_elo_pipeline.sh scripts/run_canonical_training.py": "only prints it as a hint",
    "ai-service/scripts/setup_slack_alerts.sh scripts/cluster_alert.sh": "only prints it as a hint",
}

PATH = re.compile(r"(?<![\w*{}$-])((?:\.?[\w-]+/)*(?:\./)?scripts/[\w./-]+\.(?:py|sh))\b")
# Also as a list: "-m", "app.…"
MODULE = re.compile(r"""(?<![\w-])-m[\s"',\\]+((?:app|scripts)(?:\.\w+)+)""")
LINE_BASED = {".sh", ".service", ".timer", ".yml", ".yaml", ".conf", ".plist", ".template"}


def git(root: Path, *args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    # A developer's own ignore file must not change the result.
    command = ["git", "-c", "core.excludesFile=/dev/null", *args]
    # In a Git hook, GIT_DIR and GIT_INDEX_FILE lead to the repository of the hook.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True)
    assert result.returncode in ok, f"This check needs Git: {result.stderr}"
    return result


def texts(file: str, path: Path) -> Iterator[tuple[int, str]]:
    """The parts of a file that can start a program, without comments and docstrings."""
    if path.suffix == ".py":
        source = path.read_text(encoding="utf-8")
        if "scripts/" not in source and "-m" not in source:
            return
        tree = ast.parse(source, file)
        docstrings = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                yield node.lineno, node.value
            elif isinstance(node, (ast.List, ast.Tuple)):
                for option, module in zip(node.elts, node.elts[1:], strict=False):
                    values = [item.value for item in (option, module) if isinstance(item, ast.Constant)]
                    if len(values) == 2 and values[0] == "-m":
                        yield module.lineno, f"-m {values[1]}"
    elif (
        path.suffix in LINE_BASED
        or "crontab" in file
        or path.name.startswith("Dockerfile")
        or path.name == "package.json"
    ):
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.lstrip().startswith("#"):
                yield number, line


def places(name: str, text: str) -> set[str]:
    """Where a named program could be, seen from the root of the repository."""
    if name.startswith("-m "):
        module = name[3:].replace(".", "/")
        return {f"{base}{module}{end}" for base in ("", "ai-service/") for end in (".py", "/__main__.py")}
    found = {name, name[name.find("scripts/") :]}
    found |= {f"ai-service/{place}" for place in found}
    found |= {f"{folder}/{name}" for folder in re.findall(r"\bcd ([\w./-]+) &&", text)}
    # Git refuses a path outside the repository, such as a folder on another computer.
    return {place for place in map(posixpath.normpath, found) if not place.startswith(("/", "../"))}


def find_missing(root: Path) -> dict[str, list[int]]:
    """``file program`` -> lines, for every named program that isn't in Git."""
    tracked = {file for file in git(root, "ls-files", "-z").stdout.split("\0") if file}
    assert tracked, "Git knows no files here"
    missing: dict[str, list[int]] = {}
    for file in sorted(tracked):
        folders = set(Path(file).parts[:-1])
        path = root / file
        if folders & {"archive", "docs"} or ("tests" in folders and not file.startswith("tests/load/scripts/")):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        for line, text in texts(file, path):
            for name in PATH.findall(text) + [f"-m {module}" for module in MODULE.findall(text)]:
                name = name.removeprefix("./")
                options = places(name, text)
                if options & tracked:
                    continue
                # Some programs stay out of Git on purpose, because they belong to one computer.
                if options and git(root, "check-ignore", "--no-index", *sorted(options), ok=(0, 1)).returncode == 0:
                    continue
                missing.setdefault(f"{file} {name}", []).append(line)
    return missing


def test_every_started_program_is_in_git() -> None:
    missing = find_missing(ROOT)
    known = {line for line in KNOWN.strip().splitlines() if not line.startswith("#")}
    new = [f"{key} (line {lines[0]})" for key, lines in missing.items() if key not in known | set(FALSE_ALARMS)]
    gone = sorted((known | set(FALSE_ALARMS)) - set(missing))

    assert not new, (
        "These programs are not in Git. Correct the name, or add the program. If a name starts nothing, "
        "for example because it is only printed, add it to FALSE_ALARMS with the reason:\n" + "\n".join(new)
    )
    assert not gone, "These are no longer missing. Delete their lines from this file:\n" + "\n".join(gone)


@pytest.fixture
def repo(tmp_path: Path):
    """Put files into a new repository and return what is missing there."""

    def check(files: dict[str, str]) -> set[str]:
        git(tmp_path, "init", "-q")
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        git(tmp_path, "add", "-A")
        return set(find_missing(tmp_path))

    return check


@pytest.mark.parametrize(
    ("file", "text", "program"),
    [
        ("ai-service/app/a.py", 'run(["python", "scripts/gone.py"])\n', "scripts/gone.py"),
        ("ai-service/app/a.py", 'run(f"cd {root} && python {root}/scripts/gone.py")\n', "scripts/gone.py"),
        ("ai-service/app/a.py", 'run([python, "-m", "app.gone.runner"])\n', "-m app.gone.runner"),
        ("ai-service/app/a.py", 'run("python -m app.gone.runner --games 3")\n', "-m app.gone.runner"),
        ("ai-service/scripts/a.sh", 'nohup python "$ROOT/scripts/gone.py" &\n', "scripts/gone.py"),
        ("ai-service/deploy/a.service", "ExecStart=/usr/bin/python3 -m scripts.gone\n", "-m scripts.gone"),
        ("ai-service/config/crontab_a.txt", "5 * * * * python3 scripts/gone.py\n", "scripts/gone.py"),
        (".github/workflows/a.yml", "        run: bash scripts/gone.sh\n", "scripts/gone.sh"),
        ("ai-service/Dockerfile", 'CMD ["python", "scripts/gone.py"]\n', "scripts/gone.py"),
        ("ai-service/Dockerfile.b", 'CMD ["python", "-m", "app.gone.runner"]\n', "-m app.gone.runner"),
        ("config/a.yaml", "command: ['python','-m','app.gone.runner']\n", "-m app.gone.runner"),
        ("ai-service/deploy/a.service.template", "ExecStart={{PYTHON}} scripts/gone.py\n", "scripts/gone.py"),
        ("ai-service/config/crontab_a.txt", "5 * * * * cd /opt/a && python3 scripts/gone.py\n", "scripts/gone.py"),
        ("scripts/a.sh", "cd ../a && python3 scripts/gone.py\n", "scripts/gone.py"),
        ("scripts/a.sh", "bash scripts/../../../gone.sh\n", "scripts/../../../gone.sh"),
        ("package.json", '{"scripts": {"a": "bash scripts/gone.sh"}}\n', "scripts/gone.sh"),
    ],
)
def test_a_new_missing_program_is_found(repo, file: str, text: str, program: str) -> None:
    assert repo({file: text}) == {f"{file} {program}"}


def test_programs_that_exist_or_start_nothing_are_not_reported(repo) -> None:
    assert not repo(
        {
            ".gitignore": "ai-service/scripts/own_computer.sh\n",
            "ai-service/scripts/here.py": '"""Replaces scripts/gone.py."""\n# scripts/gone.py\n',
            "ai-service/app/tool/__main__.py": "",
            "ai-service/app/a.py": 'run(["python", "-m", "app.tool"])\nrun("python scripts/here.py")\n',
            "scripts/top.sh": "# scripts/gone.py\n(cd tools && bash scripts/inner.sh)\nbash scripts/own_computer.sh\n",
            "scripts/cd.sh": "cd /opt/a && scripts/own_computer.sh\ncd ../a && scripts/own_computer.sh\n",
            "scripts/dot.sh": "cd ./tools && bash scripts/inner.sh\n",
            "tools/scripts/inner.sh": "",
            "docs/old.sh": "python scripts/gone.py\n",
        }
    )


def test_a_program_that_is_only_on_this_disk_counts_as_missing(repo, tmp_path: Path) -> None:
    repo({"a.sh": "python scripts/new.py\n"})
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/new.py").write_text("", encoding="utf-8")
    assert set(find_missing(tmp_path)) == {"a.sh scripts/new.py"}

    git(tmp_path, "add", "-A")
    assert not find_missing(tmp_path)


def test_a_git_hook_does_not_lead_to_its_own_repository(repo, tmp_path_factory, monkeypatch) -> None:
    other = tmp_path_factory.mktemp("other")
    git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git/index"))
    assert repo({"a.sh": "python scripts/gone.py\n"}) == {"a.sh scripts/gone.py"}
    assert not (other / ".git/index").exists()


def test_the_message_says_what_to_do(repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo({"a.sh": "echo 'Try scripts/gone.py'\n"})
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    with pytest.raises(AssertionError, match=r"(?s)only printed.*FALSE_ALARMS.*a\.sh scripts/gone\.py \(line 1\)"):
        test_every_started_program_is_in_git()


def test_without_git_the_check_fails(tmp_path: Path) -> None:
    (tmp_path / ".git").write_text("gitdir: gone\n", encoding="utf-8")
    with pytest.raises(BaseException, match="needs Git") as stopped:  # A skip isn't an Exception.
        find_missing(tmp_path)
    assert stopped.type is AssertionError
