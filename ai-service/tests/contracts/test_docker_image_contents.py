"""The images in docker/ hold every file and package that their commands import.

This does everything short of building them: it copies what an image copies, hides
the packages that it does not install, and runs its program from the copy.
docker/Dockerfile.cmaes-worker is covered by tests/unit/distributed/test_cmaes_workers.py.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

AI_SERVICE = Path(__file__).resolve().parents[2]

HIDE_PACKAGES = """
import sys

class Missing:
    names = set(filter(None, sys.argv.pop(1).split(",")))
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in self.names:
            raise ModuleNotFoundError(f"No module named {name!r} in the image", name=name)

sys.meta_path.insert(0, Missing())
sys.path.insert(0, "")
"""

SERVE = "from app.main import app; assert '/ai/move' in app.openapi()['paths']"
TRAIN = "import app.training.train_loop, scripts.run_cmaes_optimization"
EVALUATE = """
from app.distributed.queue import EvalTask
from scripts.cmaes_cloud_worker import process_task

result = process_task(EvalTask(
    task_id="t", candidate_id=0, weights={"WEIGHT_STACK_CONTROL": 1.0}, board_type="square8",
    num_players=2, games_per_eval=2, max_moves=6, eval_mode="initial-only",
))
assert result.status == "success", result.error
"""


def _stage(dockerfile: str, name: str) -> str:
    text = (AI_SERVICE / "docker" / dockerfile).read_text()
    return next(s for s in re.split(r"^FROM ", text, flags=re.M) if f" AS {name}\n" in s)


def _copy_what_the_image_copies(stage: str, image: Path) -> None:
    allowed = re.findall(r"^!([^/\s]+)", (AI_SERVICE / ".dockerignore").read_text(), re.M)
    for source, destination in re.findall(r"^COPY (?!--)(\S+) (\S+)$", stage, re.M):
        assert source.split("/")[0] in allowed, f".dockerignore leaves out {source}"
        if source.endswith("/"):
            shutil.copytree(
                AI_SERVICE / source,
                image / destination,
                symlinks=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        else:
            (image / destination).mkdir(parents=True, exist_ok=True)
            shutil.copy(AI_SERVICE / source, image / destination)


def _modules_missing_from(pip_install: str) -> set[str]:
    """Modules installed here that neither this command nor its packages' needs install."""
    todo = [Requirement(word) for word in shlex.split(pip_install) if re.match(r"\w", word)]
    seen = set()
    while todo:
        wanted = todo.pop()
        key = (canonicalize_name(wanted.name), frozenset(wanted.extras))
        if key in seen:
            continue
        seen.add(key)
        try:
            needs = metadata.requires(wanted.name) or []
        except metadata.PackageNotFoundError:
            continue
        for need in map(Requirement, needs):
            extras = wanted.extras or {""}
            if need.marker is None or any(need.marker.evaluate({"extra": e}) for e in extras):
                todo.append(need)
    installed = {name for name, _ in seen}
    return {
        module
        for module, owners in metadata.packages_distributions().items()
        if installed.isdisjoint(map(canonicalize_name, owners))
    }


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("dockerfile", "stage", "program"),
    [
        ("Dockerfile.inference", "inference", SERVE),
        ("Dockerfile.training", "training", TRAIN),
        ("Dockerfile.training", "training-cpu", TRAIN),
        ("Dockerfile.worker", "production", EVALUATE),
    ],
    ids=["inference", "training", "training-cpu", "worker"],
)
def test_the_image_has_what_it_imports(dockerfile, stage, program, tmp_path):
    _copy_what_the_image_copies(_stage(dockerfile, stage), tmp_path)
    if stage == "inference":
        install = re.search(r"^RUN pip install ((?:.*\\\n)*.*)$", _stage(dockerfile, "builder"), re.M)
        packages = install[1].replace("\\\n", " ")
    else:  # The others install all of requirements.txt
        packages = re.sub(r"#.*|\n", " ", (AI_SERVICE / "requirements.txt").read_text())
    missing = _modules_missing_from(packages)
    assert "pytest" in missing and "torch" not in missing
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", HIDE_PACKAGES + program, ",".join(missing)],
        cwd=tmp_path,
        env={**env, "RINGRIFT_SKIP_SHADOW_CONTRACTS": "true"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
