"""Exercise the wrapper with no real loop, weights, cloud CLI or network."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
SCRIPT = Path("scripts/run_proven_experiment.sh")
MODEL = Path("models/canonical_square8_2p.pth")
SMALL_OUTPUT = Path("ai-service/data/proven_experiments/small/square8_2p")


@pytest.fixture
def sandbox(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / SCRIPT, tmp_path / SCRIPT)
    # Isolate PATH even on runners with a preinstalled AWS CLI.
    for name in ("bash", "dirname"):
        (tmp_path / name).symlink_to(shutil.which(name))

    service = tmp_path / "ai-service"
    checks = Path("app/ai/serving_checkpoint.py")
    (service / checks).parent.mkdir(parents=True)
    shutil.copy2(ROOT / "ai-service" / checks, service / checks)
    (service / "scripts").mkdir()
    (service / "scripts/minimal_alphazero_loop.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "Path('launched.json').write_text(json.dumps(sys.argv[1:]))\n"
        "work = Path(sys.argv[sys.argv.index('--work-dir') + 1])\n"
        "(work / 'metrics.jsonl').write_text('{\"iteration\": 1}')\n"
    )
    model = tmp_path / "April release" / MODEL
    model.parent.mkdir(parents=True)
    model.write_bytes(b"example")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    Path(f"{model}.sha256").write_text(digest)
    manifest = tmp_path / "docs/data/public_model_artifacts.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"artifacts": {"square8_2p": {"sha256": digest}}}))
    return tmp_path


def run(root, *args):
    return subprocess.run(
        [str(root / SCRIPT), *args],
        cwd=root,
        env={**os.environ, "PATH": str(root), "PYTHON_BIN": sys.executable},
        capture_output=True,
        text=True,
        timeout=15,
    )


def command(result):
    assert result.returncode == 0, result.stderr
    return shlex.split(result.stdout.split("Resolved command:")[1].splitlines()[1])


def test_small_preview_matches_launch_and_cannot_resume(sandbox):
    args = ("square8_2p", "--small", "--release-root", "April release", "--iterations", "4")
    preview = command(run(sandbox, *args, "--print-only"))
    output = sandbox / SMALL_OUTPUT
    launched = sandbox / "ai-service/launched.json"
    assert not output.exists() and not launched.exists()
    assert preview[2:] == [
        "--model", str(sandbox / "April release" / MODEL),
        "--work-dir", "data/proven_experiments/small/square8_2p",
        "--board-type", "square8", "--num-players", "2",
        "--games-per-iter", "32", "--selfplay-budget", "64", "--eval-budget", "64",
        "--lr", "5e-5", "--lr-schedule", "fixed", "--train-lr-scheduler", "none",
        "--train-window", "3", "--iterations", "4",
        "--model-version", "v2", "--feature-version", "2", "--batch-size", "64",
    ]
    result = run(sandbox, *args)
    assert result.returncode == 0, result.stderr
    assert json.loads(launched.read_text()) == preview[2:]
    assert json.loads((output / "summary.json").read_text())["profile"] == "small"
    launched.unlink()
    again = run(sandbox, *args)
    assert again.returncode != 0 and "new --work-dir" in again.stderr
    assert not launched.exists()


@pytest.mark.parametrize("board, budget, window", [("square8", "128", "3"), ("hex8", "200", "5")])
def test_standard_presets(sandbox, board, budget, window):
    config = f"{board}_2p"
    cmd = command(run(sandbox, config, "--dry-run"))
    assert cmd[2:] == [
        "--model", f"models/canonical_{config}.pth",
        "--work-dir", f"data/proven_experiments/{config}",
        "--board-type", board, "--num-players", "2",
        "--games-per-iter", "100", "--selfplay-budget", budget, "--eval-budget", "128",
        "--lr", "5e-5", "--lr-schedule", "fixed", "--train-lr-scheduler", "none",
        "--train-window", window, "--iterations", "10",
    ]


@pytest.mark.parametrize("problem", ["aws", "wrong_release", "missing_sidecar", "bad_sidecar"])
def test_preflight_refuses_before_launch(sandbox, problem):
    model = sandbox / "April release" / MODEL
    sidecar = Path(f"{model}.sha256")
    if problem == "aws":
        (sandbox / "aws").symlink_to(sandbox / "bash")
    elif problem == "wrong_release":
        model.write_bytes(b"different")
        sidecar.write_text(hashlib.sha256(model.read_bytes()).hexdigest())
    elif problem == "missing_sidecar":
        sidecar.unlink()
    else:
        sidecar.write_text("0" * 64)
    result = run(sandbox, "square8_2p", "--small", "--release-root", "April release")
    assert result.returncode != 0
    assert ("AWS CLI" if problem == "aws" else "April Square8") in result.stderr
    assert not (sandbox / "ai-service/launched.json").exists()
    assert not (sandbox / SMALL_OUTPUT).exists()


@pytest.mark.parametrize("args", [
    ("hex8_2p", "--small"),
    ("square8_2p", "--release-root", "April release"),
    ("square8_2p", "--iterations", "0"),
    ("square8_2p", "--work-dir", "--print-only"),
    ("square8_2p", "--python", "--small"),
    ("square8_2p", "--small", "--release-root"),
])
def test_invalid_arguments_never_start_training(sandbox, args):
    result = run(sandbox, *args)
    assert result.returncode != 0
    assert "Resolved command:" not in result.stdout
    assert not (sandbox / "ai-service/launched.json").exists()
