"""Scripts that ask for a file's size get it on Linux as on a Mac. Nothing here reaches another computer."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import recover_backup_models

SCRIPTS = Path(__file__).parents[3] / "scripts"
RUN = subprocess.run


def run_here(command, **_):
    """Runs a command that is meant for ssh on this computer."""
    return RUN(["sh", "-c", command[-1]], capture_output=True, text=True, timeout=30, check=False)


@pytest.fixture
def program(tmp_path):
    """Puts a stand-in for a command first in the path."""
    folder = tmp_path / "bin"
    folder.mkdir()

    def add(name, text):
        (folder / name).write_text(f"#!/bin/bash\n{text}\n")
        (folder / name).chmod(0o755)

    add.environment = {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"}
    return add


def test_a_backup_model_is_listed_with_its_size(tmp_path, monkeypatch):
    (tmp_path / "it's model_hex8_2p.pth").write_bytes(b"12345")
    monkeypatch.setattr(recover_backup_models.subprocess, "run", run_here)
    assert [m.size_bytes for m in recover_backup_models.scan_backup_location("host", str(tmp_path))] == [5]


@pytest.mark.parametrize("megabytes, rotated", [(1, False), (11, True)])
def test_the_backup_log_is_rotated_when_it_is_large(tmp_path, program, megabytes, rotated):
    program("aws", "exit 0")
    program("python3", "echo made-up backup")
    log = tmp_path / "logs" / "s3_backup.log"
    log.parent.mkdir()
    log.write_bytes(b"x" * megabytes * 1024 * 1024)
    script = tmp_path / "scripts" / "backup.sh"
    script.parent.mkdir()
    # The script puts its own folders first in the path
    script.write_text(
        (SCRIPTS / "s3_sync_cron.sh").read_text().replace("/Users/armand/local/aws-cli", str(tmp_path / "bin"))
    )

    RUN(["bash", str(script)], env=program.environment, check=True, timeout=60)

    assert (tmp_path / "logs" / "s3_backup.log.old").exists() is rotated
    assert (log.stat().st_size < 1000) is rotated


def test_a_model_of_the_same_size_is_copied_to_every_rented_computer(tmp_path, program):
    computers = [{"id": i, "actual_status": "running", "ssh_host": f"host{i}", "ssh_port": 22} for i in range(3)]
    program("vastai", f"echo '{json.dumps(computers)}'")
    # Like the real one, it reads its input unless it gets -n. The model there has the same size
    program("ssh", '[ "$1" = -n ] || cat > /dev/null\ncase "$*" in *stat*) echo 5 ;; *) echo /root/ringrift ;; esac')
    program("scp", 'echo "${@: -1}" >> "$COPIED"')
    (tmp_path / "scripts").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "ringrift_best_sq8_2p.pth").write_bytes(b"12345")
    script = shutil.copy(SCRIPTS / "cluster_vast_setup.sh", tmp_path / "scripts")

    RUN(
        ["bash", str(script), "--sync-models"],
        env={**program.environment, "COPIED": str(tmp_path / "copied")},
        check=True, timeout=60, stdin=subprocess.DEVNULL,
    )

    copied = (tmp_path / "copied").read_text().split()
    assert copied == [
        f"root@host{i}:/root/ringrift/ai-service/models/ringrift_best_sq8_2p.pth" for i in range(3)
    ]
