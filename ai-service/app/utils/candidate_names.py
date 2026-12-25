"""File names of candidate models: candidate_<board>_<n>p[_<version>][_<attempt>].pth

Every attempt at a training job of the work queue has a name of its own, so a second attempt never
overwrites the model of the first. Older files have no attempt in their name and were reused. So are
those of the trainings that process_spawner_orchestrator.py, training_execution.py and
training_executor_actions.py start.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections import Counter
from pathlib import Path

_CONFIG = re.compile(r"candidate_([a-z]+\d*_[2-4]p)(?=[_.]|$)")
_VERSION = re.compile(r"_v\d")


def _job_part(work_id: str) -> str:
    """The job in a file name. An id that can't be used as it is gets a checksum, so that no two are alike."""
    if work_id and not re.fullmatch(r"[A-Za-z0-9-]{1,60}", work_id):
        readable = re.sub(r"[^A-Za-z0-9]+", "-", work_id).strip("-")[:60]
        work_id = f"{readable}-{hashlib.sha256(work_id.encode()).hexdigest()[:8]}"
    return f"job-{work_id}" if work_id else "job"


def new_candidate_name(config_key: str, model_version: str = "", work_id: str = "") -> str:
    """The file name for one attempt at a training. No two calls return the same one."""
    parts = ["candidate", config_key]
    if model_version and model_version != "v2":
        parts.append(model_version)
    parts.append(f"{_job_part(work_id)}-{uuid.uuid4().hex[:8]}")
    return "_".join(parts) + ".pth"


def candidate_config(name: str | Path) -> str | None:
    """The board and number of players of a candidate, like "hex8_2p". None for other files."""
    match = _CONFIG.match(Path(name).name)
    return match.group(1) if match else None


def is_attempt_path(path: object, config_key: str, work_id: str) -> bool:
    """Whether path is models/<name>, with a name that new_candidate_name gave an attempt at this job."""
    if not work_id or not isinstance(path, str):
        return False
    name = rf"candidate_{re.escape(config_key)}(_[A-Za-z0-9._-]+)?_{re.escape(_job_part(work_id))}-[0-9a-f]{{8}}\.pth"
    return re.fullmatch(f"models/{name}", path) is not None


def has_default_version(name: str | Path) -> bool:
    """Whether the name of a candidate gives no version."""
    match = _CONFIG.match(Path(name).name)
    return bool(match) and not _VERSION.match(Path(name).name, match.end())


def newest_candidates(listing: str, per_config: int) -> list[tuple[str, int]]:
    """Name and size of the newest candidates for each board and number of players.

    listing is the output of "aws s3 ls": lines of date, time, size and name.
    """
    files = []
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[3].endswith(".pth") and parts[3] == Path(parts[3]).name and parts[2].isdigit():
            files.append((parts[0], parts[1], int(parts[2]), parts[3]))
    found: list[tuple[str, int]] = []
    count: Counter[str] = Counter()
    for _date, _time, size, name in sorted(files, reverse=True):
        config_key = candidate_config(name)
        if config_key and count[config_key] < per_config:
            count[config_key] += 1
            found.append((name, size))
    return found
