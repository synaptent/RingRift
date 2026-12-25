"""Feature versions of the network inputs, and the checks that keep version 4 apart.

Versions 1 to 3 describe the most dangerous opponent with the older choice, see
``select_threat_opponent_half_board_goal``. From version 4 on, the encoders use the
corrected choice. Version 4 also includes everything version 3 changed. The arrays
have the same shape in all versions, so only the version number tells them apart.
Networks and files without a number are older than version 4.

The checks here refuse only mixes that involve version 4 or later. Versions 1 to 3
keep the checks that each program already has. No default uses version 4.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

CORRECTED_THREAT_VERSION = 4
LATEST_FEATURE_VERSION = 4


def uses_corrected_threat(version: Any) -> bool:
    return isinstance(version, (int, np.integer)) and version >= CORRECTED_THREAT_VERSION


def supported_feature_version(version: Any) -> int:
    """The version as a number. A version newer than this code can't be encoded."""
    number = int(version)
    if number > LATEST_FEATURE_VERSION:
        raise ValueError(f"Feature version {number} is not known here. The latest is {LATEST_FEATURE_VERSION}.")
    return number


def refuse_feature_version_mix(first: int | None, second: int | None, what: str) -> None:
    """Raise if the two versions differ and one of them is 4 or later. None: no version is recorded."""
    if first != second and (uses_corrected_threat(first) or uses_corrected_threat(second)):
        raise ValueError(
            f"{what}: feature versions {first or 'not recorded'} and {second or 'not recorded'} can't be mixed. "
            "From version 4 on, the inputs for 3 and 4 players describe another opponent."
        )


def version_record(network: Any) -> dict[str, int]:
    """What a checkpoint without ``_versioning_metadata`` records: version 4 or later, else nothing."""
    version = getattr(getattr(network, "module", network), "feature_version", None)
    return {"feature_version": int(version)} if uses_corrected_threat(version) else {}


def network_feature_version(checkpoint: Any, config: Any) -> int | None:
    """The version in a checkpoint's metadata ``config``, else the one from ``version_record``, else None."""
    version = config.get("feature_version") if isinstance(config, dict) else None
    recorded = checkpoint.get("feature_version") if isinstance(checkpoint, dict) else None
    return int(recorded) if version is None and uses_corrected_threat(recorded) else version


def file_feature_version(path: str | Path) -> int | None:
    """The version recorded in a training file, or None."""
    if Path(path).suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "r") as data:
            return int(np.asarray(data["feature_version"]).item()) if "feature_version" in data else None
    with np.load(path, allow_pickle=False) as data:
        return int(data["feature_version"].item()) if "feature_version" in data.files else None


def refuse_mixed_files(paths: Iterable[str | Path], version: int | None = None) -> None:
    """Raise if files of version 4 or later would be mixed with others, or used as another version.

    Without ``version`` the files are only compared with each other.
    """
    known = version is not None
    for path in paths:
        if not path or not Path(path).exists():
            continue
        try:
            found = file_feature_version(path)
        except (OSError, EOFError, ValueError, zipfile.BadZipFile):
            continue  # Unreadable: the program that reads it decides what to do
        if known:
            refuse_feature_version_mix(version, found, f"Training file {path}")
        else:
            version, known = found, True


def refuse_if_version_gets_lost(path: str | Path) -> None:
    """For programs that don't pass the version on: their result would look like an older one."""
    refuse_feature_version_mix(file_feature_version(path), None, f"{path}, in a program that doesn't record the version")
