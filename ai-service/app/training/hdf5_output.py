"""Publish only complete HDF5 conversions, without truncating the input."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_IMODE

import numpy as np

from app.utils.file_utils import atomic_output_path


def check_position_column(key: str, array: np.ndarray, rows: int) -> None:
    """Check one column at a time so the command can release each array after writing."""
    if key == "num_players" and array.size == 1:
        return  # Older exports carry one count for the whole file.
    if key == "values" and array.shape not in ((rows,), (rows, 1)):
        raise ValueError("Expected one scalar per position in values, with extra seats in values_mp")
    per_position = {"globals", "values_mp", "num_players", "policy_indices", "policy_values", "game_ids"}
    if key in per_position and (not array.ndim or len(array) != rows):
        raise ValueError(f"Expected {rows} positions in {key}, got shape {array.shape}")


@contextmanager
def staged_hdf5(source: str | Path, destination: str | Path) -> Iterator[Path]:
    """Keep output links and permissions, replacing the target after close and verification."""
    target = Path(destination).resolve()
    mode = None
    if target.exists():
        if target.samefile(source):
            raise ValueError("HDF5 output must differ from the NPZ input")
        if not target.is_file():
            raise ValueError(f"Expected a regular HDF5 output file: {target}")
        if not os.access(target, os.W_OK):
            raise PermissionError(f"Cannot write HDF5 output: {target}")
        mode = S_IMODE(target.stat().st_mode)
    with atomic_output_path(target) as staged:
        yield staged
        if mode is not None:
            staged.chmod(mode)
