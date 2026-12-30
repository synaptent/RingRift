"""Publish only complete HDF5 conversions, without truncating the input."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_IMODE

from app.utils.file_utils import atomic_output_path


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
