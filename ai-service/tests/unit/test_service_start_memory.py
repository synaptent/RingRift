"""The AI service starts without loading libraries that it does not use."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run(code: str) -> str:
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_the_service_does_not_load_unused_libraries() -> None:
    code = (
        "import sys, app.main; "
        "print([m for m in ('pandas', 'matplotlib', 'h5py', 'rich', 'pyarrow') if m in sys.modules])"
    )
    assert _run(code) == "[]"


def test_optional_names_are_still_there_on_first_use() -> None:
    from app.coordination import core_utils
    from app.utils import optional_imports

    for name in core_utils.__all__:
        value = getattr(core_utils, name)
        if name.endswith("_AVAILABLE") or name in ("numpy", "torch", "aiohttp", "pandas", "pd", "yaml", "rich"):
            assert value is getattr(optional_imports, name)
    with pytest.raises(AttributeError):
        core_utils.no_such_name  # noqa: B018


def test_hdf5_files_are_still_read(tmp_path) -> None:
    if importlib.util.find_spec("h5py") is None:
        pytest.skip("h5py is not installed")
    code = (
        "import sys, numpy as np\n"
        "from app.training.data_loader import get_sample_count\n"
        "assert 'h5py' not in sys.modules\n"
        "import h5py\n"
        f"path = {str(tmp_path / 'three.h5')!r}\n"
        "with h5py.File(path, 'w') as f: f['values'] = np.zeros(3)\n"
        "print(get_sample_count(path))\n"
    )
    assert _run(code) == "3"
