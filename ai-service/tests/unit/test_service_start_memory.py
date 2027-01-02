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


_SERVER = """
import json, logging, os, sys
from unittest.mock import AsyncMock, MagicMock
for name in ("RINGRIFT_ORCHESTRATION", "RINGRIFT_INFERENCE_ONLY", "RINGRIFT_NODE_ROLE", "RINGRIFT_START_DAEMONS"):
    os.environ.pop(name, None)
from fastapi.testclient import TestClient
from app import main
"""


def test_the_service_answers_and_plays_without_loading_cluster_code() -> None:
    from app.models import BoardType
    from app.training.initial_state import create_initial_state

    state = create_initial_state(BoardType.SQUARE8, 2).model_dump_json(by_alias=True)
    code = _SERVER + f"state = json.loads({state!r})\n" + """
with TestClient(main.app) as client:
    for page in ("/health", "/ready", "/live", "/metrics"):
        # A computer that is short of memory or disk space answers 503 on the first two.
        assert client.get(page).status_code in ((200, 503) if page in ("/health", "/ready") else (200,)), page
    move = client.post("/ai/move", json={"game_state": state, "player_number": 1, "difficulty": 1, "seed": 7})
    assert move.status_code == 200, move.text
    assert move.json()["move"] is not None
print(sorted(m for m in sys.modules if m.startswith(("app.coordination", "app.distributed", "app.p2p"))))
"""
    assert _run(code) == "['app.distributed', 'app.distributed.db_utils', 'app.distributed.health_registry']"


def test_the_service_starts_and_says_so_when_cluster_programs_cannot_be_loaded(tmp_path) -> None:
    # Blocked before the service is imported, so that this test can never start real cluster programs.
    # With its own folder, it can't reach the event queue that programs on this computer share either.
    code = f"import os; os.environ['RINGRIFT_COORDINATION_DIR'] = {str(tmp_path)!r}" + """
import sys
class Broken:
    def find_spec(self, name, path=None, target=None):
        if name.startswith("app.coordination"):
            raise SyntaxError("broken on purpose")
sys.meta_path.insert(0, Broken())
""" + _SERVER + """
assert not any(m.startswith("app.coordination") for m in sys.modules)
os.environ["RINGRIFT_ORCHESTRATION"] = "true"
errors = []
handler = logging.Handler(logging.ERROR)
handler.emit = lambda record: errors.append(record.getMessage())
logging.getLogger("app.main").addHandler(handler)
with TestClient(main.app) as client:
    assert client.get("/live").status_code == 200
print(errors)
"""
    assert "Could not initialize daemon manager: broken on purpose" in _run(code)


def test_a_shutdown_with_nothing_loaded_loads_no_cluster_code() -> None:
    code = _SERVER + """
with TestClient(main.app):
    pass
print([m for m in sys.modules if m.startswith(("app.coordination", "app.distributed", "app.p2p"))])
"""
    assert _run(code) == "[]"


def test_cluster_parts_that_were_loaded_after_the_start_are_closed() -> None:
    code = _SERVER + """
with TestClient(main.app):
    assert "app.coordination" not in sys.modules
    from app.coordination import coordinator_base, daemon_manager
    from app.distributed import db_utils
    manager = MagicMock(shutdown=AsyncMock())
    daemon_manager.DaemonManager._instances[daemon_manager.DaemonManager] = manager
    registry = coordinator_base.get_coordinator_registry()
    registry.shutdown_all = AsyncMock(return_value={})
    db_utils.close_all_connections = MagicMock()
print(manager.shutdown.await_count, registry.shutdown_all.await_count, db_utils.close_all_connections.call_count)
"""
    assert _run(code) == "1 1 1"


def test_the_cluster_classes_can_still_be_read_from_main() -> None:
    from app import main
    from app.coordination import daemon_manager

    assert main.DaemonType is daemon_manager.DaemonType
    assert main.DaemonManager is daemon_manager.DaemonManager
    with pytest.raises(AttributeError):
        main.no_such_name  # noqa: B018
