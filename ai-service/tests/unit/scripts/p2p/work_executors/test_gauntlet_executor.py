"""A gauntlet job that names a candidate evaluates that candidate or nothing. No game is played."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from scripts.p2p.work_executors.gauntlet_executor import execute_gauntlet_work

NAME = "candidate_hex8_2p_job-7-1a2b3c4d.pth"


@pytest.mark.asyncio
async def test_a_missing_candidate_is_not_replaced_by_another_model(monkeypatch, tmp_path):
    """The games of another model would have counted for the candidate."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    for other in ("candidate_hex8_2p.pth", "canonical_hex8_2p.pth"):
        (tmp_path / "models" / other).write_bytes(b"other")
    fetch = AsyncMock(return_value=False)
    work = {"work_id": "job"}

    with (
        patch("app.config.env.env", SimpleNamespace(gauntlet_enabled=True, is_coordinator=False)),
        patch("scripts.p2p.work_executors.training_executor._try_fetch_model_from_s3", fetch),
        patch("app.training.game_gauntlet.run_baseline_gauntlet") as play,
    ):
        config = {"board_type": "hex8", "num_players": 2, "candidate_model": f"models/{NAME}"}
        assert not await execute_gauntlet_work(work, config, "node", tmp_path)

    play.assert_not_called()
    assert fetch.await_args.args[0] == NAME
    assert work["error"] == f"model_not_found:models/{NAME}"
