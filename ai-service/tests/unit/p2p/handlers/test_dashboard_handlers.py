"""The two pages of the P2P program are found and sent unchanged."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scripts.p2p.handlers import dashboard
from scripts.p2p.handlers.dashboard import DashboardHandlersMixin

ASSETS = Path(__file__).resolve().parents[4] / "scripts" / "dashboard_assets"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "page"),
    [
        ("handle_dashboard", "dashboard.html"),
        ("handle_work_queue_dashboard", "work_queue_dashboard.html"),
    ],
)
async def test_page_is_sent_unchanged(handler: str, page: str) -> None:
    response = await getattr(DashboardHandlersMixin(), handler)(None)

    assert response.status == 200
    assert response.content_type == "text/html"
    assert response.text == (ASSETS / page).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_resource_page_shows_the_state_of_the_cluster(monkeypatch) -> None:
    state = MagicMock(total_cpu_util=70.0, total_gpu_util=95.0, total_memory_util=50.0, gpu_node_count=1, cpu_node_count=0)
    state.total_jobs, state.nodes = 3, []
    optimizer = MagicMock()
    optimizer.get_cluster_state.return_value = state
    optimizer.get_optimization_recommendation.return_value.to_dict.return_value = {}
    optimizer.get_metrics_dict.return_value = {}
    monkeypatch.setattr(dashboard, "get_resource_optimizer", lambda: optimizer)

    answer = json.loads((await DashboardHandlersMixin().handle_resource_optimizer(None)).text)

    assert answer["available"] is True
    assert answer["cluster_state"]["total_jobs"] == 3
    assert answer["in_target_range"] == {"cpu": True, "gpu": False}
