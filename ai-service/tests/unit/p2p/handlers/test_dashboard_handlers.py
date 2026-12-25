"""The two pages of the P2P program are found and sent unchanged."""

from __future__ import annotations

from pathlib import Path

import pytest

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
