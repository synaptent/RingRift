"""Regression tests for notification transport session closing and P2PBackend closed-session recreation."""

from __future__ import annotations

import asyncio


class _FakeSession:
    def __init__(self, *, closed: bool = False) -> None:
        self.closed = closed

    async def close(self) -> None:
        self.closed = True


def test_notification_transports_implement_close_and_clear_session() -> None:
    from scripts.p2p.transports.notification_transports import (
        DiscordWebhookTransport,
        PagerDutyTransport,
        SlackWebhookTransport,
        SMSTransport,
        TelegramTransport,
    )

    transports = [
        SlackWebhookTransport(webhook_url="https://hooks.example.test/slack"),
        DiscordWebhookTransport(webhook_url="https://hooks.example.test/discord"),
        TelegramTransport(bot_token="tok", chat_id="123"),
        SMSTransport(account_sid="sid", auth_token="tok", from_number="+15550001", to_numbers=["+15550002"]),
        PagerDutyTransport(routing_key="rk"),
    ]

    async def _run() -> None:
        for transport in transports:
            session = _FakeSession(closed=False)
            transport._session = session
            assert hasattr(transport, "close"), f"{type(transport).__name__} missing close()"
            await transport.close()
            assert session.closed is True
            assert transport._session is None
            # Idempotent second close
            await transport.close()

    asyncio.run(_run())


def test_p2p_backend_recreates_closed_session(monkeypatch) -> None:
    import aiohttp

    from app.execution.backends import P2PBackend

    fresh = _FakeSession(closed=False)
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **_kw: fresh)

    backend = P2PBackend(leader_url="http://192.0.2.10:8770")
    backend._session = _FakeSession(closed=True)

    session = asyncio.run(backend._get_session())
    assert session is fresh
    assert backend._session is fresh
