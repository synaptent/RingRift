"""Authenticated message channel for gossip sync.

Gossip peers exchange JSON messages over TCP. Before this module, anyone who
could connect could read games from a node or push games into it.

Both sides now prove that they hold the cluster token before any message is
read, and every message is checked before it is parsed. The token itself is
never sent.

    client -> server   MAGIC, client nonce
    server -> client   MAGIC, server nonce
    client -> server   client proof
    server -> client   server proof
    either way         length (4 bytes), tag (32 bytes), JSON

Keys come from the token and both nonces, and differ per direction, so nothing
recorded from one connection is valid in another or can be sent back to its
sender. The tag covers a message counter, so messages cannot be repeated,
dropped or reordered within a connection either.

This authenticates but does not encrypt. Gossip runs over Tailscale, which does.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets
import struct
from typing import Any

MAGIC = b"RRGOSSIP2\n"
NONCE_BYTES = 32
TAG_BYTES = hashlib.sha256().digest_size
MAX_MESSAGE_BYTES = 256 * 1024 * 1024
HANDSHAKE_TIMEOUT = 10  # Seconds


class GossipAuthError(ConnectionError):
    """The other side does not hold the cluster token, or a message was altered."""


def _mac(key: bytes, *parts: bytes) -> bytes:
    return hmac.new(key, b"".join(parts), hashlib.sha256).digest()


class GossipChannel:
    """One authenticated gossip connection. Create it with connect() or accept()."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        send_key: bytes,
        recv_key: bytes,
    ):
        self._reader = reader
        self._writer = writer
        self._send_key = send_key
        self._recv_key = recv_key
        self._sent = 0
        self._received = 0

    @classmethod
    async def connect(
        cls, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: str
    ) -> GossipChannel:
        """Authenticate as the side that opened the connection."""
        return await asyncio.wait_for(
            cls._handshake(reader, writer, token, is_client=True), HANDSHAKE_TIMEOUT
        )

    @classmethod
    async def accept(
        cls, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: str
    ) -> GossipChannel:
        """Authenticate as the side that received the connection."""
        return await asyncio.wait_for(
            cls._handshake(reader, writer, token, is_client=False), HANDSHAKE_TIMEOUT
        )

    @classmethod
    async def _handshake(
        cls,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        token: str,
        *,
        is_client: bool,
    ) -> GossipChannel:
        if not token:
            raise GossipAuthError("no cluster auth token configured")

        own_nonce = secrets.token_bytes(NONCE_BYTES)
        writer.write(MAGIC + own_nonce)
        await writer.drain()

        if await reader.readexactly(len(MAGIC)) != MAGIC:
            raise GossipAuthError("peer does not use the authenticated gossip protocol")
        peer_nonce = await reader.readexactly(NONCE_BYTES)

        nonces = own_nonce + peer_nonce if is_client else peer_nonce + own_nonce
        client_key = _mac(token.encode(), b"ringrift-gossip client", nonces)
        server_key = _mac(token.encode(), b"ringrift-gossip server", nonces)
        send_key, recv_key = (
            (client_key, server_key) if is_client else (server_key, client_key)
        )

        # The server checks the client's proof before it sends its own, so a
        # stranger who connects gets nothing to test guesses of the token on.
        async def send_proof() -> None:
            writer.write(_mac(send_key, b"proof"))
            await writer.drain()

        if is_client:
            await send_proof()
        if not hmac.compare_digest(
            await reader.readexactly(TAG_BYTES), _mac(recv_key, b"proof")
        ):
            raise GossipAuthError("peer does not hold the cluster token")
        if not is_client:
            await send_proof()

        return cls(reader, writer, send_key, recv_key)

    async def send(self, message: dict[str, Any]) -> None:
        """Send one message."""
        data = json.dumps(message).encode()
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError(f"gossip message too large: {len(data)} bytes")
        tag = _mac(self._send_key, b"message", struct.pack(">Q", self._sent), data)
        self._sent += 1
        self._writer.write(struct.pack(">I", len(data)) + tag)
        self._writer.write(data)
        await self._writer.drain()

    async def recv(self) -> dict[str, Any]:
        """Receive one message. It is parsed only after its tag has been checked."""
        header = await asyncio.wait_for(
            self._reader.readexactly(4 + TAG_BYTES), timeout=30
        )
        length = struct.unpack(">I", header[:4])[0]
        if length > MAX_MESSAGE_BYTES:
            raise GossipAuthError(f"gossip message too large: {length} bytes")
        data = await asyncio.wait_for(self._reader.readexactly(length), timeout=60)
        expected = _mac(self._recv_key, b"message", struct.pack(">Q", self._received), data)
        if not hmac.compare_digest(header[4:], expected):
            raise GossipAuthError("gossip message failed authentication")
        self._received += 1
        return json.loads(data)
