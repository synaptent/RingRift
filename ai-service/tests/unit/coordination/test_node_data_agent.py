"""Focused tests for NodeDataAgent router subscriptions and cache eviction."""

import asyncio
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.node_data_agent import CacheEntry, NodeDataAgent, NodeDataAgentConfig


@pytest.fixture
def agent(tmp_path):
    """Create a node data agent without starting it."""
    config = NodeDataAgentConfig(
        cache_dir=tmp_path / "cache",
        auto_report_inventory=False,
    )
    return NodeDataAgent(config=config)


class TestNodeDataAgentEventSubscriptions:
    """Test router helper usage for agent subscription lifecycle."""

    @pytest.mark.asyncio
    async def test_subscribe_to_events_uses_router_helper(self, agent):
        """Subscription should go through unified router helpers."""
        with patch("app.coordination.event_router.subscribe") as mock_subscribe:
            await agent._subscribe_to_events()

        assert mock_subscribe.call_count == 2
        subscribed = [call.args[0] for call in mock_subscribe.call_args_list]
        assert "DATA_CATALOG_UPDATED" in subscribed
        assert "DATA_FETCH_REQUESTED" in subscribed

    @pytest.mark.asyncio
    async def test_unsubscribe_from_events_uses_router_helper(self, agent):
        """Unsubscription should go through unified router helpers."""
        with patch("app.coordination.event_router.unsubscribe") as mock_unsubscribe:
            await agent._unsubscribe_from_events()

        assert mock_unsubscribe.call_count == 2
        unsubscribed = [call.args[0] for call in mock_unsubscribe.call_args_list]
        assert "DATA_CATALOG_UPDATED" in unsubscribed
        assert "DATA_FETCH_REQUESTED" in unsubscribed


class TestNodeDataAgentCacheEviction:
    """Test LRU eviction lock safety and unlink failure handling."""

    @pytest.mark.asyncio
    async def test_evict_lru_does_not_deadlock_and_evicts_oldest_first(self, tmp_path):
        """_evict_lru_if_needed must not deadlock on self._cache_lock."""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        old_file = cache_dir / "old.npz"
        new_file = cache_dir / "new.npz"
        old_file.write_bytes(b"a" * 600)
        new_file.write_bytes(b"b" * 600)

        agent = NodeDataAgent(
            config=NodeDataAgentConfig(
                cache_dir=cache_dir,
                max_cache_size_gb=1000 / (1024 * 1024 * 1024),
                auto_report_inventory=False,
            )
        )
        agent._cache["old"] = CacheEntry(
            path=old_file,
            config_key="hex8_2p",
            data_type="npz",
            size_bytes=600,
            checksum="old",
            fetched_at=10.0,
            last_accessed=10.0,
            source="local",
        )
        agent._cache_index["hex8_2p:npz"] = "old"
        agent._cache["new"] = CacheEntry(
            path=new_file,
            config_key="square8_2p",
            data_type="npz",
            size_bytes=600,
            checksum="new",
            fetched_at=20.0,
            last_accessed=20.0,
            source="local",
        )
        agent._cache_index["square8_2p:npz"] = "new"

        await asyncio.wait_for(agent._evict_lru_if_needed(), timeout=1.0)

        assert "old" not in agent._cache
        assert not old_file.exists()
        assert "new" in agent._cache
        assert new_file.exists()
        assert agent._stats["bytes_evicted"] == 600

    @pytest.mark.asyncio
    async def test_evict_entry_logs_and_keeps_tracking_when_unlink_fails(
        self, tmp_path, caplog: pytest.LogCaptureFixture
    ):
        """A failed unlink must warn, keep the cache entry tracked, and let LRU evict the next file."""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        locked_file = cache_dir / "locked.npz"
        evictable_file = cache_dir / "evictable.npz"
        locked_file.write_bytes(b"a" * 600)
        evictable_file.write_bytes(b"b" * 600)

        agent = NodeDataAgent(
            config=NodeDataAgentConfig(
                cache_dir=cache_dir,
                max_cache_size_gb=1000 / (1024 * 1024 * 1024),
                auto_report_inventory=False,
            )
        )
        agent._cache["locked"] = CacheEntry(
            path=locked_file,
            config_key="hex8_2p",
            data_type="npz",
            size_bytes=600,
            checksum="locked",
            fetched_at=10.0,
            last_accessed=10.0,
            source="local",
        )
        agent._cache_index["hex8_2p:npz"] = "locked"
        agent._cache["evictable"] = CacheEntry(
            path=evictable_file,
            config_key="square8_2p",
            data_type="npz",
            size_bytes=600,
            checksum="evictable",
            fetched_at=20.0,
            last_accessed=20.0,
            source="local",
        )
        agent._cache_index["square8_2p:npz"] = "evictable"

        real_unlink = Path.unlink

        def flaky_unlink(self_path: Path, *args, **kwargs):
            if self_path == locked_file:
                raise PermissionError("file in use")
            return real_unlink(self_path, *args, **kwargs)

        with (
            caplog.at_level(logging.WARNING),
            patch.object(Path, "unlink", flaky_unlink),
        ):
            await asyncio.wait_for(agent._evict_lru_if_needed(), timeout=1.0)

        assert "locked" in agent._cache
        assert agent._cache_index["hex8_2p:npz"] == "locked"
        assert locked_file.exists()
        assert "evictable" not in agent._cache
        assert not evictable_file.exists()
        assert agent._stats["bytes_evicted"] == 600
        assert any("locked.npz" in record.message for record in caplog.records)
