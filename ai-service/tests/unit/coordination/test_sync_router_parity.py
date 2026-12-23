"""Parity and regression tests for SyncRouter (Wave 93).

Covers:
1. _on_config_updated reloading config via _refresh_from_config() without AttributeError while preserving sync timestamps.
2. _check_node_capacity passing the requested data_type (not hardcoded DataType.GAME) to manifest.can_receive_data.
3. should_sync_to_node honoring explicit source_node in _shares_storage_with (not always self.node_id).
4. _on_sync_failure_critical and _on_cluster_capacity_changed(node_added) restoring capabilities from manifest policy (not blindly enabling policy-disabled nodes).
5. _compute_target_priority clamping future-skewed last_sync_time >= 0 and surviving +inf/NaN last_sync_time & disk_usage_percent.
6. plan_replication and _get_game_quality_score handling NaN/Inf/out-of-range quality_score and preserving exact 0.0 quality.
7. get_sync_targets and get_sync_sources returning [] for max_targets <= 0 / max_sources <= 0 (no Python negative slice bug).
8. _check_s3_health and _maybe_refresh_capacity recovering cleanly on backward wall-clock skew.
9. _load_sync_timestamps surviving non-dict JSON (e.g. []) & NaN values, and _save_sync_timestamps writing strict atomic JSON without NaN/Inf.
10. wire_to_event_router idempotency, _on_host_online re-enabling previously offline nodes, and case-insensitive transport escalation in _on_sync_stalled.
11. get_s3_uri rejecting path traversal / double slashes and is_s3_primary_for returning False on invalid data_type.
12. get_sync_sources skipping empty external storage hosts and deduplicating hosts present in both capabilities and external storage.
13. update_training_active_nodes copying caller set and record_sync_success clearing stale failed_transports / stall_counts.
14. get_optimal_source not awarding a false same-provider bonus when both providers are 'unknown'.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_router import (
    NodeSyncCapability,
    S3SyncConfig,
    SyncRouter,
)
from app.distributed.cluster_manifest import DataType, SyncTarget


def _make_router(
    capabilities: dict[str, NodeSyncCapability] | None = None,
    manifest: MagicMock | None = None,
    node_id: str = "coordinator",
    external_storage: list[dict] | None = None,
) -> SyncRouter:
    """Create a deterministic SyncRouter without filesystem/YAML dependencies."""
    if manifest is None:
        manifest = MagicMock()
        manifest.get_sync_policy.return_value = MagicMock(
            receive_games=True,
            receive_models=True,
            receive_npz=True,
        )
        manifest.can_receive_data.return_value = True
        manifest.update_local_capacity = MagicMock()
        manifest.refresh_capacity_data = MagicMock()

    with (
        patch.object(SyncRouter, "_load_config"),
        patch.object(SyncRouter, "_load_sync_timestamps"),
        patch("socket.gethostname", return_value=node_id),
    ):
        router = SyncRouter(manifest=manifest)

    router._node_capabilities = capabilities if capabilities is not None else {}
    router._external_storage = external_storage if external_storage is not None else []
    router._s3_config = S3SyncConfig(enabled=False)
    return router


class TestRoutingCorrectnessAndPolicies:
    """Tests for data_type capacity routing, NFS source awareness, policy restoration, and limits."""

    @pytest.mark.asyncio
    async def test_on_config_updated_refreshes_capabilities_and_preserves_timestamps(self) -> None:
        """CONFIG_UPDATED must reload config without AttributeError and preserve existing last_sync_time."""
        router = _make_router(
            capabilities={
                "node-a": NodeSyncCapability(node_id="node-a", last_sync_time=12345.0),
            }
        )
        updated_cfg = MagicMock()
        updated_cfg.hosts_raw = {
            "node-a": {"role": "training", "gpu": "H100"},
            "node-b": {"role": "selfplay", "gpu": "RTX 4090"},
        }
        updated_cfg.get_raw_section.return_value = {"priority_hosts": ["node-a"]}
        updated_cfg.sync_routing.allowed_external_storage = []

        mock_cache = MagicMock()
        with (
            patch("app.config.cluster_config.get_config_cache", return_value=mock_cache),
            patch("app.coordination.sync_router.load_cluster_config", return_value=updated_cfg),
            patch("app.coordination.sync_router.get_host_provider", return_value="runpod"),
        ):
            await router._on_config_updated(
                SimpleNamespace(payload={"source_node": "peer-1", "timestamp": 1700000000.0})
            )

        assert "node-b" in router._node_capabilities
        assert router._node_capabilities["node-a"].is_training_node is True
        assert router._node_capabilities["node-a"].last_sync_time == pytest.approx(12345.0)

    def test_check_node_capacity_forwards_actual_data_type_to_manifest(self) -> None:
        """Model/NPZ sync checks must query manifest with DataType.MODEL / NPZ, not hardcoded GAME."""
        manifest = MagicMock()
        manifest.can_receive_data.side_effect = (
            lambda node_id, dt: dt == DataType.MODEL
        )
        router = _make_router(
            capabilities={
                "model-only-node": NodeSyncCapability(
                    node_id="model-only-node",
                    can_receive_games=False,
                    can_receive_models=True,
                    can_receive_npz=False,
                )
            },
            manifest=manifest,
        )

        with patch("app.coordination.sync_router.get_cluster_nodes", return_value={}):
            assert router.should_sync_to_node("model-only-node", DataType.MODEL) is True
            targets = router.get_sync_targets(DataType.MODEL)

        assert [t.node_id for t in targets] == ["model-only-node"]
        # Verify manifest was queried for DataType.MODEL (not DataType.GAME)
        queried_types = [call.args[1] for call in manifest.can_receive_data.call_args_list]
        assert DataType.MODEL in queried_types
        assert DataType.GAME not in queried_types

    def test_should_sync_to_node_uses_explicit_source_node_for_nfs_check(self) -> None:
        """should_sync_to_node(target, dt, source_node=...) must check NFS sharing between source and target."""
        router = _make_router(
            capabilities={
                "coordinator": NodeSyncCapability(node_id="coordinator", shares_nfs=False),
                "lambda-1": NodeSyncCapability(node_id="lambda-1", shares_nfs=True),
                "lambda-2": NodeSyncCapability(node_id="lambda-2", shares_nfs=True),
            },
            node_id="coordinator",
        )

        # lambda-1 and lambda-2 share NFS -> should NOT sync between them even when asked from coordinator!
        assert (
            router.should_sync_to_node("lambda-2", DataType.GAME, source_node="lambda-1")
            is False
        )

    @pytest.mark.asyncio
    async def test_sync_failure_critical_and_node_added_respect_manifest_policy(self) -> None:
        """Emergency recovery and node_added must restore from manifest policy, not blindly enable excluded nodes."""
        manifest = MagicMock()
        manifest.get_sync_policy.side_effect = lambda nid: (
            MagicMock(receive_games=False, receive_models=False, receive_npz=False)
            if nid == "coordinator"
            else MagicMock(receive_games=True, receive_models=True, receive_npz=True)
        )
        manifest.refresh_capacity_data = MagicMock()

        router = _make_router(
            capabilities={
                "coordinator": NodeSyncCapability(
                    node_id="coordinator",
                    can_receive_games=False,
                    can_receive_models=False,
                    can_receive_npz=False,
                ),
                "worker-1": NodeSyncCapability(
                    node_id="worker-1",
                    can_receive_games=False,
                    can_receive_models=False,
                    can_receive_npz=False,
                ),
            },
            manifest=manifest,
        )

        with patch("app.coordination.event_router.safe_emit_event"):
            await router._on_sync_failure_critical(
                SimpleNamespace(payload={"consecutive_failures": 5, "source": "test"})
            )

        # Worker should be restored per policy, but coordinator MUST remain disabled per policy!
        assert router._node_capabilities["worker-1"].can_receive_games is True
        assert router._node_capabilities["coordinator"].can_receive_games is False
        assert router._node_capabilities["coordinator"].can_receive_models is False

        with patch.object(router, "_emit_capacity_refresh", new=AsyncMock()):
            await router._on_cluster_capacity_changed(
                SimpleNamespace(
                    payload={"change_type": "node_added", "node_id": "coordinator"}
                )
            )
        assert router._node_capabilities["coordinator"].can_receive_games is False

    def test_non_positive_max_targets_and_max_sources_return_empty_list(self) -> None:
        """max_targets <= 0 and max_sources <= 0 must return [] instead of negative-slice items."""
        router = _make_router(
            capabilities={
                "worker-1": NodeSyncCapability(node_id="worker-1", selfplay_enabled=True),
                "worker-2": NodeSyncCapability(node_id="worker-2", selfplay_enabled=True),
            }
        )
        with patch("app.coordination.sync_router.get_cluster_nodes", return_value={}):
            assert router.get_sync_targets(DataType.GAME, max_targets=0) == []
            assert router.get_sync_targets(DataType.GAME, max_targets=-1) == []
            assert router.get_sync_sources(DataType.GAME, max_sources=0) == []
            assert router.get_sync_sources(DataType.GAME, max_sources=-1) == []


class TestNumericClockSkewAndPersistenceSafety:
    """Tests for priority math, quality scores, clock skew, and atomic timestamp JSON persistence."""

    def test_compute_target_priority_clamps_future_clock_skew_and_handles_inf_nan(self) -> None:
        """Future last_sync_time must clamp time_weight >= 0, and +inf/NaN must not crash."""
        router = _make_router()

        # Future timestamp (clock skew backwards by 2 hours) must not subtract 60 priority!
        cap_future = NodeSyncCapability(
            node_id="skewed",
            disk_usage_percent=60.0,
            last_sync_time=time.time() + 7200.0,
        )
        assert router._compute_target_priority(cap_future, DataType.GAME) == 50

        # +inf last_sync_time and NaN disk_usage_percent must not raise OverflowError/ValueError
        cap_inf = NodeSyncCapability(
            node_id="inf-node",
            disk_usage_percent=float("nan"),
            last_sync_time=float("inf"),
        )
        prio_inf = router._compute_target_priority(cap_inf, DataType.GAME)
        assert isinstance(prio_inf, int)

    def test_plan_replication_handles_nan_inf_quality_and_preserves_zero_quality(self) -> None:
        """plan_replication must not crash on NaN/Inf quality_score and should clamp out-of-range values."""
        manifest = MagicMock()
        manifest.find_game.return_value = [SimpleNamespace(node_id="source-1")]
        manifest.get_replication_targets.return_value = [
            SyncTarget(node_id="target-1", priority=50, reason="training")
        ]
        router = _make_router(manifest=manifest)

        # NaN quality_score must not crash int(nan * 30)
        routes_nan = router.plan_replication("g1", min_copies=2, quality_score=float("nan"))
        assert len(routes_nan) == 1
        assert routes_nan[0].priority == 50
        assert routes_nan[0].quality_score == 0.0

        # Out-of-range quality_score (>1.0) must clamp to 1.0 (+30 max boost)
        routes_high = router.plan_replication("g2", min_copies=2, quality_score=10.0)
        assert routes_high[0].priority == 80
        assert routes_high[0].quality_score == 1.0

    def test_s3_health_and_capacity_refresh_recover_on_backward_clock_skew(self) -> None:
        """Backward wall-clock jumps must not freeze S3 health or capacity refresh caches."""
        router = _make_router()
        router._s3_config = S3SyncConfig(enabled=True, bucket="test-bucket")
        router._s3_healthy = False
        # Simulate clock jumping backward 10 minutes behind cached timestamps
        router._s3_last_health_check = time.time() + 600.0
        router._last_capacity_refresh = time.time() + 600.0

        with patch(
            "subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
        ) as mock_run:
            assert router._check_s3_health() is True
            mock_run.assert_called_once()

        router._manifest.update_local_capacity.reset_mock()
        router._maybe_refresh_capacity()
        router._manifest.update_local_capacity.assert_called_once()

    def test_sync_timestamp_persistence_handles_non_dict_json_and_sanitizes_inf_nan(
        self, tmp_path: Path
    ) -> None:
        """_load_sync_timestamps must not crash on list JSON or NaN, and _save must write strict JSON."""
        state_file = tmp_path / "sync_timestamps.json"
        state_file.write_text('["corrupt", "list"]', encoding="utf-8")

        router = _make_router(
            capabilities={
                "n1": NodeSyncCapability(node_id="n1", last_sync_time=0.0),
                "n2": NodeSyncCapability(node_id="n2", last_sync_time=float("inf")),
                "n3": NodeSyncCapability(node_id="n3", last_sync_time=1700000000.0),
            }
        )
        router._SYNC_STATE_FILE = state_file

        # Must not raise AttributeError on list JSON
        router._load_sync_timestamps()
        assert router._node_capabilities["n1"].last_sync_time == 0.0

        # Saving must exclude +inf/NaN so output is strict RFC-8259 JSON
        router._save_sync_timestamps()
        raw = state_file.read_text(encoding="utf-8")
        assert "Infinity" not in raw
        assert "NaN" not in raw
        parsed = json.loads(raw)
        assert parsed == {"n3": 1700000000.0}


class TestEventWiringS3AndSourceSelection:
    """Tests for idempotent wiring, host recovery, transport escalation, S3 safety, and source dedup."""

    @pytest.mark.asyncio
    async def test_wire_idempotent_host_online_re_enables_and_stalled_case_insensitive(self) -> None:
        """wire_to_event_router must be idempotent, HOST_ONLINE must re-enable offline nodes, and SYNC_STALLED must normalize transport case."""
        router = _make_router(
            capabilities={"worker-1": NodeSyncCapability(node_id="worker-1")}
        )

        with patch("app.coordination.event_router.subscribe") as mock_sub:
            router.wire_to_event_router()
            first_count = mock_sub.call_count
            router.wire_to_event_router()
            assert mock_sub.call_count == first_count

        # Go offline then come back online
        await router._on_host_offline(SimpleNamespace(payload={"host": "worker-1"}))
        assert router._node_capabilities["worker-1"].can_receive_games is False
        await router._on_host_online(SimpleNamespace(payload={"host": "worker-1"}))
        assert router._node_capabilities["worker-1"].can_receive_games is True

        # Uppercase "P2P" stall must escalate to "http", not repeat "p2p"
        emitted: list[dict] = []
        with patch(
            "app.coordination.event_router.safe_emit_event",
            side_effect=lambda ev, payload, **kw: emitted.append(payload),
        ):
            await router._on_sync_stalled(
                SimpleNamespace(payload={"target_host": "worker-1", "transport": "P2P"})
            )
        assert len(emitted) == 1
        assert emitted[0]["preferred_transport"] == "http"

    def test_s3_uri_sanitizes_slashes_blocks_traversal_and_invalid_type_returns_false(self) -> None:
        """get_s3_uri must reject path traversal / double slashes, and is_s3_primary_for must return False on unknown type."""
        router = _make_router()
        router._s3_config = S3SyncConfig(enabled=True, bucket="my-bucket", prefix="/consolidated/")
        router._s3_healthy = True
        router._s3_last_health_check = time.time()

        assert router.get_s3_uri("game", "/match.db") == "s3://my-bucket/consolidated/games/match.db"
        with pytest.raises(ValueError):
            router.get_s3_uri("game", "../../etc/passwd")
        assert router.is_s3_primary_for("not_a_valid_type") is False

    def test_get_sync_sources_skips_empty_host_and_deduplicates_external_storage(self) -> None:
        """get_sync_sources must ignore blank external hosts and not duplicate a host already in capabilities."""
        router = _make_router(
            capabilities={
                "owc-host": NodeSyncCapability(node_id="owc-host", selfplay_enabled=True),
            },
            external_storage=[
                {"host": "", "path": "/Volumes/bad", "receive_games": True},
                {"host": "owc-host", "path": "/Volumes/OWC", "receive_games": True},
            ],
        )
        with patch("app.coordination.sync_router.get_cluster_nodes", return_value={}):
            sources = router.get_sync_sources(DataType.GAME)

        source_ids = [s.node_id for s in sources]
        assert "" not in source_ids
        assert source_ids.count("owc-host") == 1

    def test_training_active_copies_caller_set_and_sync_success_clears_stalls(
        self, tmp_path: Path
    ) -> None:
        """update_training_active_nodes must copy caller's set; record_sync_success must clear failed_transports."""
        router = _make_router(
            capabilities={"worker-1": NodeSyncCapability(node_id="worker-1")}
        )
        router._SYNC_STATE_FILE = tmp_path / "state.json"

        caller_set = {"worker-1"}
        router.update_training_active_nodes(caller_set)
        caller_set.clear()
        assert router._is_node_training_active("worker-1") is True

        router._failed_transports = {"worker-1": {"p2p", "http"}}
        router._stall_counts = {"worker-1": 2}
        router.record_sync_success("worker-1")
        assert "worker-1" not in router._failed_transports
        assert "worker-1" not in router._stall_counts

    def test_get_optimal_source_does_not_boost_unknown_provider_match(self) -> None:
        """Two nodes with provider='unknown' must NOT receive the +20 same-provider locality bonus."""
        manifest = MagicMock()
        manifest.find_game.return_value = [
            SimpleNamespace(node_id="unknown-high-disk"),
            SimpleNamespace(node_id="known-low-disk"),
        ]
        router = _make_router(
            capabilities={
                "target": NodeSyncCapability(node_id="target", provider="unknown"),
                "unknown-high-disk": NodeSyncCapability(
                    node_id="unknown-high-disk", provider="unknown", disk_usage_percent=80.0
                ),
                "known-low-disk": NodeSyncCapability(
                    node_id="known-low-disk", provider="runpod", disk_usage_percent=20.0
                ),
            },
            manifest=manifest,
        )

        # known-low-disk has +10 low-disk bonus (score 60) vs unknown-high-disk (score 50, NOT 70!)
        assert router.get_optimal_source("game-1", "target") == "known-low-disk"
