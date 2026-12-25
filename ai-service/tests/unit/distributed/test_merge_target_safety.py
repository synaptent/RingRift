"""Tests that damaged or empty-beside-WAL merge targets are refused across all Item 3 writers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination import canonical_schema
from app.distributed.gossip_sync import GossipSyncDaemon
from app.distributed.unified_data_sync import (
    DataManifest,
    SyncConfig,
    UnifiedDataSyncService,
)
from scripts.p2p.managers.data_pipeline_manager import (
    DataPipelineConfig,
    DataPipelineManager,
    RefusedFiles,
)
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)


def _sample_gossip_game(game_id: str) -> dict[str, str]:
    moves = json.dumps([{"type": "place_ring", "to": {"x": i, "y": 0}} for i in range(6)])
    return {
        "game_id": game_id,
        "board_type": "hex8",
        "num_players": "2",
        "moves_json": moves,
    }


def _make_source_game_db(path: Path, game_id: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    moves = json.dumps([{"type": "place_ring", "to": {"x": i, "y": 0}} for i in range(6)])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                moves_json TEXT,
                winner INTEGER,
                final_scores TEXT,
                timestamp REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES (?, 'hex8', 2, ?, 1, '{}', 1.0)",
            (game_id, moves),
        )
        conn.commit()
    return path


def _make_valid_jsonl(path: Path, game_id: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "game_id": game_id,
        "board_type": "hex8",
        "num_players": 2,
        "winner": 1,
        "move_count": 12,
        "status": "completed",
        "moves": [{"type": "place_ring", "to": {"x": i, "y": 0}} for i in range(12)],
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


class TestGossipSyncMergeTargetSafety:
    """gossip_sync._store_games refuses damaged or empty-beside-WAL gossip_received.db."""

    def test_damaged_gossip_db_leaves_games_unknown_and_checks_once_per_version(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        data_dir = tmp_path / "gossip"
        data_dir.mkdir()
        gossip_db = data_dir / "gossip_received.db"
        gossip_db.write_bytes(b"corrupted gossip db bytes")

        daemon = GossipSyncDaemon(node_id="node-1", data_dir=data_dir, peers_config={})

        with caplog.at_level("ERROR", logger="app.distributed.gossip_sync"):
            assert daemon._store_games([_sample_gossip_game("g1")]) == 0
            assert daemon._store_games([_sample_gossip_game("g2")]) == 0

        assert "g1" not in daemon.state.known_game_ids
        assert "g2" not in daemon.state.known_game_ids
        assert gossip_db.read_bytes() == b"corrupted gossip db bytes"
        assert any("must be looked at" in r.message for r in caplog.records)

        # Replacing the damaged DB with an empty/fresh file changes import_version -> now works
        gossip_db.unlink()
        assert daemon._store_games([_sample_gossip_game("g1")]) == 1
        assert "g1" in daemon.state.known_game_ids

        # Second message on the healthy DB version does not re-run PRAGMA integrity_check
        with patch.object(
            canonical_schema, "refuse_damaged", wraps=canonical_schema.refuse_damaged
        ) as healthy_spy:
            assert daemon._store_games([_sample_gossip_game("g2")]) == 1
            assert healthy_spy.call_count == 0
        assert "g2" in daemon.state.known_game_ids

    def test_empty_gossip_db_beside_wal_is_not_opened(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "gossip_wal"
        data_dir.mkdir()
        gossip_db = data_dir / "gossip_received.db"
        gossip_db.write_bytes(b"")
        wal = data_dir / "gossip_received.db-wal"
        wal.write_bytes(b"uncheckpointed-gossip-wal")

        daemon = GossipSyncDaemon(node_id="node-1", data_dir=data_dir, peers_config={})
        with patch("app.distributed.gossip_sync.sqlite3.connect") as mock_connect:
            assert daemon._store_games([_sample_gossip_game("g1")]) == 0
        mock_connect.assert_not_called()
        assert wal.read_bytes() == b"uncheckpointed-gossip-wal"
        assert "g1" not in daemon.state.known_game_ids

    def test_empty_gossip_db_without_wal_is_created_fresh(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "gossip_empty"
        data_dir.mkdir()
        (data_dir / "gossip_received.db").write_bytes(b"")

        daemon = GossipSyncDaemon(node_id="node-1", data_dir=data_dir, peers_config={})
        assert daemon._store_games([_sample_gossip_game("g1")]) == 1
        assert "g1" in daemon.state.known_game_ids


class TestUnifiedDataSyncAggregatedTargetSafety:
    """unified_data_sync._merge_into_aggregated refuses damaged or empty-beside-WAL target."""

    @pytest.mark.asyncio
    async def test_damaged_aggregated_db_is_left_alone_and_source_not_marked_synced(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import app.distributed.unified_data_sync as uds

        monkeypatch.setattr(uds, "AI_SERVICE_ROOT", tmp_path)
        agg_db = tmp_path / "data" / "games" / "jsonl_aggregated.db"
        agg_db.parent.mkdir(parents=True)
        agg_db.write_bytes(b"corrupt aggregated database")

        source_db = _make_source_game_db(tmp_path / "source" / "node1.db", "g1")
        manifest = DataManifest(tmp_path / "data" / "manifest.db")
        service = UnifiedDataSyncService(
            config=SyncConfig(aggregator_db="data/games/jsonl_aggregated.db"),
            hosts={},
            manifest=manifest,
        )

        with caplog.at_level("ERROR", logger="app.distributed.unified_data_sync"):
            merged = await service._merge_into_aggregated(source_db, "node-1")

        assert merged == 0
        assert agg_db.read_bytes() == b"corrupt aggregated database"
        assert not manifest.is_game_synced("g1")
        assert any("must be looked at" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_empty_aggregated_db_beside_wal_is_not_opened(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import app.distributed.unified_data_sync as uds

        monkeypatch.setattr(uds, "AI_SERVICE_ROOT", tmp_path)
        agg_db = tmp_path / "data" / "games" / "jsonl_aggregated.db"
        agg_db.parent.mkdir(parents=True)
        agg_db.write_bytes(b"")
        wal = agg_db.with_name(agg_db.name + "-wal")
        wal.write_bytes(b"wal-games")

        source_db = _make_source_game_db(tmp_path / "source" / "node1.db", "g1")
        manifest = DataManifest(tmp_path / "data" / "manifest.db")
        service = UnifiedDataSyncService(
            config=SyncConfig(aggregator_db="data/games/jsonl_aggregated.db"),
            hosts={},
            manifest=manifest,
        )

        with patch("app.distributed.unified_data_sync.sqlite3.connect") as mock_connect:
            merged = await service._merge_into_aggregated(source_db, "node-1")

        mock_connect.assert_not_called()
        assert merged == 0
        assert wal.read_bytes() == b"wal-games"
        assert not manifest.is_game_synced("g1")

    @pytest.mark.asyncio
    async def test_missing_or_bare_empty_aggregated_db_is_created_and_merged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import app.distributed.unified_data_sync as uds

        monkeypatch.setattr(uds, "AI_SERVICE_ROOT", tmp_path)
        source_db = _make_source_game_db(tmp_path / "source" / "node1.db", "g1")
        manifest = DataManifest(tmp_path / "data" / "manifest.db")
        service = UnifiedDataSyncService(
            config=SyncConfig(aggregator_db="data/games/jsonl_aggregated.db"),
            hosts={},
            manifest=manifest,
        )

        assert await service._merge_into_aggregated(source_db, "node-1") == 1
        agg_db = tmp_path / "data" / "games" / "jsonl_aggregated.db"
        with closing(sqlite3.connect(agg_db)) as conn:
            assert conn.execute("SELECT game_id FROM games").fetchall() == [("g1",)]


class TestDataPipelineManagerMergeTargetSafety:
    """data_pipeline_manager._convert_board_type_to_db refuses damaged or empty-beside-WAL DBs."""

    def test_damaged_target_leaves_jsonl_and_unmarked_and_other_board_still_converts(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        games_dir.mkdir(parents=True)
        bad_db = games_dir / "jsonl_converted_hexagonal_2p.db"
        bad_db.write_bytes(b"damaged target db")

        hex_jsonl = _make_valid_jsonl(tmp_path / "data" / "selfplay" / "hex_2p.jsonl", "hex-g1")
        sq8_jsonl = _make_valid_jsonl(tmp_path / "data" / "selfplay" / "sq8_2p.jsonl", "sq8-g1")
        hex_before = hex_jsonl.read_bytes()

        manager = DataPipelineManager(config=DataPipelineConfig())
        refused = RefusedFiles(tmp_path / "data" / ".jsonl_refused")

        with caplog.at_level("ERROR", logger="scripts.p2p.managers.data_pipeline_manager"):
            added_bad, converted_bad = manager._convert_board_type_to_db(
                "hexagonal_2p",
                [(hex_jsonl, "selfplay/hex_2p.jsonl")],
                games_dir,
                chunk_size=100,
                refused=refused,
            )
            added_ok, converted_ok = manager._convert_board_type_to_db(
                "square8_2p",
                [(sq8_jsonl, "selfplay/sq8_2p.jsonl")],
                games_dir,
                chunk_size=100,
                refused=refused,
            )

        assert added_bad == 0
        assert converted_bad == []
        assert bad_db.read_bytes() == b"damaged target db"
        assert hex_jsonl.exists() and hex_jsonl.read_bytes() == hex_before
        assert any("must be looked at" in r.message for r in caplog.records)

        # Other board type still converts cleanly
        assert added_ok == 1
        assert converted_ok == ["selfplay/sq8_2p.jsonl"]
        ok_db = games_dir / "jsonl_converted_square8_2p.db"
        with closing(sqlite3.connect(ok_db)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (1,)

    def test_empty_target_beside_wal_is_not_opened(self, tmp_path: Path) -> None:
        games_dir = tmp_path / "data" / "games"
        games_dir.mkdir(parents=True)
        empty_db = games_dir / "jsonl_converted_square8_2p.db"
        empty_db.write_bytes(b"")
        wal = empty_db.with_name(empty_db.name + "-wal")
        wal.write_bytes(b"unsaved-pipeline-wal")

        sq8_jsonl = _make_valid_jsonl(tmp_path / "data" / "selfplay" / "sq8_2p.jsonl", "sq8-g1")
        manager = DataPipelineManager(config=DataPipelineConfig())
        refused = RefusedFiles(tmp_path / "data" / ".jsonl_refused")

        with patch("scripts.p2p.managers.data_pipeline_manager.p2p_db_connection") as mock_conn:
            added, converted = manager._convert_board_type_to_db(
                "square8_2p",
                [(sq8_jsonl, "selfplay/sq8_2p.jsonl")],
                games_dir,
                chunk_size=100,
                refused=refused,
            )

        mock_conn.assert_not_called()
        assert added == 0
        assert converted == []
        assert wal.read_bytes() == b"unsaved-pipeline-wal"
        assert sq8_jsonl.exists()
