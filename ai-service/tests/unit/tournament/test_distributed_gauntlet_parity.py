"""Regression tests for app.tournament.distributed_gauntlet.

Covers:
- GauntletConfig validation, str path support, and strict config_key parsing
- run_gauntlet skipped path when env.gauntlet_enabled is False
- run_gauntlet DB status updates on no_work and failure (no zombie 'running' rows)
- _update_elo_from_results: accurate multi-game count, W/L/D tracking, COALESCE peak_rating,
  missing peak_rating column safety, pinned random_ai=400 Elo, and overflow/NULL safety
- Empty task list handling in _execute_tasks_local and _execute_tasks_distributed
- _run_game_sync heuristic AI config and 3p/4p third-party winner handling
- get_models_by_elo archived exclusion and missing-table resilience
- discover_and_register_models numeric last_update timestamp and missing model_dir safety
- _discover_workers Lambda GPU idle-first sorting and None peer-field resilience
- _execute_tasks_distributed returning partial results when one worker times out
- _parse_batch_response malformed payload and NaN sanitization
- _dispatch_and_wait catching hybrid transport errors to fall back to HTTP
"""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.tournament.distributed_gauntlet import (
    DistributedGameResult,
    DistributedNNGauntlet,
    GameTask,
    GauntletConfig,
)


def _create_elo_table(
    db_path: Path,
    *,
    with_peak_rating: bool = True,
    with_archived: bool = True,
) -> None:
    conn = sqlite3.connect(str(db_path))
    extra = []
    if with_peak_rating:
        extra.append("peak_rating REAL")
    if with_archived:
        extra.append("archived_at REAL")
    extra_sql = (", " + ", ".join(extra)) if extra else ""
    conn.execute(
        f"""
        CREATE TABLE elo_ratings (
            participant_id TEXT NOT NULL,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            rating REAL DEFAULT 1500.0,
            games_played INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0,
            losses INTEGER DEFAULT 0,
            draws INTEGER DEFAULT 0,
            rating_deviation REAL DEFAULT 350.0,
            last_update REAL
            {extra_sql},
            PRIMARY KEY (participant_id, board_type, num_players)
        )
        """
    )
    conn.commit()
    conn.close()


class TestDistributedGauntletParity:
    """Parity and correctness regressions for app.tournament.distributed_gauntlet."""

    def test_gauntlet_config_and_init_validate_bounds_and_config_keys(
        self, tmp_path: Path
    ) -> None:
        """GauntletConfig validates positive bounds; init accepts str paths; bad config_key raises."""
        with pytest.raises(ValueError, match="games_per_matchup"):
            GauntletConfig(games_per_matchup=0)
        with pytest.raises(ValueError, match="parallel_games"):
            GauntletConfig(parallel_games=0)
        with pytest.raises(ValueError, match="timeout_seconds"):
            GauntletConfig(timeout_seconds=-5)
        with pytest.raises(ValueError, match="min_games_for_rating"):
            GauntletConfig(min_games_for_rating=-1)

        g = DistributedNNGauntlet(str(tmp_path / "elo.db"), str(tmp_path / "models"))  # type: ignore[arg-type]
        assert isinstance(g.elo_db_path, Path)
        assert isinstance(g.model_dir, Path)

        for bad_key in ("square8", "square8_0p", "../evil_2p"):
            with pytest.raises(ValueError, match="config_key"):
                g.get_models_by_elo(bad_key)

    @pytest.mark.asyncio
    async def test_run_gauntlet_skipped_when_disabled_returns_valid_result(
        self, tmp_path: Path
    ) -> None:
        """When env.gauntlet_enabled is False, run_gauntlet must return GauntletResult(status='skipped')."""
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models")
        fake_env = SimpleNamespace(gauntlet_enabled=False)
        with patch("app.config.env.env", fake_env):
            res = await g.run_gauntlet("square8_2p")

        assert res.status == "skipped"
        assert res.config_key == "square8_2p"
        assert isinstance(res.run_id, str)
        assert res.started_at > 0

    @pytest.mark.asyncio
    async def test_run_gauntlet_marks_db_no_work_and_failed_on_error(
        self, tmp_path: Path
    ) -> None:
        """run_gauntlet must update gauntlet_runs status on no_work and on execution failure."""
        db_path = tmp_path / "elo.db"
        _create_elo_table(db_path)
        g = DistributedNNGauntlet(db_path, tmp_path / "models")
        fake_env = SimpleNamespace(gauntlet_enabled=True)

        with patch("app.config.env.env", fake_env):
            res_no_work = await g.run_gauntlet("square8_2p")
        assert res_no_work.status == "no_work"

        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT status, completed_at FROM gauntlet_runs WHERE run_id = ?",
            (res_no_work.run_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == "no_work"
        assert row[1] is not None

        # Insert an unrated model and force execution failure
        conn.execute(
            "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
            "VALUES ('m_fail', 'square8', 2, 1500.0, 0)"
        )
        conn.commit()
        conn.close()

        with (
            patch("app.config.env.env", fake_env),
            patch.object(g, "_execute_tasks_local", side_effect=RuntimeError("exec boom")),
            pytest.raises(RuntimeError, match="exec boom"),
        ):
            await g.run_gauntlet("square8_2p")

        conn = sqlite3.connect(str(db_path))
        failed_rows = conn.execute(
            "SELECT status FROM gauntlet_runs WHERE status = 'failed'"
        ).fetchall()
        running_rows = conn.execute(
            "SELECT status FROM gauntlet_runs WHERE status = 'running'"
        ).fetchall()
        conn.close()
        assert len(failed_rows) == 1
        assert len(running_rows) == 0

    @pytest.mark.asyncio
    async def test_update_elo_counts_all_games_updates_peak_and_uses_pinned_random_elo(
        self, tmp_path: Path
    ) -> None:
        """_update_elo_from_results counts every game, handles NULL/missing peak_rating, pins random=400."""
        db_path = tmp_path / "elo.db"
        _create_elo_table(db_path, with_peak_rating=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "INSERT INTO elo_ratings "
            "(participant_id, board_type, num_players, rating, games_played, wins, losses, draws, peak_rating) "
            "VALUES ('cand_m', 'square8', 2, 1500.0, 0, 0, 0, 0, NULL)"
        )
        conn.commit()
        conn.close()

        g = DistributedNNGauntlet(db_path, tmp_path / "models")
        # 6 games vs random_ai: 3 wins, 2 losses, 1 draw
        # Against pinned random_ai=400, a 1500 model is expected to score ~0.998 -> scoring 3.5/6 MUST lose Elo!
        results = [
            DistributedGameResult("t1", "cand_m", "random_ai", True, False, False, 40, 1.0),
            DistributedGameResult("t2", "cand_m", "random_ai", True, False, False, 40, 1.0),
            DistributedGameResult("t3", "cand_m", "random_ai", True, False, False, 40, 1.0),
            DistributedGameResult("t4", "cand_m", "random_ai", False, True, False, 40, 1.0),
            DistributedGameResult("t5", "cand_m", "random_ai", False, True, False, 40, 1.0),
            DistributedGameResult("t6", "cand_m", "random_ai", False, False, True, 40, 1.0),
        ]
        await g._update_elo_from_results("square8_2p", results)

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT rating, games_played, wins, losses, draws, peak_rating "
            "FROM elo_ratings WHERE participant_id = 'cand_m'"
        ).fetchone()
        conn.close()

        assert row["games_played"] == 6
        assert row["wins"] == 3
        assert row["losses"] == 2
        assert row["draws"] == 1
        assert row["rating"] < 1500.0
        assert row["peak_rating"] is not None

        # Also verify DB WITHOUT peak_rating column still persists Elo updates cleanly
        db_no_peak = tmp_path / "elo_no_peak.db"
        _create_elo_table(db_no_peak, with_peak_rating=False)
        conn2 = sqlite3.connect(str(db_no_peak))
        conn2.execute(
            "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
            "VALUES ('cand_np', 'square8', 2, 1500.0, 0)"
        )
        conn2.commit()
        conn2.close()
        g2 = DistributedNNGauntlet(db_no_peak, tmp_path / "models")
        await g2._update_elo_from_results(
            "square8_2p",
            [DistributedGameResult("t1", "cand_np", "strong_base", True, False, False, 30, 1.0)],
        )
        assert g2.get_models_by_elo("square8_2p")[0][1] > 1500.0

    @pytest.mark.asyncio
    async def test_update_elo_handles_extreme_rating_gaps_and_null_ratings(
        self, tmp_path: Path
    ) -> None:
        """Extreme rating diffs and NULL ratings must not raise OverflowError or TypeError."""
        db_path = tmp_path / "elo.db"
        _create_elo_table(db_path)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) "
            "VALUES ('m_low', 'square8', 2, 0.0, 5), ('m_huge', 'square8', 2, 200000.0, 5), "
            "('m_null', 'square8', 2, NULL, NULL)"
        )
        conn.commit()
        conn.close()

        g = DistributedNNGauntlet(db_path, tmp_path / "models")
        await g._update_elo_from_results(
            "square8_2p",
            [
                DistributedGameResult("t1", "m_low", "m_huge", True, False, False, 30, 1.0),
                DistributedGameResult("t2", "m_null", "m_low", True, False, False, 30, 1.0),
            ],
        )
        models = dict(g.get_models_by_elo("square8_2p"))
        assert models["m_low"] > 0.0
        assert math.isfinite(models["m_null"])

    @pytest.mark.asyncio
    async def test_execute_tasks_empty_list_does_not_crash(self, tmp_path: Path) -> None:
        """Empty task lists must return [] cleanly without ThreadPoolExecutor(max_workers=0) crash."""
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models")
        assert await g._execute_tasks_local([], "square8_2p") == []
        assert await g._execute_tasks_distributed([], [{"node_id": "w1", "host": "h", "port": 8770}], "square8_2p") == []

    def test_run_game_sync_uses_heuristic_ai_and_handles_3p_third_player_win(
        self, tmp_path: Path
    ) -> None:
        """_run_game_sync configures heuristic baseline as ai_type='heuristic' and treats seat-3 win as draw."""
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models")
        task = GameTask("t1", "cand_m", "heuristic", "square8_3p", 0)
        captured_configs: list[dict] = []

        class _FakeExecutor:
            def __init__(self, board_type: str, num_players: int) -> None:
                self.board_type = board_type
                self.num_players = num_players

            def run_game(self, player_configs: list[dict], max_moves: int) -> SimpleNamespace:
                captured_configs.extend(player_configs)
                # Seat 3 (extra random player) wins
                return SimpleNamespace(
                    winner=3,
                    outcome=SimpleNamespace(value="completed"),
                    move_count=42,
                )

        with patch("app.execution.game_executor.GameExecutor", _FakeExecutor):
            res = g._run_game_sync(task, "square8", 3, 600)

        assert captured_configs[1]["ai_type"] == "heuristic"
        assert res.model_won is False
        assert res.baseline_won is False
        assert res.draw is True

    def test_get_models_by_elo_excludes_archived_and_handles_missing_table(
        self, tmp_path: Path
    ) -> None:
        """get_models_by_elo excludes archived rows and returns [] when elo_ratings table is missing."""
        empty_db = tmp_path / "empty.db"
        sqlite3.connect(str(empty_db)).close()
        g_empty = DistributedNNGauntlet(empty_db, tmp_path / "models")
        assert g_empty.get_models_by_elo("square8_2p") == []
        assert g_empty.get_unrated_models("square8_2p") == []

        db_path = tmp_path / "elo.db"
        _create_elo_table(db_path, with_archived=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played, archived_at) "
            "VALUES ('archived_top', 'square8', 2, 2200.0, 50, 1700000000.0), "
            "('active_model', 'square8', 2, 1600.0, 50, NULL)"
        )
        conn.commit()
        conn.close()

        g = DistributedNNGauntlet(db_path, tmp_path / "models")
        models = g.get_models_by_elo("square8_2p")
        assert [m[0] for m in models] == ["active_model"]
        assert "archived_top" not in g.select_baselines("square8_2p")

    def test_discover_and_register_models_uses_numeric_timestamp_and_handles_missing_dir(
        self, tmp_path: Path
    ) -> None:
        """discover_and_register_models writes numeric Unix timestamp last_update and handles missing dir."""
        db_path = tmp_path / "elo.db"
        _create_elo_table(db_path)

        # Missing model_dir returns 0 cleanly
        g_missing = DistributedNNGauntlet(db_path, tmp_path / "does_not_exist")
        assert g_missing.discover_and_register_models("square8_2p") == 0

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        (model_dir / "sq8_2p_new_m.pth").touch()
        g = DistributedNNGauntlet(db_path, model_dir)
        count = g.discover_and_register_models("square8_2p")
        assert count == 1

        conn = sqlite3.connect(str(db_path))
        last_update = conn.execute(
            "SELECT last_update FROM elo_ratings WHERE participant_id = 'sq8_2p_new_m'"
        ).fetchone()[0]
        conn.close()
        assert isinstance(last_update, (int, float))

    @pytest.mark.asyncio
    async def test_discover_workers_prioritizes_idle_lambda_and_handles_none_fields(
        self, tmp_path: Path
    ) -> None:
        """Idle Lambda GPU nodes must rank ahead of busy ones; None peer fields must not crash discovery."""
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models")
        now = time.time()
        payload = {
            "peers": [
                {"node_id": "bad-peer", "host": "1.1.1.1", "last_seen": None},
                {
                    "node_id": "lambda-busy",
                    "host": "10.0.0.1",
                    "port": 8770,
                    "last_seen": now,
                    "has_gpu": True,
                    "selfplay_jobs": 5,
                    "training_jobs": 2,
                },
                {
                    "node_id": "lambda-idle",
                    "host": "10.0.0.2",
                    "port": 8770,
                    "last_seen": now,
                    "has_gpu": True,
                    "selfplay_jobs": None,
                    "training_jobs": 0,
                },
            ]
        }

        class _FakeResp:
            status = 200

            async def json(self) -> dict:
                return payload

            async def __aenter__(self) -> _FakeResp:
                return self

            async def __aexit__(self, *_args: object) -> None:
                return None

        class _FakeSession:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def get(self, _url: str) -> _FakeResp:
                return _FakeResp()

            async def __aenter__(self) -> _FakeSession:
                return self

            async def __aexit__(self, *_args: object) -> None:
                return None

        with (
            patch("aiohttp.ClientSession", _FakeSession),
            patch("app.tournament.distributed_gauntlet.get_host_provider", return_value="lambda"),
        ):
            workers = await g._discover_workers("http://127.0.0.1:8770/")

        assert [w["node_id"] for w in workers] == ["lambda-idle", "lambda-busy"]

    @pytest.mark.asyncio
    async def test_execute_tasks_distributed_returns_partial_results_on_timeout(
        self, tmp_path: Path
    ) -> None:
        """When one worker hangs past max_distributed_wait, already-completed worker results are preserved."""
        cfg = GauntletConfig(max_distributed_wait=1)
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models", config=cfg)
        g.config.max_distributed_wait = 0.05  # type: ignore[assignment]

        workers = [
            {"node_id": "fast-w", "host": "10.0.0.1", "port": 8770},
            {"node_id": "slow-w", "host": "10.0.0.2", "port": 8770},
        ]
        tasks = [
            GameTask("t1", "m1", "random_ai", "square8_2p", 0),
            GameTask("t2", "m1", "random_ai", "square8_2p", 1),
        ]

        async def _fake_dispatch(
            worker: dict, batch: list[GameTask], _cfg_key: str
        ) -> list[DistributedGameResult]:
            if worker["node_id"] == "slow-w":
                await asyncio.sleep(5.0)
                return []
            return [
                DistributedGameResult(
                    batch[0].task_id, "m1", "random_ai", True, False, False, 20, 0.5
                )
            ]

        with patch.object(g, "_dispatch_and_wait", side_effect=_fake_dispatch):
            results = await g._execute_tasks_distributed(tasks, workers, "square8_2p")

        assert len(results) == 1
        assert results[0].task_id == "t1"

    def test_parse_batch_response_handles_malformed_payloads_and_nan_duration(
        self, tmp_path: Path
    ) -> None:
        """_parse_batch_response must handle non-dict payloads, None results, and NaN duration_sec."""
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models")
        assert g._parse_batch_response(None) == []  # type: ignore[arg-type]
        assert g._parse_batch_response({"results": None}) == []

        parsed = g._parse_batch_response(
            {
                "results": [
                    {
                        "task_id": "t1",
                        "model_id": "m1",
                        "baseline_id": "random_ai",
                        "model_won": True,
                        "game_length": -5,
                        "duration_sec": float("nan"),
                    }
                ]
            }
        )
        assert len(parsed) == 1
        assert parsed[0].game_length == 0
        assert parsed[0].duration_sec == 0.0

    def test_init_gauntlet_tables_creates_missing_parent_dir(self, tmp_path: Path) -> None:
        """_init_gauntlet_tables must create missing elo_db_path parent directories cleanly."""
        nested_db = tmp_path / "a" / "b" / "elo.db"
        g = DistributedNNGauntlet(nested_db, tmp_path / "models")
        g._init_gauntlet_tables()
        assert nested_db.exists()

    @pytest.mark.asyncio
    async def test_dispatch_and_wait_falls_back_to_http_when_hybrid_transport_raises(
        self, tmp_path: Path
    ) -> None:
        """Hybrid transport exceptions must be caught so _dispatch_and_wait falls back to HTTP."""
        g = DistributedNNGauntlet(tmp_path / "elo.db", tmp_path / "models")
        worker = {"node_id": "w1", "host": "10.0.0.1", "port": 8770}
        tasks = [GameTask("t1", "m1", "random_ai", "square8_2p", 0)]

        fake_transport = MagicMock()
        fake_transport.send_request = AsyncMock(side_effect=RuntimeError("transport down"))

        class _FakePostResp:
            status = 200

            async def json(self) -> dict:
                return {
                    "results": [
                        {
                            "task_id": "t1",
                            "model_id": "m1",
                            "baseline_id": "random_ai",
                            "model_won": True,
                            "baseline_won": False,
                            "draw": False,
                            "game_length": 35,
                            "duration_sec": 1.2,
                        }
                    ]
                }

            async def __aenter__(self) -> _FakePostResp:
                return self

            async def __aexit__(self, *_args: object) -> None:
                return None

        class _FakeSession:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def post(self, _url: str, json: dict) -> _FakePostResp:
                return _FakePostResp()

            async def __aenter__(self) -> _FakeSession:
                return self

            async def __aexit__(self, *_args: object) -> None:
                return None

        with (
            patch("app.tournament.distributed_gauntlet.HAS_HYBRID_TRANSPORT", True),
            patch(
                "app.tournament.distributed_gauntlet.get_hybrid_transport",
                return_value=fake_transport,
            ),
            patch("aiohttp.ClientSession", _FakeSession),
        ):
            results = await g._dispatch_and_wait(worker, tasks, "square8_2p")

        assert len(results) == 1
        assert results[0].model_won is True
