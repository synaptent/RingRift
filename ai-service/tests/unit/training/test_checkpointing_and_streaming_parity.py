"""Regression tests for checkpointing.py and streaming_pipeline.py parity/integrity fixes."""

from __future__ import annotations

import asyncio
import json
import signal
import sqlite3
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.training.checkpointing import (
        AsyncCheckpointer,
        GracefulShutdownHandler,
        load_checkpoint,
        load_weights_only,
        save_checkpoint,
    )

from app.training.streaming_pipeline import (
    CircularBuffer,
    DatabasePoller,
    GameSample,
    MultiDBStreamingPipeline,
    StreamingConfig,
    StreamingDataPipeline,
    extract_samples_from_game,
)
from app.training.training_enhancements import EarlyStopping


class _SimpleMLP(nn.Module):
    """Minimal non-conv MLP (like NNUE/linear models) for checkpoint tests."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.fc2 = nn.Linear(6, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class TestCheckpointingParityFixes:
    """Tests covering live bugs in app/training/checkpointing.py."""

    @patch("app.training.checkpointing.check_disk_space", return_value=True)
    def test_save_and_load_checkpoint_early_stopping_non_pth_suffix(
        self, _mock_disk, tmp_path: Path
    ) -> None:
        """Non-.pth checkpoint path with early_stopping.best_state must NOT overwrite checkpoint."""
        model = _SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        es = EarlyStopping(patience=5)
        es.best_loss = 0.25
        es.counter = 2
        es.best_state = {k: v.clone() for k, v in model.state_dict().items()}

        ckpt_path = tmp_path / "model.pt"
        save_checkpoint(
            model,
            opt,
            epoch=4,
            loss=0.3,
            path=str(ckpt_path),
            early_stopping=es,
            use_versioning=True,
        )

        # Checkpoint file itself must still contain the model checkpoint, not early stopping dict
        reloaded_model = _SimpleMLP()
        reloaded_opt = torch.optim.SGD(reloaded_model.parameters(), lr=0.01)
        reloaded_es = EarlyStopping(patience=5)
        epoch, loss = load_checkpoint(
            str(ckpt_path),
            reloaded_model,
            reloaded_opt,
            early_stopping=reloaded_es,
        )
        assert epoch == 4
        assert loss == pytest.approx(0.3)
        assert reloaded_es.best_loss == pytest.approx(0.25)
        assert reloaded_es.counter == 2
        assert reloaded_es.best_state is not None

    @patch("app.training.checkpointing.check_disk_space", return_value=True)
    def test_save_and_load_checkpoint_pth_in_parent_dir_early_stopping(
        self, _mock_disk, tmp_path: Path
    ) -> None:
        """A '.pth' substring in a parent directory must not corrupt early stopping file paths."""
        nested_dir = tmp_path / "run.pth.artifacts"
        nested_dir.mkdir(parents=True)
        ckpt_path = nested_dir / "checkpoint.pth"

        model = _SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        es = EarlyStopping(patience=5)
        es.best_loss = 0.42
        es.counter = 1
        es.best_state = {k: v.clone() for k, v in model.state_dict().items()}

        save_checkpoint(
            model,
            opt,
            epoch=2,
            loss=0.5,
            path=str(ckpt_path),
            early_stopping=es,
            use_versioning=True,
        )

        expected_es_path = nested_dir / "checkpoint_early_stopping.pth"
        assert expected_es_path.exists()

        reloaded_es = EarlyStopping(patience=5)
        load_checkpoint(str(ckpt_path), _SimpleMLP(), early_stopping=reloaded_es)
        assert reloaded_es.best_loss == pytest.approx(0.42)
        assert reloaded_es.counter == 1
        assert reloaded_es.best_state is not None

    @patch("app.training.checkpointing.check_disk_space", return_value=True)
    def test_load_checkpoint_versioned_restores_early_stopping_without_best_state(
        self, _mock_disk, tmp_path: Path
    ) -> None:
        """Versioned checkpoints must restore early_stopping best_loss/counter even when best_state is None."""
        model = _SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        es = EarlyStopping(patience=5)
        es.best_loss = 0.35
        es.counter = 3
        es.best_state = None

        ckpt_path = tmp_path / "versioned_no_best_state.pth"
        save_checkpoint(
            model,
            opt,
            epoch=7,
            loss=0.40,
            path=str(ckpt_path),
            early_stopping=es,
            use_versioning=True,
        )

        reloaded_es = EarlyStopping(patience=5)
        load_checkpoint(str(ckpt_path), _SimpleMLP(), early_stopping=reloaded_es)
        assert reloaded_es.best_loss == pytest.approx(0.35)
        assert reloaded_es.counter == 3

    def test_async_checkpointer_rejects_non_positive_max_pending(self) -> None:
        """AsyncCheckpointer(max_pending=0) must raise ValueError, not IndexError later."""
        with pytest.raises(ValueError, match="max_pending"):
            AsyncCheckpointer(max_pending=0, use_shared_executor=False)

    def test_async_checkpointer_unique_temp_files_and_context_manager(
        self, tmp_path: Path
    ) -> None:
        """AsyncCheckpointer must use unique temp paths and support context-manager cleanup."""
        model = _SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)

        path_pt = tmp_path / "model.pt"
        path_ckpt = tmp_path / "model.ckpt"

        saved_temp_paths: list[Path] = []
        real_torch_save = torch.save

        def spy_save(obj, f, *args, **kwargs):
            saved_temp_paths.append(Path(f))
            return real_torch_save(obj, f, *args, **kwargs)

        with (
            patch("app.training.checkpointing.torch.save", side_effect=spy_save),
            AsyncCheckpointer(max_pending=2, use_shared_executor=False) as ckpt,
        ):
            ckpt.save_async(model, opt, epoch=1, loss=0.5, path=str(path_pt))
            ckpt.save_async(model, opt, epoch=2, loss=0.4, path=str(path_ckpt))

        assert path_pt.exists()
        assert path_ckpt.exists()
        assert len(saved_temp_paths) == 2
        assert saved_temp_paths[0] != saved_temp_paths[1]
        assert not any(p.exists() for p in saved_temp_paths)

    def test_load_weights_only_loads_non_conv_raw_state_dict(self, tmp_path: Path) -> None:
        """load_weights_only must load raw state_dicts for linear/NNUE models without conv keys."""
        src = _SimpleMLP()
        with torch.no_grad():
            src.fc1.weight.fill_(1.25)
            src.fc2.bias.fill_(-0.75)

        raw_path = tmp_path / "mlp_raw.pth"
        torch.save(src.state_dict(), raw_path)

        dst = _SimpleMLP()
        result = load_weights_only(str(raw_path), dst, strict=True)
        assert result["missing_keys"] == []
        assert result["unexpected_keys"] == []
        assert torch.equal(dst.fc1.weight, src.fc1.weight)
        assert torch.equal(dst.fc2.bias, src.fc2.bias)

        # Non-weight metadata dict must still raise ValueError
        bad_path = tmp_path / "not_weights.pth"
        torch.save({"epoch": 1, "loss": 0.5}, bad_path)
        with pytest.raises(ValueError, match="Cannot find model weights"):
            load_weights_only(str(bad_path), dst)

    def test_graceful_shutdown_handler_repeated_setup_preserves_original_handler(self) -> None:
        """Calling setup() twice then teardown() must restore the real original signal handler."""
        orig_int = signal.getsignal(signal.SIGINT)
        orig_term = signal.getsignal(signal.SIGTERM)
        handler = GracefulShutdownHandler()
        try:
            handler.setup(lambda: None)
            handler.setup(lambda: None)
            handler.teardown()
            assert signal.getsignal(signal.SIGINT) == orig_int
            assert signal.getsignal(signal.SIGTERM) == orig_term
        finally:
            signal.signal(signal.SIGINT, orig_int)
            signal.signal(signal.SIGTERM, orig_term)


class TestStreamingPipelineParityFixes:
    """Tests covering live bugs in app/training/streaming_pipeline.py."""

    def test_circular_buffer_sample_handles_bad_weights_and_non_positive_n(self) -> None:
        """CircularBuffer.sample must handle n<=0, zero/NaN/negative weights, and sparse weights."""
        buf = CircularBuffer(capacity=10)
        buf.extend([f"item-{i}" for i in range(5)])

        assert buf.sample(0) == []
        assert buf.sample(-3) == []

        # All-zero weights
        zero_sample = buf.sample(3, weights=np.zeros(5))
        assert len(zero_sample) == 3

        # NaN / Inf / negative weights
        bad_weights = np.array([np.nan, -1.0, np.inf, 0.5, 0.5])
        bad_sample = buf.sample(3, weights=bad_weights)
        assert len(bad_sample) == 3

        # Fewer non-zero entries than requested sample size with replace=False
        sparse_weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        sparse_sample = buf.sample(3, weights=sparse_weights)
        assert len(sparse_sample) == 3
        assert len(set(sparse_sample)) == 3
        assert "item-0" in sparse_sample

    def test_compute_sample_weights_sanitizes_nan_inf_and_future_timestamps(
        self, tmp_path: Path
    ) -> None:
        """_compute_sample_weights must return finite positive weights despite NaN/Inf/future ts."""
        pipeline = StreamingDataPipeline(db_path=tmp_path / "dummy.db")
        now = time.time()
        samples = [
            GameSample(
                game_id="g1",
                move_idx=0,
                board_type="hex8",
                num_players=2,
                state_hash="h1",
                timestamp=now + 1e9,  # Far future -> would overflow exp(-age_hours/24)
                value_target=1.0,
                quality_score=float("nan"),
                priority=float("inf"),
            ),
            GameSample(
                game_id="g2",
                move_idx=1,
                board_type="hex8",
                num_players=2,
                state_hash="h2",
                timestamp=float("nan"),
                value_target=0.0,
                quality_score=-5.0,
                priority=float("-inf"),
            ),
        ]

        weights = pipeline._compute_sample_weights(samples)
        assert len(weights) == 2
        assert np.all(np.isfinite(weights))
        assert np.all(weights >= 0.01)

    def test_get_batch_handles_non_positive_batch_size_and_atomic_snapshot(
        self, tmp_path: Path
    ) -> None:
        """get_batch must return [] for batch_size<=0 and sample from its own snapshot (no TOCTOU)."""
        pipeline = StreamingDataPipeline(db_path=tmp_path / "dummy.db")
        samples = [
            GameSample(
                game_id=f"g{i}",
                move_idx=0,
                board_type="hex8",
                num_players=2,
                state_hash=f"h{i}",
                timestamp=time.time(),
                value_target=1.0,
                priority=1.0 if i == 0 else 0.01,
            )
            for i in range(6)
        ]
        pipeline.buffer.extend(samples)

        assert pipeline.get_batch(0) == []
        assert pipeline.get_batch(-2) == []

        # Simulate concurrent buffer mutation between get_all() and sampling
        real_compute = pipeline._compute_sample_weights

        def mutating_weights(snapshot):
            w = real_compute(snapshot)
            pipeline.buffer.clear()
            return w

        with patch.object(pipeline, "_compute_sample_weights", side_effect=mutating_weights):
            batch = pipeline.get_batch(batch_size=4)

        assert len(batch) == 4

    def test_database_poller_accepts_str_path_and_closes_conn_on_error(
        self, tmp_path: Path
    ) -> None:
        """DatabasePoller and StreamingDataPipeline must accept str db_path and close SQLite conn on error."""
        bad_db = tmp_path / "missing_table.db"
        conn = sqlite3.connect(str(bad_db))
        conn.execute("CREATE TABLE other_table (id INTEGER)")
        conn.commit()
        conn.close()

        # Passing str path (as shown in module docstring) must work
        pipeline = StreamingDataPipeline(db_path=str(bad_db))
        assert isinstance(pipeline.poller.db_path, Path)

        poller = DatabasePoller(str(bad_db))
        closed_count = {"n": 0}
        real_get_conn = poller._get_connection

        class TrackingConn:
            def __init__(self, inner):
                self._inner = inner

            def cursor(self):
                return self._inner.cursor()

            def close(self):
                closed_count["n"] += 1
                return self._inner.close()

        with patch.object(poller, "_get_connection", side_effect=lambda: TrackingConn(real_get_conn())):
            assert poller.get_new_games() == []
            assert poller.get_game_count() == 0

        assert closed_count["n"] == 2

    def test_database_poller_get_game_count_respects_freshness_window(
        self, tmp_path: Path
    ) -> None:
        """get_game_count must apply freshness_window_days consistently with get_new_games."""
        db_path = tmp_path / "fresh.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                move_history TEXT,
                status TEXT DEFAULT 'completed',
                created_at TEXT,
                completed_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('old', 'hex8', 2, 0, '[]', 'completed', '2020-01-01 00:00:00', '2020-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO games VALUES ('fresh', 'hex8', 2, 0, '[]', 'completed', datetime('now'), datetime('now'))"
        )
        conn.commit()
        conn.close()

        poller = DatabasePoller(db_path, freshness_window_days=7)
        assert poller.get_game_count() == 1
        assert len(poller.get_new_games()) == 1

    def test_extract_samples_from_game_guards_malformed_inputs_and_numeric_ts(self) -> None:
        """extract_samples_from_game must safely handle invalid num_players, non-list JSON, and float ts."""
        # num_players == 0 (ZeroDivisionError previously)
        assert (
            extract_samples_from_game(
                {
                    "game_id": "g1",
                    "board_type": "hex8",
                    "num_players": 0,
                    "move_history": json.dumps([{"type": "move"}]),
                }
            )
            == []
        )

        # move_history is JSON object / integer rather than list
        assert (
            extract_samples_from_game(
                {
                    "game_id": "g2",
                    "board_type": "hex8",
                    "num_players": 2,
                    "move_history": "123",
                }
            )
            == []
        )
        assert (
            extract_samples_from_game(
                {
                    "game_id": "g3",
                    "board_type": "hex8",
                    "num_players": 2,
                    "move_history": '{"k": 1}',
                }
            )
            == []
        )

        # Numeric completed_at timestamp (float epoch seconds)
        samples = extract_samples_from_game(
            {
                "game_id": "g4",
                "board_type": "hex8",
                "num_players": 2,
                "winner": 0,
                "move_history": json.dumps([{"type": "move"}]),
                "completed_at": 1700000000.0,
            }
        )
        assert len(samples) == 1
        assert samples[0].timestamp == pytest.approx(1700000000.0)

    @pytest.mark.asyncio
    async def test_streaming_pipeline_max_batches_zero_yields_nothing(self, tmp_path: Path) -> None:
        """stream_batches(max_batches=0) must yield zero batches immediately."""
        config = StreamingConfig(min_buffer_fill=0.0, poll_interval_seconds=0.05)
        pipeline = StreamingDataPipeline(db_path=tmp_path / "empty.db", config=config)
        pipeline.buffer.append(
            GameSample(
                game_id="g1",
                move_idx=0,
                board_type="hex8",
                num_players=2,
                state_hash="h1",
                timestamp=time.time(),
                value_target=1.0,
            )
        )

        yielded = []
        try:
            async def _collect():
                async for batch in pipeline.stream_batches(batch_size=1, max_batches=0):
                    yielded.append(batch)

            await asyncio.wait_for(_collect(), timeout=1.0)
        finally:
            await pipeline.stop()

        assert yielded == []

    @pytest.mark.asyncio
    async def test_streaming_pipeline_can_restart_after_stop(self, tmp_path: Path) -> None:
        """Stopping and restarting StreamingDataPipeline must recreate its DB executor cleanly."""
        db_path = tmp_path / "restart.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                move_history TEXT,
                status TEXT DEFAULT 'completed',
                created_at TEXT,
                completed_at TEXT
            )
            """
        )
        conn.commit()
        conn.close()

        config = StreamingConfig(poll_interval_seconds=0.05)
        pipeline = StreamingDataPipeline(db_path=db_path, config=config)
        await pipeline.start()
        await pipeline.stop()

        # Restart and execute an async DB query — must not raise RuntimeError
        await pipeline.start()
        try:
            games = await pipeline._async_get_new_games(limit=10)
            assert games == []
        finally:
            await pipeline.stop()

    @pytest.mark.asyncio
    async def test_multi_db_stream_batches_respects_stop_max_zero_and_stats(
        self, tmp_path: Path
    ) -> None:
        """MultiDBStreamingPipeline.stream_batches must honor stop(), max_batches=0, and batch stats."""
        config = StreamingConfig(poll_interval_seconds=0.05, min_buffer_fill=0.0)
        multi = MultiDBStreamingPipeline(
            db_paths=[tmp_path / "a.db", tmp_path / "b.db"],
            config=config,
        )
        for idx, p in enumerate(multi.pipelines):
            p.buffer.extend(
                [
                    GameSample(
                        game_id=f"db{idx}-g{j}",
                        move_idx=0,
                        board_type="hex8",
                        num_players=2,
                        state_hash=f"db{idx}-h{j}",
                        timestamp=time.time(),
                        value_target=1.0,
                    )
                    for j in range(3)
                ]
            )

        # 1. max_batches=0 yields nothing immediately
        zero_batches = []

        async def _collect_zero():
            async for b in multi.stream_batches(batch_size=2, max_batches=0):
                zero_batches.append(b)

        await asyncio.wait_for(_collect_zero(), timeout=1.0)
        assert zero_batches == []

        # 2. Yielding 2 batches updates aggregate total_batches_yielded
        batches = []
        async for b in multi.stream_batches(batch_size=2, max_batches=2):
            batches.append(b)
        assert len(batches) == 2
        assert multi.get_aggregate_stats()["total_batches_yielded"] == 2

        # 3. Calling stop() terminates an unbounded stream_batches loop cleanly
        async def _drain_until_stop():
            async for _ in multi.stream_batches(batch_size=999):
                pass

        task = asyncio.create_task(_drain_until_stop())
        await asyncio.sleep(0.05)
        await multi.stop()
        await asyncio.wait_for(task, timeout=1.0)
