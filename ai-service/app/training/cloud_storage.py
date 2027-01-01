"""Cloud storage abstraction for distributed self-play data generation.

This module provides a unified interface for writing game data to local files
or cloud storage (S3, GCS) for large-scale neural network training data
collection.

Usage:
    # Local storage (default)
    storage = get_storage("file:///path/to/output")

    # AWS S3
    storage = get_storage("s3://bucket/prefix")

    # Google Cloud Storage
    storage = get_storage("gs://bucket/prefix")

    # Write training samples
    storage.write_training_sample(sample)
    storage.flush()
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class TrainingSample:
    """A single training sample for neural network training.

    Contains a game state with outcome labels suitable for supervised
    or reinforcement learning.

    Attributes:
        state_json: Serialized GameState as JSON string
        outcome: Game outcome from perspective of current_player
                 1.0 = win, 0.0 = loss, 0.5 = draw/timeout
        move_json: Optional move that was played (for policy learning)
        move_probs: Optional dict mapping move_id -> probability (for MCTS data)
        board_type: Board type string for filtering
        game_id: Source game identifier for provenance
        move_number: Move number within the game
        ply_to_end: Number of moves until game end (for value discounting)
        metadata: Additional metadata (source, engine_mode, etc.)
    """
    state_json: str
    outcome: float
    board_type: str
    game_id: str
    move_number: int
    ply_to_end: int
    move_json: str | None = None
    move_probs: dict[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        d = {
            "state": json.loads(self.state_json),
            "outcome": self.outcome,
            "board_type": self.board_type,
            "game_id": self.game_id,
            "move_number": self.move_number,
            "ply_to_end": self.ply_to_end,
        }
        if self.move_json:
            d["move"] = json.loads(self.move_json)
        if self.move_probs:
            d["move_probs"] = self.move_probs
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))


class StorageBackend(ABC):
    """Abstract base class for storage backends."""

    @abstractmethod
    def write_line(self, data: str) -> None:
        """Write a single line of data (JSONL format)."""

    @abstractmethod
    def write_training_sample(self, sample: TrainingSample) -> None:
        """Write a training sample."""

    @abstractmethod
    def flush(self) -> None:
        """Flush any buffered data."""

    @abstractmethod
    def close(self) -> None:
        """Close the storage backend and release resources."""

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Get statistics about written data."""


class LocalFileStorage(StorageBackend):
    """Local file storage backend.

    Writes JSONL data to a local file, optionally compressed with gzip.
    """

    def __init__(
        self,
        path: str,
        compress: bool = False,
        buffer_size: int = 100,
        auto_flush_interval: int = 50,
    ):
        """Initialize local file storage.

        Args:
            path: Output file path
            compress: Whether to gzip compress the output
            buffer_size: Number of samples to buffer before flushing (reduced from 1000 to 100)
            auto_flush_interval: Force flush every N samples regardless of buffer (safety net)
        """
        self._path = Path(path)
        self._compress = compress
        self._buffer_size = buffer_size
        self._auto_flush_interval = auto_flush_interval
        self._buffer: list[str] = []
        self._samples_written = 0
        self._bytes_written = 0
        self._samples_since_flush = 0

        # Ensure parent directory exists
        self._path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"LocalFileStorage: Writing to {self._path} (compress={compress}, buffer_size={buffer_size})")

        # Open file (gzip if requested)
        if compress:
            self._file = gzip.open(str(self._path), "at", encoding="utf-8")
        else:
            self._file = open(str(self._path), "a", encoding="utf-8")

    def write_line(self, data: str) -> None:
        """Write a single line."""
        self._buffer.append(data)
        self._samples_since_flush += 1

        # Flush on buffer full OR auto-flush interval (whichever comes first)
        if len(self._buffer) >= self._buffer_size or self._samples_since_flush >= self._auto_flush_interval:
            self.flush()

    def write_training_sample(self, sample: TrainingSample) -> None:
        """Write a training sample."""
        self.write_line(sample.to_json())

    def flush(self) -> None:
        """Flush buffered data to file with fsync for durability."""
        if not self._buffer:
            return

        for line in self._buffer:
            self._file.write(line)
            self._file.write("\n")
            self._bytes_written += len(line) + 1
            self._samples_written += 1

        self._buffer.clear()
        self._samples_since_flush = 0
        self._file.flush()

        # Force OS to write to disk (critical for data persistence)
        try:
            if hasattr(self._file, 'fileno'):
                os.fsync(self._file.fileno())
        except (OSError, AttributeError):
            pass  # gzip files may not support fsync directly

        if self._samples_written % 500 == 0:
            logger.info(f"LocalFileStorage: Flushed {self._samples_written} samples to {self._path}")

    def close(self) -> None:
        """Close the file."""
        try:
            self.flush()
        finally:
            self._file.close()
        logger.info(f"LocalFileStorage: Closed {self._path} with {self._samples_written} samples ({self._bytes_written} bytes)")

    def __enter__(self) -> "LocalFileStorage":
        """Context manager entry - returns self."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit - ensures file is closed."""
        self.close()

    def get_stats(self) -> dict[str, Any]:
        """Get write statistics."""
        return {
            "backend": "local",
            "path": str(self._path),
            "samples_written": self._samples_written,
            "bytes_written": self._bytes_written,
            "compressed": self._compress,
        }


class _CloudStorage(StorageBackend):
    """Buffer JSONL samples and publish each batch under a distinct object key.

    Buffer limits, checkpoints and shutdown can all flush the same partition
    within one second. A failed upload may already have reached the provider.
    Retry with flush() to resend that exact object before adding more samples.
    """

    _backend: str
    _scheme: str

    def __init__(
        self, bucket: str, prefix: str, buffer_size: int, compress: bool, partition_size: int
    ):
        self._bucket_name = bucket
        self._prefix = prefix.rstrip("/")
        self._buffer_size = buffer_size
        self._compress = compress
        self._partition_size = partition_size
        self._worker_id = os.environ.get("WORKER_ID", str(uuid.uuid4())[:8])
        self._buffer: list[str] = []
        self._pending: tuple[str, bytes] | None = None
        self._current_partition = 0
        self._samples_in_partition = 0
        self._total_samples = 0
        self._total_bytes = 0
        self._uploaded_files: list[str] = []

    def write_line(self, data: str) -> None:
        if self._pending is not None:
            self.flush()
        self._buffer.append(data)
        if (
            len(self._buffer) >= self._buffer_size
            or self._samples_in_partition + len(self._buffer) >= self._partition_size
        ):
            self.flush()

    def write_training_sample(self, sample: TrainingSample) -> None:
        self.write_line(sample.to_json())

    @abstractmethod
    def _put(self, key: str, data: bytes) -> None:
        """Upload one complete batch or raise."""

    def flush(self) -> None:
        if not self._buffer:
            return

        if self._pending is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            ext = ".jsonl.gz" if self._compress else ".jsonl"
            name = f"part_{self._current_partition:06d}_{timestamp}_{uuid.uuid4().hex}{ext}"
            data = ("\n".join(self._buffer) + "\n").encode("utf-8")
            self._pending = (
                f"{self._prefix}/{self._worker_id}/{name}",
                gzip.compress(data) if self._compress else data,
            )

        key, payload = self._pending
        try:
            self._put(key, payload)
        except Exception:
            logger.error("Failed to upload %d samples to %s", len(self._buffer), self._backend)
            raise

        count = len(self._buffer)
        uri = f"{self._scheme}://{self._bucket_name}/{key}"
        self._uploaded_files.append(uri)
        self._total_samples += count
        self._total_bytes += len(payload)
        self._samples_in_partition += count
        if self._samples_in_partition >= self._partition_size:
            self._current_partition += 1
            self._samples_in_partition = 0
        self._buffer.clear()
        self._pending = None
        logger.info("Uploaded %d samples to %s", count, uri)

    def close(self) -> None:
        self.flush()

    def get_stats(self) -> dict[str, Any]:
        """Count only acknowledged batches and partitions with uploaded samples."""
        return {
            "backend": self._backend,
            "bucket": self._bucket_name,
            "prefix": self._prefix,
            "worker_id": self._worker_id,
            "total_samples": self._total_samples,
            "total_bytes": self._total_bytes,
            "partitions": self._current_partition + int(self._samples_in_partition > 0),
            "uploaded_files": self._uploaded_files.copy(),
            "compressed": self._compress,
        }


class S3Storage(_CloudStorage):
    """Buffered training sample writer for AWS S3."""

    _backend = _scheme = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str,
        buffer_size: int = 10000,
        compress: bool = True,
        partition_size: int = 100000,
    ):
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "boto3 is required for S3 storage. Install with: pip install boto3"
            ) from exc

        super().__init__(bucket, prefix, buffer_size, compress, partition_size)
        self._s3 = boto3.client("s3")

    def _put(self, key: str, data: bytes) -> None:
        self._s3.put_object(
            Bucket=self._bucket_name,
            Key=key,
            Body=data,
            ContentType="application/x-ndjson",
            ContentEncoding="gzip" if self._compress else "identity",
        )


class GCSStorage(_CloudStorage):
    """Buffered training sample writer for Google Cloud Storage."""

    _backend = "gcs"
    _scheme = "gs"

    def __init__(
        self,
        bucket: str,
        prefix: str,
        buffer_size: int = 10000,
        compress: bool = True,
        partition_size: int = 100000,
    ):
        try:
            from google.cloud import storage as gcs
        except ImportError as exc:
            raise ImportError(
                "google-cloud-storage is required for GCS storage. "
                "Install with: pip install google-cloud-storage"
            ) from exc

        super().__init__(bucket, prefix, buffer_size, compress, partition_size)
        self._client = gcs.Client()
        self._bucket = self._client.bucket(bucket)

    def _put(self, key: str, data: bytes) -> None:
        self._bucket.blob(key).upload_from_string(data, content_type="application/x-ndjson")


def get_storage(
    uri: str,
    buffer_size: int = 10000,
    compress: bool = True,
    partition_size: int = 100000,
) -> StorageBackend:
    """Get a storage backend for the given URI.

    Args:
        uri: Storage URI:
             - file:///path/to/file.jsonl or /path/to/file.jsonl (local)
             - s3://bucket/prefix (AWS S3)
             - gs://bucket/prefix (Google Cloud Storage)
        buffer_size: Number of samples to buffer before writing/uploading
        compress: Whether to compress output (gzip)
        partition_size: Samples per logical partition. Each cloud flush writes a separate object.

    Returns:
        StorageBackend instance for the specified URI
    """
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()

    if scheme == "" or scheme == "file":
        # Local file storage
        # Combine netloc and path (for file://$HOME/path format)
        # then expand ~ and environment variables
        path = parsed.path or uri
        if parsed.netloc:
            # file://$HOME/path -> netloc='$HOME', path='/path'
            path = parsed.netloc + path
        path = os.path.expanduser(os.path.expandvars(path))
        # Use smaller buffer for local files (100 vs cloud's 10000) to avoid data loss
        local_buffer = min(buffer_size, 100)
        return LocalFileStorage(
            path=path,
            compress=compress,
            buffer_size=local_buffer,
            auto_flush_interval=50,
        )

    elif scheme == "s3":
        # AWS S3
        bucket = parsed.netloc
        prefix = parsed.path.lstrip("/")
        return S3Storage(
            bucket=bucket,
            prefix=prefix,
            buffer_size=buffer_size,
            compress=compress,
            partition_size=partition_size,
        )

    elif scheme == "gs":
        # Google Cloud Storage
        bucket = parsed.netloc
        prefix = parsed.path.lstrip("/")
        return GCSStorage(
            bucket=bucket,
            prefix=prefix,
            buffer_size=buffer_size,
            compress=compress,
            partition_size=partition_size,
        )

    else:
        raise ValueError(
            f"Unsupported storage scheme: {scheme}. "
            f"Use file://, s3://, or gs://"
        )
