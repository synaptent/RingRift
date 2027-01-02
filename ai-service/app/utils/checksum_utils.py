"""Checksum computation utilities.

This module provides standardized checksum/hash computation for:
- File integrity verification
- Data deduplication
- Transfer verification

Usage:
    from app.utils.checksum_utils import (
        compute_file_checksum,
        compute_bytes_checksum,
        compute_string_checksum,
    )

    # File checksum (full SHA256)
    checksum = compute_file_checksum(Path("model.pt"))

    # Truncated checksum for IDs
    short_hash = compute_file_checksum(Path("model.pt"), truncate=16)

    # Bytes checksum
    checksum = compute_bytes_checksum(data)

    # String checksum (for deduplication)
    hash_id = compute_string_checksum(content, truncate=32)
"""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "LARGE_CHUNK_SIZE",
    "compute_bytes_checksum",
    "compute_content_id",
    "compute_file_checksum",
    "compute_string_checksum",
    "verify_file_checksum",
]

# Default chunk size for file reading (8KB - good balance for most files)
DEFAULT_CHUNK_SIZE = 8192

# Large chunk size for big files (64KB - better for large files)
LARGE_CHUNK_SIZE = 65536


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _new_hasher(algorithm: str):
    try:
        return hashlib.new(algorithm)
    except ValueError as e:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}") from e


def compute_file_checksum(
    path: str | Path,
    *,
    algorithm: str = "sha256",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    truncate: int | None = None,
    return_empty_for_missing: bool = True,
) -> str:
    """Compute checksum of a file.

    Args:
        path: Path to the file
        algorithm: Hash algorithm (sha256, sha1, md5). Default: sha256
        chunk_size: Size of chunks to read. Default: 8192.
                   Use LARGE_CHUNK_SIZE (65536) for large files.
        truncate: If set, truncate the hex digest to this many characters.
                  Common values: 16 (short ID), 32 (medium), None (full 64)
        return_empty_for_missing: If True, return "" for missing files.
                                  If False, raise FileNotFoundError.

    Returns:
        Hex-encoded hash string, possibly truncated

    Raises:
        FileNotFoundError: If file doesn't exist and return_empty_for_missing=False
        ValueError: If algorithm, chunk_size, or truncate is invalid

    Example:
        # Full SHA256 checksum
        checksum = compute_file_checksum(Path("data.db"))

        # Short hash for checkpoint IDs
        short_hash = compute_file_checksum(checkpoint_path, truncate=16)

        # Large file with bigger chunks
        checksum = compute_file_checksum(
            large_file,
            chunk_size=LARGE_CHUNK_SIZE
        )
    """
    _validate_positive_int(chunk_size, name="chunk_size")
    if truncate is not None:
        _validate_positive_int(truncate, name="truncate")
    hasher = _new_hasher(algorithm)

    path = Path(path)

    if not path.exists():
        if return_empty_for_missing:
            return ""
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)

    digest = hasher.hexdigest()
    return digest[:truncate] if truncate is not None else digest


def compute_bytes_checksum(
    data: bytes,
    *,
    algorithm: str = "sha256",
    truncate: int | None = None,
) -> str:
    """Compute checksum of bytes data.

    Args:
        data: Bytes to hash
        algorithm: Hash algorithm (sha256, sha1, md5). Default: sha256
        truncate: If set, truncate the hex digest to this many characters

    Returns:
        Hex-encoded hash string, possibly truncated

    Example:
        checksum = compute_bytes_checksum(file_content)
        short_id = compute_bytes_checksum(data, truncate=32)
    """
    if truncate is not None:
        _validate_positive_int(truncate, name="truncate")
    hasher = _new_hasher(algorithm)

    hasher.update(data)
    digest = hasher.hexdigest()
    return digest[:truncate] if truncate is not None else digest


def compute_string_checksum(
    content: str,
    *,
    algorithm: str = "sha256",
    truncate: int | None = None,
    encoding: str = "utf-8",
) -> str:
    """Compute checksum of a string.

    Args:
        content: String to hash
        algorithm: Hash algorithm (sha256, sha1, md5). Default: sha256
        truncate: If set, truncate the hex digest to this many characters
        encoding: String encoding. Default: utf-8

    Returns:
        Hex-encoded hash string, possibly truncated

    Example:
        # Deduplication hash
        dedup_id = compute_string_checksum(json_content, truncate=32)
    """
    return compute_bytes_checksum(
        content.encode(encoding),
        algorithm=algorithm,
        truncate=truncate,
    )


def verify_file_checksum(
    path: str | Path,
    expected_checksum: str,
    *,
    algorithm: str = "sha256",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> bool:
    """Verify a file matches an expected checksum.

    Handles truncated checksums by comparing only the prefix.

    Args:
        path: Path to the file
        expected_checksum: Expected hex-encoded checksum (may be truncated)
        algorithm: Hash algorithm used. Default: sha256
        chunk_size: Size of chunks to read

    Returns:
        True if checksum matches, False otherwise

    Example:
        if verify_file_checksum(downloaded_file, expected_hash):
            process_file(downloaded_file)
        else:
            raise IntegrityError("Checksum mismatch")
    """
    _validate_positive_int(chunk_size, name="chunk_size")
    _new_hasher(algorithm)

    if not expected_checksum:
        return False

    path_obj = Path(path)
    if not path_obj.is_file():
        return False

    expected = expected_checksum.lower()
    actual = compute_file_checksum(
        path_obj,
        algorithm=algorithm,
        chunk_size=chunk_size,
        truncate=len(expected),
        return_empty_for_missing=True,
    )

    return bool(actual) and hmac.compare_digest(actual, expected)


def compute_content_id(
    game_id: str,
    data: str,
    *,
    truncate: int = 32,
) -> str:
    """Compute a content ID for deduplication.

    Combines a game ID with JSON data to create a unique content identifier.

    Args:
        game_id: Unique game identifier
        data: Serialized data (typically JSON string)
        truncate: Truncate hash to this length. Default: 32

    Returns:
        Truncated hash suitable for deduplication

    Example:
        content_id = compute_content_id(game_id, json.dumps(data, sort_keys=True))
    """
    content = f"{game_id}:{data}"
    return compute_string_checksum(content, truncate=truncate)
