"""Utilities for safe PyTorch operations.

This module provides secure wrappers around PyTorch functions that may
have security implications, particularly around model loading.

Security Note:
    torch.load with weights_only=False can execute arbitrary code during
    unpickling. This module provides safe_load_checkpoint which:
    1. First tries weights_only=True (safe mode)
    2. Falls back to weights_only=False only when necessary
    3. Logs a warning when using unsafe mode
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import secrets
import stat
import threading
from pathlib import Path
from typing import Any

from app.utils.file_utils import atomic_write

logger = logging.getLogger(__name__)


# =============================================================================
# Model Integrity Verification (SHA256)
# =============================================================================

def compute_model_checksum(path: str | Path) -> str:
    """Compute SHA256 checksum of a model file.

    Args:
        path: Path to the model file

    Returns:
        Hex-encoded SHA256 checksum string

    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        # Read in 64KB chunks for memory efficiency
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def write_checksum_file(model_path: str | Path) -> Path:
    """Write a SHA256 checksum sidecar file for a model.

    Creates a .sha256 file alongside the model containing the checksum.
    Format: <checksum>  <filename>

    Args:
        model_path: Path to the model file

    Returns:
        Path to the created checksum file

    Example:
        >>> write_checksum_file("models/my_model.pth")
        Path('models/my_model.pth.sha256')
    """
    model_path = Path(model_path)
    checksum = compute_model_checksum(model_path)

    checksum_path = model_path.with_suffix(model_path.suffix + ".sha256")
    try:
        existing_mode: int | None = stat.S_IMODE(checksum_path.stat().st_mode)
    except OSError:
        existing_mode = None

    tmp_path: Path | None = None
    try:
        # O_CREAT with 0o666 applies the process umask atomically without
        # mutating global umask state; if replacing an existing sidecar, restore
        # its permissions before swapping it into place.
        while True:
            candidate = checksum_path.parent / f".{checksum_path.name}.{secrets.token_hex(6)}.tmp"
            try:
                fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                tmp_path = candidate
                break
            except FileExistsError:
                continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{checksum}  {model_path.name}\n")
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, checksum_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()

    logger.info(f"[ModelIntegrity] Wrote checksum to {checksum_path}")
    return checksum_path


def _read_sidecar_checksum(sidecar: Path) -> str | None:
    """Read a single-line SHA-256 sidecar file; return None if missing, empty, or malformed."""
    try:
        if not sidecar.is_file() or sidecar.stat().st_size > 4096:
            return None
        lines = sidecar.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return None
    if len(lines) != 1:
        return None
    parts = lines[0].split(maxsplit=1)
    return parts[0] if parts else None


def _verify_computed_checksum(
    model_path: Path,
    computed: str,
    *,
    expected_checksum: str | None = None,
    checksum_file: str | Path | None = None,
    strict: bool = False,
) -> tuple[bool, str | None]:
    """Compare a pre-computed SHA256 digest against expected_checksum or a sidecar file."""
    # Get expected checksum; fail closed when an explicit checksum/file or
    # existing sidecar path (including empty files or broken symlinks) is unusable.
    expected: str | None = None
    unusable_source: str | None = None

    if expected_checksum is not None:
        expected = expected_checksum.strip()
        if not expected:
            unusable_source = "empty expected_checksum"
    elif checksum_file is not None:
        sidecar = Path(checksum_file)
        expected = _read_sidecar_checksum(sidecar)
        if expected is None:
            unusable_source = f"unreadable or malformed checksum file {sidecar}"
    else:
        sidecar = model_path.with_suffix(model_path.suffix + ".sha256")
        if not os.path.lexists(sidecar):
            logger.debug(f"[ModelIntegrity] No checksum file for {model_path.name}")
            return True, computed
        expected = _read_sidecar_checksum(sidecar)
        if expected is None:
            unusable_source = f"unreadable or malformed checksum file {sidecar}"

    if unusable_source is not None:
        msg = f"Invalid model checksum source for {model_path.name}: {unusable_source}."
        if strict:
            raise RuntimeError(msg)
        logger.error(f"[ModelIntegrity] {msg}")
        return False, computed

    # Compare checksums
    assert expected is not None
    is_valid = computed.lower() == expected.lower()

    if not is_valid:
        msg = (
            f"Model checksum mismatch for {model_path.name}! "
            f"Expected: {expected[:16]}..., Got: {computed[:16]}... "
            "Model may be corrupted or tampered with."
        )
        if strict:
            raise RuntimeError(msg)
        logger.error(f"[ModelIntegrity] {msg}")
    else:
        logger.debug(f"[ModelIntegrity] Checksum verified for {model_path.name}")

    return is_valid, computed


def verify_model_checksum(
    model_path: str | Path,
    *,
    expected_checksum: str | None = None,
    checksum_file: str | Path | None = None,
    strict: bool = False,
) -> tuple[bool, str | None]:
    """Verify model integrity using SHA256 checksum.

    Checks the model file against either:
    1. An explicitly provided expected_checksum
    2. A sidecar .sha256 file (if it exists)

    Args:
        model_path: Path to the model file
        expected_checksum: If provided, verify against this checksum
        checksum_file: If provided, read expected checksum from this file
        strict: If True, raise error on mismatch. If False, just return result.

    Returns:
        Tuple of (is_valid, computed_checksum)
        - is_valid: True if checksum matches or no checksum to check against
        - computed_checksum: The computed SHA256 checksum

    Raises:
        RuntimeError: If strict=True and checksum mismatch detected

    Example:
        >>> valid, checksum = verify_model_checksum("model.pth")
        >>> if not valid:
        ...     print("Model corrupted!")
    """
    model_path = Path(model_path)
    computed = compute_model_checksum(model_path)
    return _verify_computed_checksum(
        model_path,
        computed,
        expected_checksum=expected_checksum,
        checksum_file=checksum_file,
        strict=strict,
    )


class ModelCorruptionError(Exception):
    """Raised when model checksum verification fails."""
    pass


class LinkedModelCorruptionError(ModelCorruptionError):
    """Raised when a link's target fails the checksum stored next to the target."""


# Resolved paths already reported as having no checksum file.
_WARNED_NO_CHECKSUM: set[str] = set()
_WARNED_NO_CHECKSUM_LOCK = threading.Lock()


def _checksum_files(path: Path) -> list[tuple[Path, type[ModelCorruptionError]]]:
    """Checksum files that apply to a model, with the error each one raises.

    A name such as ringrift_best_hex8_2p.pth is usually a link, and only the
    file it points to has a checksum.
    """
    found: list[tuple[Path, type[ModelCorruptionError]]] = []
    own = Path(f"{path}.sha256")
    if os.path.lexists(own):
        found.append((own, ModelCorruptionError))
    if path.is_symlink():
        target = Path(f"{path.resolve()}.sha256")
        if os.path.lexists(target) and target != own:
            found.append((target, LinkedModelCorruptionError))
    return found


class InvalidCheckpointFormatError(Exception):
    """Raised when checkpoint file has invalid magic bytes."""

    def __init__(self, path: str | Path, header_hex: str):
        self.path = path
        self.header_hex = header_hex
        super().__init__(
            f"Invalid checkpoint format: {path}. "
            f"Expected ZIP (PK) or pickle header, got: {header_hex[:16]}... "
            "File may be corrupted, truncated, or not a PyTorch checkpoint."
        )


def validate_checkpoint_magic_bytes(path: str | Path) -> tuple[bool, str]:
    """Check if file starts with valid ZIP or pickle magic bytes.

    PyTorch checkpoints saved with torch.save() are either:
    - ZIP archives (PyTorch >= 1.6): starts with b'PK'
    - Pickle files (legacy): starts with pickle protocol bytes

    Args:
        path: Path to the checkpoint file

    Returns:
        Tuple of (is_valid, format_type)
        - is_valid: True if file has valid checkpoint magic bytes
        - format_type: 'zip', 'pickle', or 'invalid_header:<hex>'

    Example:
        >>> valid, fmt = validate_checkpoint_magic_bytes("model.pth")
        >>> if not valid:
        ...     print(f"Invalid checkpoint: {fmt}")
    """
    path = Path(path)

    # Handle missing, non-regular, empty, or unreadable files
    if not path.exists():
        return False, "file_not_found"

    if not path.is_file():
        return False, "not_a_file"

    try:
        file_size = path.stat().st_size
        if file_size < 4:
            return False, f"file_too_small:{file_size}"

        with open(path, "rb") as f:
            header = f.read(4)
    except OSError as exc:
        return False, f"os_error:{type(exc).__name__}"

    # ZIP archive (PyTorch >= 1.6)
    if header[:2] == b'PK':
        return True, "zip"

    # Pickle protocol 2 (most common legacy format)
    if header[:2] == b'\x80\x02':
        return True, "pickle_v2"

    # Pickle protocol 3
    if header[:2] == b'\x80\x03':
        return True, "pickle_v3"

    # Pickle protocol 4
    if header[:2] == b'\x80\x04':
        return True, "pickle_v4"

    # Pickle protocol 5
    if header[:2] == b'\x80\x05':
        return True, "pickle_v5"

    # Other pickle protocols (start with \x80)
    if header[:1] == b'\x80':
        return True, "pickle"

    # Invalid header
    return False, f"invalid_header:{header.hex()}"

# Try to import torch - this module should work even without torch
skip_torch = os.getenv("RINGRIFT_SKIP_TORCH_IMPORT", "").strip().lower()
skip_optional = os.getenv("RINGRIFT_SKIP_OPTIONAL_IMPORTS", "").strip().lower()
if skip_torch in ("1", "true", "yes", "on") or skip_optional in ("1", "true", "yes", "on"):
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]
else:
    try:
        import torch
        HAS_TORCH = True
    except Exception as exc:
        HAS_TORCH = False
        torch = None  # type: ignore[assignment]
        logger.debug("PyTorch import failed: %s", exc)


def safe_load_checkpoint(
    path: str | Path,
    *,
    map_location: str | None = "cpu",
    allow_unsafe: bool = True,
    warn_on_unsafe: bool = True,
    verify_checksum: bool = True,
    strict_checksum: bool = False,
    expected_board_type: str | None = None,
    expected_num_players: int | None = None,
) -> dict[str, Any]:
    """Safely load a PyTorch checkpoint with optional integrity verification.

    This function attempts to load checkpoints in the safest way possible:
    1. Optionally verifies SHA256 checksum against sidecar .sha256 file(s): the
       one next to the path and, for a link, the one next to its target
    2. First tries with weights_only=True (prevents arbitrary code execution)
    3. If that fails and allow_unsafe=True, falls back to weights_only=False
    4. Optionally validates embedded metadata against expected config (Mar 2026)

    Args:
        path: Path to the checkpoint file
        map_location: Device to map tensors to (default: "cpu")
        allow_unsafe: Whether to allow fallback to unsafe loading
        warn_on_unsafe: Whether to log a warning when using unsafe loading
        verify_checksum: Whether to verify SHA256 checksum (Dec 2025)
        strict_checksum: If True, raise error on checksum mismatch
        expected_board_type: If set, validate metadata board_type matches
        expected_num_players: If set, validate metadata num_players matches

    Returns:
        The loaded checkpoint dictionary

    Raises:
        ImportError: If PyTorch is not installed
        FileNotFoundError: If the checkpoint file doesn't exist
        InvalidCheckpointFormatError: If file has invalid magic bytes (Dec 2025)
        RuntimeError: If loading fails and allow_unsafe=False
        ModelCorruptionError: If verify_checksum=True and checksum mismatch
        ValueError: If metadata doesn't match expected config (Mar 2026)
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for checkpoint loading")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    # Dec 2025: Validate magic bytes before attempting torch.load()
    # This catches corrupted files early with a clear error message
    is_valid, format_type = validate_checkpoint_magic_bytes(path)
    if not is_valid:
        # Emit event for monitoring (best-effort)
        try:
            from app.coordination.event_emission_helpers import safe_emit_event
            safe_emit_event(
                "MODEL_CORRUPTED",
                {
                    "model_id": path.stem,
                    "model_path": str(path),
                    "corruption_type": f"invalid_format:{format_type}",
                },
                context="safe_load_checkpoint",
            )
        except (ImportError, RuntimeError, AttributeError, OSError):
            pass  # Best-effort event emission

        raise InvalidCheckpointFormatError(str(path), format_type)

    logger.debug(f"[ModelLoad] Checkpoint format: {format_type} for {path.name}")

    # Dec 2025: Optional SHA256 checksum verification
    # Mar 2026: Only verify against .sha256 SIDECAR files, not embedded metadata
    # checksums. Candidate models have stale embedded checksums from their
    # parent canonical model — the training process modifies weights but doesn't
    # update the embedded checksum. Sidecar files are only written by the
    # promotion controller after a model is verified.
    if verify_checksum:
        checksum_files = _checksum_files(path)
        if not checksum_files:
            resolved = str(path.resolve())
            with _WARNED_NO_CHECKSUM_LOCK:
                already_warned = resolved in _WARNED_NO_CHECKSUM
                if not already_warned:
                    _WARNED_NO_CHECKSUM.add(resolved)
            if not already_warned:
                logger.warning("[ModelIntegrity] No checksum file for %s, skipping sidecar verification", path)
        else:
            computed_digest = compute_model_checksum(path)
            for checksum_file, error in checksum_files:
                valid, _ = _verify_computed_checksum(
                    path,
                    computed_digest,
                    checksum_file=checksum_file,
                    strict=strict_checksum,
                )
                if not valid:
                    try:
                        from app.coordination.event_emission_helpers import safe_emit_event
                        safe_emit_event(
                            "MODEL_CORRUPTED",
                            {
                                "model_id": path.stem,
                                "model_path": str(path),
                                "corruption_type": "checksum_mismatch",
                            },
                            context="safe_load_checkpoint",
                        )
                    except (ImportError, RuntimeError, AttributeError, OSError):
                        pass
                    raise error(
                        f"Model checksum verification failed for {path} (checked against {checksum_file}). "
                        "The model file may be corrupted or tampered with."
                    )

    # Try safe loading first
    checkpoint = None
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as safe_error:
        if not allow_unsafe:
            raise RuntimeError(
                f"Failed to load checkpoint with weights_only=True: {safe_error}. "
                "Set allow_unsafe=True to allow unsafe loading."
            ) from safe_error

        # Fall back to unsafe loading for legacy checkpoints
        if warn_on_unsafe:
            logger.warning(
                "Loading checkpoint with weights_only=False (unsafe mode). "
                "This checkpoint may contain non-tensor data. Path: %s",
                path,
            )

        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            # Very old PyTorch versions don't support weights_only
            checkpoint = torch.load(path, map_location=map_location)

    # Mar 2026: Model Identity Contract — validate embedded metadata against
    # expected config to prevent wrong-model-loaded bugs (e.g., hex8_2p model
    # loaded for square8_4p evaluation).
    if expected_board_type or expected_num_players:
        raw_meta = checkpoint.get("_versioning_metadata") if isinstance(checkpoint, dict) else None
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_config = meta.get("config")
        config = raw_config if isinstance(raw_config, dict) else {}
        meta_board = config.get("board_type") or meta.get("board_type")
        meta_players = config.get("num_players")
        if meta_players is None:
            meta_players = meta.get("num_players")

        if expected_board_type and meta_board and meta_board != expected_board_type:
            raise ValueError(
                f"Model identity mismatch: expected board_type={expected_board_type} "
                f"but checkpoint has board_type={meta_board}. Path: {path}"
            )
        if expected_num_players and meta_players is not None and not isinstance(meta_players, bool):
            try:
                parsed_players = int(meta_players)
            except (TypeError, ValueError):
                logger.warning(
                    "[ModelIdentity] Unparseable num_players metadata %r in %s; ignoring.",
                    meta_players,
                    path,
                )
            else:
                if parsed_players != expected_num_players:
                    logger.warning(
                        f"[ModelIdentity] num_players mismatch: expected={expected_num_players}, "
                        f"checkpoint={parsed_players}. Path: {path}. "
                        "Proceeding (may be transfer learning)."
                    )

    return checkpoint


# =============================================================================
# Checkpoint Version Validation
# =============================================================================

# Current checkpoint schema version
# Increment when checkpoint format changes in breaking ways
CHECKPOINT_SCHEMA_VERSION = "2.0"

# Minimum compatible schema version for loading
CHECKPOINT_MIN_COMPATIBLE_VERSION = "1.0"


class CheckpointVersionError(Exception):
    """Raised when checkpoint version is incompatible."""
    pass


class CheckpointVersionWarning(UserWarning):
    """Warning for checkpoint version mismatches."""
    pass


def validate_checkpoint_version(
    checkpoint: dict[str, Any],
    *,
    expected_version: str | None = None,
    min_version: str | None = None,
    strict: bool = False,
    log_info: bool = True,
) -> dict[str, Any]:
    """Validate checkpoint version compatibility.

    Checks if a loaded checkpoint is compatible with the current version.
    This helps catch issues when loading old checkpoints with new code
    or vice versa.

    Args:
        checkpoint: Loaded checkpoint dictionary
        expected_version: If set, require exact version match
        min_version: If set, require version >= this (default: CHECKPOINT_MIN_COMPATIBLE_VERSION)
        strict: If True, raise error on version mismatch. If False, warn only.
        log_info: If True, log checkpoint version info

    Returns:
        The checkpoint dictionary (unchanged, for chaining)

    Raises:
        CheckpointVersionError: If strict=True and version is incompatible

    Example:
        checkpoint = safe_load_checkpoint("model.pt")
        validate_checkpoint_version(checkpoint, min_version="1.5")
    """
    import warnings

    # Get version from checkpoint (preserve explicit 0 rather than treating it as missing)
    raw_version = checkpoint.get("schema_version")
    if raw_version is None or raw_version == "":
        raw_version = checkpoint.get("version")
    ckpt_version = "unknown" if raw_version is None or raw_version == "" else raw_version
    ckpt_created = checkpoint.get("created_at") or checkpoint.get("timestamp") or "unknown"
    ckpt_model_class = checkpoint.get("model_class") or checkpoint.get("architecture") or "unknown"

    if log_info:
        logger.info(
            "[Checkpoint] Version: %s, Created: %s, Model: %s",
            ckpt_version, ckpt_created, ckpt_model_class
        )

    # If version is unknown, we can't validate
    if ckpt_version == "unknown":
        if strict:
            raise CheckpointVersionError(
                "Checkpoint has no version information. "
                "Cannot validate compatibility with strict=True."
            )
        logger.warning(
            "[Checkpoint] No version information found. "
            "This checkpoint may be from an older version."
        )
        return checkpoint

    # Parse version for comparison
    try:
        ckpt_parts = _parse_version(ckpt_version)
    except ValueError:
        if strict:
            raise CheckpointVersionError(f"Invalid checkpoint version format: {ckpt_version}")
        logger.warning(f"[Checkpoint] Invalid version format: {ckpt_version}")
        return checkpoint

    # Check exact version match if requested
    if expected_version is not None:
        expected_parts = _parse_version(expected_version)
        if ckpt_parts != expected_parts:
            msg = (
                f"Checkpoint version mismatch: expected {expected_version}, "
                f"got {ckpt_version}"
            )
            if strict:
                raise CheckpointVersionError(msg)
            warnings.warn(msg, CheckpointVersionWarning)
            logger.warning(f"[Checkpoint] {msg}")

    # Check minimum version
    min_ver = min_version or CHECKPOINT_MIN_COMPATIBLE_VERSION
    min_parts = _parse_version(min_ver)
    if ckpt_parts < min_parts:
        msg = (
            f"Checkpoint version {ckpt_version} is older than minimum "
            f"compatible version {min_ver}. Loading may fail or produce "
            "incorrect results."
        )
        if strict:
            raise CheckpointVersionError(msg)
        warnings.warn(msg, CheckpointVersionWarning)
        logger.warning(f"[Checkpoint] {msg}")

    return checkpoint


def _parse_version(version_str: str | int | float) -> tuple[int, ...]:
    """Parse version string (or numeric version) to tuple of integers for comparison.

    Args:
        version_str: Version like "1.0", "2.1.3", 2, or 2.0

    Returns:
        Tuple of integers, e.g., (2, 1, 3)

    Raises:
        ValueError: If version is invalid
    """
    if isinstance(version_str, bool):
        raise ValueError(f"Boolean is not a valid version: {version_str!r}")
    if isinstance(version_str, int):
        normalized = str(version_str)
    elif isinstance(version_str, float):
        if not math.isfinite(version_str):
            raise ValueError(f"Non-finite float is not a valid version: {version_str!r}")
        normalized = str(version_str)
    elif isinstance(version_str, str):
        normalized = version_str.strip()
    else:
        raise ValueError(f"Unsupported version type: {type(version_str).__name__}")
    if not normalized:
        raise ValueError("Empty version string")
    parts = normalized.split(".")
    parsed = tuple(int(p) for p in parts)
    if any(p < 0 for p in parsed):
        raise ValueError(f"Negative version component in {version_str!r}")
    return parsed


def add_checkpoint_metadata(
    checkpoint: dict[str, Any],
    *,
    model_class: str | None = None,
    board_type: str | None = None,
    num_players: int | None = None,
    training_config: dict | None = None,
) -> dict[str, Any]:
    """Add version and metadata to a checkpoint before saving.

    This should be called before saving a checkpoint to ensure
    it contains version information for future compatibility checks.

    Args:
        checkpoint: Checkpoint dictionary to augment
        model_class: Name of the model class (e.g., "RingRiftCNN_v4")
        board_type: Board type string (e.g., "square8", "hexagonal")
        num_players: Number of players the model was trained for
        training_config: Optional training configuration dict

    Returns:
        Augmented checkpoint dictionary

    Example:
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        checkpoint = add_checkpoint_metadata(
            checkpoint,
            model_class="RingRiftCNN_v4",
            board_type="square8",
            num_players=2,
        )
        save_checkpoint_safe(checkpoint, "model.pt")
    """
    from datetime import datetime

    checkpoint["schema_version"] = CHECKPOINT_SCHEMA_VERSION
    checkpoint["created_at"] = datetime.now().isoformat()

    if model_class is not None:
        checkpoint["model_class"] = model_class
    if board_type is not None:
        checkpoint["board_type"] = board_type
    if num_players is not None:
        checkpoint["num_players"] = num_players
    if training_config is not None:
        checkpoint["training_config"] = training_config

    return checkpoint


def get_checkpoint_info(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Extract metadata from a checkpoint.

    Args:
        checkpoint: Loaded checkpoint dictionary

    Returns:
        Dictionary with checkpoint metadata:
        - schema_version: Version string or "unknown"
        - created_at: Creation timestamp or "unknown"
        - model_class: Model class name or "unknown"
        - board_type: Board type or "unknown"
        - num_players: Number of players or None
        - has_optimizer: Whether optimizer state is present
        - has_scheduler: Whether scheduler state is present
        - has_training_config: Whether training config is present
        - keys: List of top-level keys in checkpoint
    """
    return {
        "schema_version": checkpoint.get("schema_version") or checkpoint.get("version") or "unknown",
        "created_at": checkpoint.get("created_at") or checkpoint.get("timestamp") or "unknown",
        "model_class": checkpoint.get("model_class") or checkpoint.get("architecture") or "unknown",
        "board_type": checkpoint.get("board_type") or "unknown",
        "num_players": checkpoint.get("num_players"),
        "has_optimizer": "optimizer_state_dict" in checkpoint or "optimizer" in checkpoint,
        "has_scheduler": "scheduler_state_dict" in checkpoint or "scheduler" in checkpoint,
        "has_training_config": "training_config" in checkpoint,
        "keys": list(checkpoint.keys()),
    }


def load_state_dict_only(
    path: str | Path,
    *,
    map_location: str | None = "cpu",
) -> dict[str, Any]:
    """Load only the state_dict from a checkpoint (safest mode).

    This is the safest way to load model weights - it only loads the
    state_dict and ignores any other data in the checkpoint.

    Args:
        path: Path to the checkpoint file
        map_location: Device to map tensors to

    Returns:
        The model state_dict

    Raises:
        KeyError: If the checkpoint doesn't contain a state_dict
    """
    checkpoint = safe_load_checkpoint(
        path,
        map_location=map_location,
        allow_unsafe=True,  # May need for legacy checkpoints
        warn_on_unsafe=False,  # We're only extracting state_dict anyway
    )

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        elif "model" in checkpoint:
            return checkpoint["model"]
        else:
            # Assume the whole dict is the state_dict
            return checkpoint
    else:
        raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")


def save_checkpoint_safe(
    checkpoint: dict[str, Any],
    path: str | Path,
    *,
    use_new_format: bool = True,
) -> None:
    """Save a checkpoint in a secure format.

    Args:
        checkpoint: The checkpoint dictionary to save
        path: Path to save the checkpoint
        use_new_format: If True, use torch.save with _use_new_zipfile_serialization
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for checkpoint saving")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with atomic_write(path, mode="wb") as f:
        if use_new_format:
            torch.save(checkpoint, f, _use_new_zipfile_serialization=True)
        else:
            torch.save(checkpoint, f)


# =============================================================================
# Device Detection and Management (Canonical Implementation)
# =============================================================================
#
# This is the canonical implementation for device detection across the codebase.
# Other modules should import from here:
#   from app.utils.torch_utils import get_device, get_device_info
#
# This consolidates duplicate implementations from:
# - app/ai/gpu_batch.py (deprecated, delegates here)
# - app/ai/gpu_kernels.py (deprecated, delegates here)
# - app/training/utils.py (deprecated, delegates here)
# - app/training/train_setup.py (uses local_rank variant)
# =============================================================================


def force_cpu_inference() -> bool:
    """Match the CPU override used by the neural checkpoint loader."""
    return os.getenv("RINGRIFT_FORCE_CPU", "").strip().lower() in {"1", "true", "yes", "on"}


def cuda_tree_enabled() -> bool:
    """The tensor search supports CUDA or CPU, including on MPS hosts."""
    return HAS_TORCH and not force_cpu_inference() and torch.cuda.is_available()


def get_device(
    prefer_gpu: bool = True,
    device_id: int | None = None,
    local_rank: int = -1,
) -> Any:
    """Get the best available compute device (canonical implementation).

    This is the consolidated device detection function. It supports:
    - CUDA (NVIDIA GPUs) with device selection
    - MPS (Apple Silicon)
    - CPU fallback
    - Distributed training (local_rank)

    Priority order when prefer_gpu=True:
    1. CUDA with specified device_id or local_rank
    2. MPS (Apple Silicon)
    3. CPU (fallback)

    Args:
        prefer_gpu: Whether to prefer GPU over CPU
        device_id: Specific CUDA device ID to use (ignored for MPS/CPU)
        local_rank: Local rank for distributed training (-1 for single GPU).
                    If >= 0, overrides device_id.

    Returns:
        torch.device for the selected compute device

    Example:
        # Simple usage - auto-detect best device
        device = get_device()

        # Force CPU
        device = get_device(prefer_gpu=False)

        # Specific GPU
        device = get_device(device_id=1)

        # Distributed training
        device = get_device(local_rank=int(os.environ.get('LOCAL_RANK', -1)))
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for device detection")

    # Distributed training takes precedence
    if local_rank >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")

    if prefer_gpu and not force_cpu_inference():
        if torch.cuda.is_available():
            cuda_id = device_id if device_id is not None else 0
            device = torch.device(f"cuda:{cuda_id}")
            try:
                props = torch.cuda.get_device_properties(cuda_id)
                logger.debug(
                    "Using CUDA device %d: %s (%.1fGB)",
                    cuda_id, props.name, props.total_memory / 1024**3
                )
            except RuntimeError:
                pass  # Logging is optional
            return device

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.debug("Using MPS (Apple Silicon)")
            return torch.device("mps")

    logger.debug("Using CPU")
    return torch.device("cpu")


def get_device_info() -> dict[str, Any]:
    """Get information about available compute devices.

    Returns:
        Dictionary with device information including:
        - cuda_available: bool
        - cuda_device_count: int
        - cuda_devices: list of device info dicts (if CUDA available)
        - mps_available: bool
        - recommended_device: str ('cuda', 'mps', or 'cpu')
        - torch_available: bool

    Example:
        info = get_device_info()
        if info['cuda_available']:
            print(f"Found {info['cuda_device_count']} CUDA devices")
            for dev in info['cuda_devices']:
                print(f"  GPU {dev['id']}: {dev['name']} ({dev['memory_gb']:.1f}GB)")
    """
    info: dict[str, Any] = {
        "torch_available": HAS_TORCH,
        "cuda_available": False,
        "cuda_device_count": 0,
        "mps_available": False,
        "recommended_device": "cpu",
    }

    if not HAS_TORCH:
        return info

    info["cuda_available"] = torch.cuda.is_available()
    info["cuda_device_count"] = torch.cuda.device_count() if info["cuda_available"] else 0
    info["mps_available"] = (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )

    if info["cuda_available"]:
        info["recommended_device"] = "cuda"
        info["cuda_devices"] = []
        for i in range(info["cuda_device_count"]):
            try:
                props = torch.cuda.get_device_properties(i)
                info["cuda_devices"].append({
                    "id": i,
                    "name": props.name,
                    "memory_gb": props.total_memory / 1024**3,
                    "compute_capability": f"{props.major}.{props.minor}",
                    "multi_processor_count": props.multi_processor_count,
                })
            except RuntimeError:
                info["cuda_devices"].append({"id": i, "name": "Unknown", "memory_gb": 0})
    elif info["mps_available"]:
        info["recommended_device"] = "mps"

    return info
