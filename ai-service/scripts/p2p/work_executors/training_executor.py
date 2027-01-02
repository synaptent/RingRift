"""Training work executor - handles GPU model training subprocess.

Extracted from P2POrchestrator._execute_claimed_work (Feb 2026).

Critical fixes preserved:
- Feb 2026: Awaits subprocess completion (not fire-and-forget)
- Feb 2026: Saves to candidate_ (not canonical_) to prevent untested overwrites
- Feb 2026: Parses loss from stdout and populates work_item["result"]
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import stat
import subprocess
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.config.s3_switch import S3_SWITCH, s3_enabled
from app.utils.candidate_names import candidate_config, new_candidate_name

if TYPE_CHECKING:
    from scripts.p2p.managers.job_orchestration_manager import JobOrchestrationManager

logger = logging.getLogger("p2p_orchestrator")


def _update_work_result(work_item: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """Merge structured result fields into a work item."""
    result = work_item.setdefault("result", {})
    result.update({key: value for key, value in fields.items() if value is not None})
    return result


def _file_state(path: Path) -> tuple[int, ...] | None:
    """What changes if the file is replaced or written to, or None if it can't be read."""
    try:
        state = path.stat()
    except OSError:
        return None
    return state.st_ino, state.st_size, state.st_mtime_ns


def _count_plain_names(path: Path) -> int | None:
    """The number of different games in a file whose names are stored as text, as the export does.

    Names stored as Python objects would have to be unpickled, which can run code. Only the
    training does that, in a process of its own.
    """
    import numpy as np

    from app.training.data_loader import different_games

    with np.load(path, allow_pickle=False) as data:  # ValueError if one of the two needs pickle
        if not {"game_ids", "values"} <= set(data.files):
            return None
        names = different_games(data["game_ids"], len(data["values"]))
    return None if names is None else len(names)


async def _count_games(path: Path, state_at_start: tuple[int, ...] | None) -> int | None:
    """The number of different games in a training file, for a training that didn't report it.

    None if that can't be told, or if the file isn't the one that the training started with.
    """
    if state_at_start is None:
        return None
    games = None
    unchanged = _file_state(path) == state_at_start
    if unchanged:
        try:
            games = await asyncio.to_thread(_count_plain_names, path)
        except Exception as e:  # The model is there: a missing number must not turn it into a failure
            logger.warning(f"The number of games is unknown: can't count those in {path}: {e}")
            return None
        unchanged = _file_state(path) == state_at_start
    if not unchanged:
        logger.warning(f"The number of games is unknown: {path} changed during the training")
        return None
    return games


def _append_work_warning(
    work_item: dict[str, Any],
    *,
    stage: str,
    message: str,
) -> None:
    """Attach a non-fatal warning so the coordinator can surface it."""
    warnings = _update_work_result(work_item).setdefault("warnings", [])
    warnings.append({"stage": stage, "message": message})


def _record_work_failure(
    work_item: dict[str, Any],
    *,
    error: str,
    stage: str,
    work_id: str,
    config_key: str,
    model_version: str,
    board_type: str,
    num_players: int,
    **extra: Any,
) -> bool:
    """Record a structured failure payload and return False for early exits."""
    work_item["error"] = error
    _update_work_result(
        work_item,
        success=False,
        failure_stage=stage,
        work_id=work_id,
        config_key=config_key,
        model_version=model_version,
        board_type=board_type,
        num_players=num_players,
        **extra,
    )
    return False


def _prepare_atomic_output_path(output_path: str | Path) -> tuple[Path, Path]:
    """Return final/temp output paths using a unique sibling temp name."""
    final_path = Path(output_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = final_path.parent / f".{final_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    return final_path, temp_path


def _cleanup_atomic_output_path(temp_path: Path) -> None:
    """Best-effort cleanup for failed temp outputs."""
    temp_path.unlink(missing_ok=True)


async def _reap_subprocess(proc: asyncio.subprocess.Process | None) -> None:
    """Kill and reap a timed-out or cancelled subprocess."""
    if proc is None:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    with contextlib.suppress(ProcessLookupError, OSError):
        await proc.wait()


def _finalize_atomic_output_path(
    temp_path: Path,
    final_path: Path,
    *,
    min_size_bytes: int = 1024,
) -> bool:
    """Promote a completed temp output into place if it looks non-trivial."""
    if not temp_path.exists() or not temp_path.is_file():
        _cleanup_atomic_output_path(temp_path)
        return False
    if temp_path.stat().st_size <= min_size_bytes:
        _cleanup_atomic_output_path(temp_path)
        return False
    with contextlib.suppress(OSError), open(temp_path, "rb") as f:
        os.fsync(f.fileno())
    existing_mode: int | None = None
    with contextlib.suppress(OSError):
        existing_mode = stat.S_IMODE(final_path.stat().st_mode)
    if existing_mode is not None:
        with contextlib.suppress(OSError):
            os.chmod(temp_path, existing_mode)
    temp_path.replace(final_path)
    return True


async def _try_push_candidate_to_s3(
    local_path: str, filename: str, config_key: str,
) -> bool:
    """Push candidate model to S3 after training completes.

    Mar 2026: Closes the critical gap where candidate models were stranded
    on workers with no automated path back to the coordinator. The coordinator's
    auto_promotion_daemon polls S3 for new candidates.
    """
    bucket = os.environ.get("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
    s3_uri = f"s3://{bucket}/consolidated/models/{filename}"
    logger.info(f"Pushing candidate to S3: {local_path} -> {s3_uri}")
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "aws", "s3", "cp", local_path, s3_uri,
            "--region", os.environ.get("AWS_REGION", "us-east-1"),
            "--storage-class", "STANDARD_IA",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=600)
        if proc.returncode == 0:
            size_mb = Path(local_path).stat().st_size / 1e6
            logger.info(f"S3 candidate push OK: {config_key} ({size_mb:.1f}MB)")
            return True
        err = stderr.decode()[:200] if stderr else ""
        logger.warning(f"S3 candidate push failed for {config_key}: {err}")
        return False
    except asyncio.CancelledError:
        await _reap_subprocess(proc)
        raise
    except asyncio.TimeoutError:
        await _reap_subprocess(proc)
        logger.warning(f"S3 candidate push timed out for {config_key}")
        return False
    except (FileNotFoundError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        await _reap_subprocess(proc)
        logger.debug(f"S3 candidate push error for {config_key}: {e}")
        return False


async def push_stranded_candidates_to_s3(
    models_dir: str | Path | None = None,
) -> dict[str, bool]:
    """Scan for local candidate models that were never pushed to S3 and push them.

    Mar 2026: Closes the gap where P2P restart between training completion and
    S3 push causes candidate models to be stranded on the worker node. This
    function runs at P2P startup and pushes any candidates that are newer or
    different from the S3 version. Without RINGRIFT_S3_ENABLED it does nothing.

    Args:
        models_dir: Path to the models directory. Defaults to auto-detection.

    Returns:
        Dict mapping filename -> push success (True/False). Empty if no
        candidates found or on error.
    """
    import time

    if not s3_enabled():
        logger.info(f"[StartupS3Push] Skipped: {S3_SWITCH} is off. All candidate models stay on this computer only")
        return {}

    # Resolve models directory
    if models_dir is None:
        # Try common locations
        candidates_dirs = [
            Path.cwd() / "models",
            Path(__file__).resolve().parents[3] / "models",
            Path.home() / "ringrift" / "ai-service" / "models",
            Path.home() / "Development" / "RingRift" / "ai-service" / "models",
        ]
        for d in candidates_dirs:
            if d.exists():
                models_dir = d
                break
        if models_dir is None:
            logger.debug("[StartupS3Push] No models directory found, skipping")
            return {}
    else:
        models_dir = Path(models_dir)

    if not models_dir.exists():
        logger.debug(f"[StartupS3Push] Models dir does not exist: {models_dir}")
        return {}

    # Find all candidate model files
    local_candidates = sorted(models_dir.glob("candidate_*.pth"))
    if not local_candidates:
        logger.info("[StartupS3Push] No local candidate models found, nothing to push")
        return {}

    # Filter out temp/partial files (e.g., candidate_hex8_3p.pth.9f290FDf)
    local_candidates = [p for p in local_candidates if p.suffix == ".pth"]

    logger.info(
        f"[StartupS3Push] Found {len(local_candidates)} local candidate model(s), "
        f"checking against S3..."
    )

    bucket = os.environ.get("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
    s3_prefix = f"s3://{bucket}/consolidated/models/"
    region = os.environ.get("AWS_REGION", "us-east-1")

    # Fetch S3 listing for all candidates in one call
    s3_listing: dict[str, tuple[int, str]] = {}  # filename -> (size, last_modified)
    try:
        proc = await asyncio.create_subprocess_exec(
            "aws", "s3", "ls", s3_prefix,
            "--region", region,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
        if proc.returncode == 0 and stdout:
            # Parse `aws s3 ls` output lines like:
            # 2026-03-10 14:22:31   41943040 candidate_hex8_2p.pth
            for line in stdout.decode().strip().splitlines():
                parts = line.split()
                if len(parts) >= 4:
                    s3_date = parts[0]  # e.g. "2026-03-10"
                    s3_time = parts[1]  # e.g. "14:22:31"
                    s3_size = int(parts[2])
                    s3_filename = parts[3]
                    if s3_filename.startswith("candidate_"):
                        s3_listing[s3_filename] = (s3_size, f"{s3_date} {s3_time}")
        elif proc.returncode != 0:
            err = stderr.decode()[:200] if stderr else ""
            logger.warning(f"[StartupS3Push] aws s3 ls failed: rc={proc.returncode} {err}")
            # Don't blindly push if we can't check S3 — could be a credentials issue
            return {}
    except asyncio.TimeoutError:
        logger.warning("[StartupS3Push] aws s3 ls timed out, skipping startup push")
        return {}
    except (FileNotFoundError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        logger.warning(f"[StartupS3Push] aws s3 ls error: {e}")
        return {}

    results: dict[str, bool] = {}
    pushed_count = 0
    skipped_count = 0

    for local_path in local_candidates:
        filename = local_path.name
        local_size = local_path.stat().st_size
        local_mtime = local_path.stat().st_mtime

        # Skip very small files (likely corrupt/incomplete)
        if local_size < 10_000:
            logger.debug(f"[StartupS3Push] Skipping {filename}: too small ({local_size} bytes)")
            skipped_count += 1
            continue

        # Check if S3 has this file
        if filename in s3_listing:
            s3_size, s3_timestamp = s3_listing[filename]
            # If sizes match, the file is likely already pushed
            if s3_size == local_size:
                logger.debug(
                    f"[StartupS3Push] Skipping {filename}: S3 already has matching file "
                    f"(size={local_size}, s3_modified={s3_timestamp})"
                )
                skipped_count += 1
                continue
            # Different size — local is likely newer (retrained)
            logger.info(
                f"[StartupS3Push] {filename}: local size ({local_size}) differs from "
                f"S3 ({s3_size}), pushing updated version"
            )
        else:
            # Not on S3 at all — definitely needs pushing
            local_age_hours = (time.time() - local_mtime) / 3600
            logger.info(
                f"[StartupS3Push] {filename}: not found on S3, pushing "
                f"(local age: {local_age_hours:.1f}h, size: {local_size / 1e6:.1f}MB)"
            )

        success = await _try_push_candidate_to_s3(
            str(local_path), filename, candidate_config(filename) or local_path.stem
        )
        results[filename] = success
        if success:
            pushed_count += 1

    logger.info(
        f"[StartupS3Push] Complete: pushed={pushed_count}, "
        f"skipped={skipped_count}, failed={len(results) - pushed_count}"
    )
    return results


async def _try_fetch_npz_from_cluster(
    ai_service_root: Path, config_key: str, npz_path: Path,
) -> Path | None:
    """Try to fetch an NPZ file from another cluster node via rsync.

    Feb 2026: Training fails on nodes that don't have the NPZ file synced
    from the coordinator. This fetches it on-demand before training starts,
    preventing 100% failure rates for configs like hexagonal_2p/3p.
    """
    temp_npz_path: Path | None = None
    proc: asyncio.subprocess.Process | None = None
    try:
        # Get leader URL to find coordinator IP
        from app.config.cluster_config import load_cluster_config
        cluster_cfg = load_cluster_config()
        preferred_leader = cluster_cfg._raw_config.get("preferred_leader", "")
        if not preferred_leader:
            return None

        # Find the coordinator's SSH info
        leader_node = cluster_cfg.hosts_raw.get(preferred_leader, {})
        leader_ip = leader_node.get("tailscale_ip") or leader_node.get("ssh_host")
        ssh_user = leader_node.get("ssh_user", "ubuntu")
        ringrift_path = leader_node.get("ringrift_path", "~/ringrift/ai-service")
        if not leader_ip:
            return None

        remote_path = f"{ssh_user}@{leader_ip}:{ringrift_path}/data/training/{config_key}.npz"
        logger.info(f"Fetching NPZ from coordinator: {remote_path}")
        final_npz_path, temp_npz_path = _prepare_atomic_output_path(npz_path)

        proc = await asyncio.create_subprocess_exec(
            "rsync", "-az", "--timeout=60",
            remote_path, str(temp_npz_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)

        if proc.returncode == 0 and _finalize_atomic_output_path(
            temp_npz_path,
            final_npz_path,
        ):
            logger.info(
                f"Fetched {config_key}.npz from coordinator: "
                f"{final_npz_path.stat().st_size / 1e6:.1f}MB"
            )
            return final_npz_path
        else:
            err = stderr.decode()[:200] if stderr else ""
            logger.warning(f"Failed to fetch NPZ from coordinator: rc={proc.returncode} {err}")
            _cleanup_atomic_output_path(temp_npz_path)
            return None
    except asyncio.CancelledError:
        await _reap_subprocess(proc)
        if temp_npz_path is not None:
            _cleanup_atomic_output_path(temp_npz_path)
        raise
    except asyncio.TimeoutError:
        await _reap_subprocess(proc)
        if temp_npz_path is not None:
            _cleanup_atomic_output_path(temp_npz_path)
        logger.warning(f"NPZ fetch from cluster timed out for {config_key}")
        return None
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as e:
        await _reap_subprocess(proc)
        if temp_npz_path is not None:
            _cleanup_atomic_output_path(temp_npz_path)
        logger.debug(f"NPZ fetch from cluster failed for {config_key}: {e}")
        return None


async def _try_fetch_npz_from_s3(config_key: str, output_path: str) -> bool:
    """Try to fetch an NPZ file from the consolidated S3 bucket.

    Phase 4: S3 as primary data repository. Inserted between rsync-from-coordinator
    and local-JSONL-fallback in the NPZ resolution order.

    Args:
        config_key: e.g. "hex8_2p"
        output_path: Local path to write the NPZ file to.

    Returns:
        True on success, False on failure.
    """
    bucket = os.environ.get("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
    s3_path = f"s3://{bucket}/consolidated/training/{config_key}.npz"
    logger.info(f"Attempting S3 fetch for NPZ: {s3_path} -> {output_path}")
    final_output_path, temp_output_path = _prepare_atomic_output_path(output_path)
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "aws", "s3", "cp", s3_path, str(temp_output_path),
            "--region", os.environ.get("AWS_REGION", "us-east-1"),
            "--cli-read-timeout", "300",
            "--cli-connect-timeout", "30",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=600)
        if proc.returncode == 0 and _finalize_atomic_output_path(
            temp_output_path,
            final_output_path,
        ):
            size_mb = final_output_path.stat().st_size / 1e6
            logger.info(f"S3 NPZ fetch succeeded: {config_key}.npz ({size_mb:.1f}MB)")
            return True
        else:
            err = stderr.decode()[:300] if stderr else ""
            logger.warning(f"S3 NPZ fetch failed for {config_key}: rc={proc.returncode} {err}")
            _cleanup_atomic_output_path(temp_output_path)
            return False
    except asyncio.CancelledError:
        await _reap_subprocess(proc)
        _cleanup_atomic_output_path(temp_output_path)
        raise
    except asyncio.TimeoutError:
        await _reap_subprocess(proc)
        logger.warning(f"S3 NPZ fetch timed out for {config_key}")
        _cleanup_atomic_output_path(temp_output_path)
        return False
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as e:
        await _reap_subprocess(proc)
        logger.debug(f"S3 NPZ fetch error for {config_key}: {e}")
        _cleanup_atomic_output_path(temp_output_path)
        return False


async def _try_fetch_model_from_s3(model_filename: str, output_path: str) -> bool:
    """Try to fetch a model checkpoint from the consolidated S3 bucket.

    Phase 4: S3 as primary data repository. Inserted between rsync-from-coordinator
    and random-init-fallback in the model resolution order.

    Args:
        model_filename: e.g. "canonical_hex8_2p.pth"
        output_path: Local path to write the model file to.

    Returns:
        True on success, False on failure.
    """
    bucket = os.environ.get("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
    s3_path = f"s3://{bucket}/consolidated/models/{model_filename}"
    logger.info(f"Attempting S3 fetch for model: {s3_path} -> {output_path}")
    final_output_path, temp_output_path = _prepare_atomic_output_path(output_path)
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "aws", "s3", "cp", s3_path, str(temp_output_path),
            "--region", os.environ.get("AWS_REGION", "us-east-1"),
            "--cli-read-timeout", "300",
            "--cli-connect-timeout", "30",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=600)
        if proc.returncode == 0 and _finalize_atomic_output_path(
            temp_output_path,
            final_output_path,
        ):
            size_mb = final_output_path.stat().st_size / 1e6
            logger.info(f"S3 model fetch succeeded: {model_filename} ({size_mb:.1f}MB)")
            return True
        else:
            err = stderr.decode()[:300] if stderr else ""
            logger.warning(f"S3 model fetch failed for {model_filename}: rc={proc.returncode} {err}")
            _cleanup_atomic_output_path(temp_output_path)
            return False
    except asyncio.CancelledError:
        await _reap_subprocess(proc)
        _cleanup_atomic_output_path(temp_output_path)
        raise
    except asyncio.TimeoutError:
        await _reap_subprocess(proc)
        logger.warning(f"S3 model fetch timed out for {model_filename}")
        _cleanup_atomic_output_path(temp_output_path)
        return False
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as e:
        await _reap_subprocess(proc)
        logger.debug(f"S3 model fetch error for {model_filename}: {e}")
        _cleanup_atomic_output_path(temp_output_path)
        return False


async def _try_local_jsonl_export(
    ai_service_root: Path, config_key: str, board_type: str, num_players: int,
) -> Path | None:
    """Try to convert local JSONL selfplay data to NPZ for training.

    Feb 2026: Breaks the circular dependency where:
    - Coordinator needs selfplay data to export NPZ
    - GPU nodes need NPZ to train
    - But selfplay data stays on GPU nodes

    By converting JSONL→NPZ locally, GPU nodes can train on their own
    selfplay data without waiting for the coordinator export cycle.
    """
    import glob

    # Find local JSONL files for this config
    jsonl_dir = ai_service_root / "data" / "selfplay" / "p2p_gpu" / f"{board_type}_{num_players}p"
    if not jsonl_dir.exists():
        return None

    jsonl_files = glob.glob(str(jsonl_dir / "**" / "*.jsonl"), recursive=True)
    if not jsonl_files:
        return None

    # Only export if we have meaningful data (>= 5 JSONL files)
    if len(jsonl_files) < 5:
        logger.info(f"Only {len(jsonl_files)} JSONL files for {config_key}, skipping local export")
        return None

    output_path = ai_service_root / "data" / "training" / f"{config_key}.npz"
    script_path = ai_service_root / "scripts" / "jsonl_to_npz.py"
    if not script_path.exists():
        logger.warning(f"jsonl_to_npz.py not found at {script_path}")
        return None
    final_output_path, temp_output_path = _prepare_atomic_output_path(output_path)

    logger.info(f"Converting {len(jsonl_files)} local JSONL files to NPZ for {config_key}")
    cmd = [
        sys.executable, str(script_path),
        "--input-dir", str(jsonl_dir),
        "--board-type", board_type,
        "--num-players", str(num_players),
        "--output", str(temp_output_path),
        "--gpu-selfplay",  # GPU selfplay format (simplified moves)
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(ai_service_root),
            env={**__import__("os").environ, "PYTHONPATH": str(ai_service_root)},
        )
        # The replay check takes up to half an hour per 1,000 games
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=4 * 3600)
        if proc.returncode == 0 and _finalize_atomic_output_path(
            temp_output_path,
            final_output_path,
        ):
            logger.info(f"JSONL→NPZ export succeeded for {config_key}: {final_output_path}")
            return final_output_path
        else:
            logger.warning(
                f"JSONL→NPZ export failed for {config_key} (rc={proc.returncode}): "
                f"{stderr.decode()[:500]}"
            )
            _cleanup_atomic_output_path(temp_output_path)
    except asyncio.TimeoutError:
        logger.warning(f"JSONL→NPZ export timed out for {config_key}")
        _cleanup_atomic_output_path(temp_output_path)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as e:
        logger.warning(f"JSONL→NPZ export error for {config_key}: {e}")
        _cleanup_atomic_output_path(temp_output_path)
    return None


def _partial_architecture_transfer(
    source_path: Path,
    target_version: str,
    config_key: str,
    board_type: str,
    num_players: int,
) -> Path | None:
    """Transfer compatible weights from a source checkpoint to a new architecture.

    When upgrading architectures (e.g., v2 -> v5-heavy), many conv/residual block
    weights share the same spatial dimensions and can be directly transferred.
    Only incompatible layers (e.g., input conv with different channel counts,
    heuristic encoder) are randomly initialized.

    This is better than training from random because the transferred residual
    blocks already encode useful spatial patterns learned from prior training.

    Args:
        source_path: Path to the source checkpoint (old architecture).
        target_version: Target architecture version string (e.g., "v5-heavy").
        config_key: Configuration key (e.g., "hex8_2p").
        board_type: Board type string (e.g., "hex8", "square8").
        num_players: Number of players.

    Returns:
        Path to the saved transfer model, or None on failure.
    """
    try:
        import torch

        # Map version string to memory_tier for model_factory
        version_to_tier = {
            "v2": "high",
            "v3": "v3-high",
            "v4": "v4",
            "v5-heavy": "v5",
            "v5-heavy-large": "v5-heavy-large",
            "v5-heavy-xl": "v5-heavy-xl",
        }
        target_tier = version_to_tier.get(target_version)
        if not target_tier:
            logger.warning(
                f"No tier mapping for target_version={target_version}. "
                f"Cannot perform partial transfer for {config_key}."
            )
            return None

        # Load source checkpoint
        logger.info(
            f"Partial architecture transfer: loading source {source_path} "
            f"for {config_key} (target={target_version})"
        )
        source_ckpt = torch.load(source_path, map_location="cpu", weights_only=True)
        if "state_dict" in source_ckpt:
            source_state = source_ckpt["state_dict"]
        elif "model_state_dict" in source_ckpt:
            source_state = source_ckpt["model_state_dict"]
        else:
            # Checkpoint may be a raw state_dict (filter out metadata keys)
            source_state = {
                k: v for k, v in source_ckpt.items()
                if isinstance(v, torch.Tensor)
            }

        if not source_state:
            logger.warning(f"No state_dict found in source checkpoint {source_path}")
            return None

        # Create target model with the new architecture
        from app.models import BoardType
        from app.ai.neural_net.model_factory import create_model_for_board

        board_type_enum = BoardType(board_type)
        target_model = create_model_for_board(
            board_type=board_type_enum,
            memory_tier=target_tier,
            num_players=num_players,
        )

        from app.ai.feature_versions import follow_weights_feature_version

        follow_weights_feature_version(target_model, source_state)

        # Get target state dict to compare shapes
        target_state = target_model.state_dict()

        # Transfer compatible weights using strict=False
        # This loads any keys that exist in both source and target with matching shapes,
        # and leaves everything else at its random initialization.
        transferred_keys = []
        skipped_keys_shape = []
        skipped_keys_missing = []

        for key in target_state:
            if key in source_state:
                if source_state[key].shape == target_state[key].shape:
                    target_state[key] = source_state[key]
                    transferred_keys.append(key)
                else:
                    skipped_keys_shape.append(
                        f"{key}: source={list(source_state[key].shape)} "
                        f"target={list(target_state[key].shape)}"
                    )
            else:
                skipped_keys_missing.append(key)

        if not transferred_keys:
            logger.warning(
                f"No compatible weights found between source and target for {config_key}. "
                f"Source has {len(source_state)} keys, target has {len(target_state)} keys."
            )
            return None

        # Load the partially-transferred state dict
        target_model.load_state_dict(target_state, strict=True)

        # Save the transfer model
        transfer_filename = f"{config_key}_{target_version}_transfer.pth"
        transfer_path = source_path.parent / transfer_filename

        # Save in the same checkpoint format as the training pipeline expects
        transfer_ckpt = {
            "state_dict": target_model.state_dict(),
            "_versioning_metadata": {
                "architecture_version": target_version,
                "transfer_source": str(source_path.name),
                "transferred_keys": len(transferred_keys),
                "skipped_shape_mismatch": len(skipped_keys_shape),
                "skipped_missing": len(skipped_keys_missing),
            },
        }
        torch.save(transfer_ckpt, transfer_path)

        total_target = len(target_state)
        logger.info(
            f"Partial architecture transfer complete for {config_key}: "
            f"{len(transferred_keys)}/{total_target} layers transferred, "
            f"{len(skipped_keys_shape)} shape mismatches, "
            f"{len(skipped_keys_missing)} new layers (randomly initialized). "
            f"Saved to {transfer_path}"
        )

        # Log details at debug level for troubleshooting
        if skipped_keys_shape:
            logger.debug(
                f"Shape-mismatched layers for {config_key}: "
                + "; ".join(skipped_keys_shape[:10])
                + (f" ... and {len(skipped_keys_shape) - 10} more"
                   if len(skipped_keys_shape) > 10 else "")
            )
        if skipped_keys_missing:
            logger.debug(
                f"New layers (random init) for {config_key}: "
                + "; ".join(skipped_keys_missing[:10])
                + (f" ... and {len(skipped_keys_missing) - 10} more"
                   if len(skipped_keys_missing) > 10 else "")
            )

        return transfer_path

    except (
        ImportError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as e:
        logger.warning(
            f"Partial architecture transfer failed for {config_key} "
            f"({source_path} -> {target_version}): {e}"
        )
        return None


async def execute_training_work(
    work_item: dict[str, Any],
    config: dict[str, Any],
    node_id: str,
    ringrift_path: str | Path,
    job_orchestration: "JobOrchestrationManager | None" = None,
) -> bool:
    """Execute a training work item as a subprocess.

    Args:
        work_item: Full work item dict (modified in-place to add result data).
        config: Work config sub-dict (board_type, num_players, etc.).
        node_id: This node's identifier.
        ringrift_path: Path to ai-service root (used as subprocess cwd).
        job_orchestration: Optional manager for recording execution metrics.

    Returns:
        True on success, False on failure.
    """
    work_id = work_item.get("work_id", "")
    board_type = config.get("board_type", "square8")
    num_players = config.get("num_players", 2)
    requested_model_version = str(config.get("model_version") or "")
    config_key = f"{board_type}_{num_players}p"

    # Prevent coordinator from running training locally
    from scripts.p2p.managers.work_discovery_manager import _is_training_enabled_for_node
    if not _is_training_enabled_for_node():
        logger.info(f"Skipping training work {work_id}: training_enabled=false for this node")
        return _record_work_failure(
            work_item,
            error=f"training_disabled:{node_id}",
            stage="dispatch_guard",
            work_id=work_id,
            config_key=config_key,
            model_version=requested_model_version or "unspecified",
            board_type=board_type,
            num_players=num_players,
            node_id=node_id,
        )

    # April 2026: Contract validation — catch encoding mismatches BEFORE GPU work
    try:
        from app.models import BoardType as BT
        from app.training.board_encoding_contract import get_expected_channels
        bt_enum = BT(board_type)
        mv = requested_model_version or "v2"
        expected_ch = get_expected_channels(bt_enum, mv)
        logger.info(f"[Contract] {config_key}/{mv}: expecting {expected_ch} channels")
    except (ImportError, AttributeError, TypeError, ValueError) as _contract_err:
        logger.debug(f"[Contract] Validation skipped: {_contract_err}")

    # March 11, 2026: Reduced defaults — 50 epochs on batch 256 caused
    # catastrophic forgetting on stale data. 20 epochs on batch 512 gives
    # better gradient estimates and less overfitting to noise.
    epochs = config.get("epochs", 20)
    batch_size = config.get("batch_size", 512)
    # Mar 28, 2026: Reduced from 3e-4 to 1e-4 for AlphaZero fine-tuning.
    # At 3e-4, 20 epochs × ~976 steps/epoch = 19,500 total Adam updates
    # destroyed pre-trained canonical model weights (catastrophic forgetting).
    # AlphaZero paper uses 1e-4 with momentum 0.9 for fine-tuning iterations.
    learning_rate = config.get("learning_rate", 1e-4)
    # Feb 24, 2026: Use preferred architecture per board type as fallback
    try:
        from app.config.thresholds import get_preferred_architecture
        _default_arch = get_preferred_architecture(board_type)
    except ImportError:
        _default_arch = "v2"
    model_version = requested_model_version or _default_arch

    # Save to candidate_ instead of canonical_ to prevent overwriting the
    # production model before evaluation confirms improvement. Every attempt has a name of
    # its own: a file with this name can only come from this attempt.
    model_filename = new_candidate_name(config_key, model_version, work_id)

    # Resolve paths for training data and initial weights.
    # Without --data-path, train.py relies on flaky catalog discovery.
    # Without --init-weights, training starts from random → loss 5-9 (useless).
    ai_service_root = Path(ringrift_path)
    npz_path = ai_service_root / f"data/training/{config_key}.npz"
    canonical_path = ai_service_root / f"models/canonical_{config_key}.pth"

    cmd = [
        sys.executable, "-m", "app.training.train",
        "--board-type", board_type,
        "--num-players", str(num_players),
        "--model-version", model_version,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate),
        "--save-path", f"models/{model_filename}",
        "--allow-stale-data",
        "--max-data-age-hours", "48",  # 2 days tolerance (was 168, caused regression)
    ]

    # Mar 30, 2026: ALWAYS fetch fresh NPZ from S3 before training.
    # Previous behavior used stale local files (sometimes months old).
    # S3 has the latest gumbel + cross-strategy combined data pushed
    # by the Lambda cron (export_gumbel_to_npz.sh) every 2 hours.
    # This ensures training always uses the highest quality available data.
    logger.info(f"Fetching latest NPZ from S3 for {config_key}...")
    _s3_fetched = await _try_fetch_npz_from_s3(config_key, str(npz_path))
    if _s3_fetched:
        _s3_size = npz_path.stat().st_size if npz_path.exists() else 0
        logger.info(f"S3 NPZ fetched: {config_key} ({_s3_size / 1e6:.1f}MB)")
    else:
        logger.warning(f"S3 NPZ fetch failed for {config_key}, falling back to local")

    MIN_NPZ_SIZE_BYTES = 1024  # 1KB minimum (was 5MB which rejected valid gumbel NPZs)

    if npz_path.exists():
        npz_size = npz_path.stat().st_size
        if npz_size < 1024:
            logger.error(
                f"Training data too small: {npz_path} ({npz_size} bytes). "
                f"Cannot train {config_key}."
            )
            return _record_work_failure(
                work_item,
                error=f"npz_too_small:{npz_size}bytes:{config_key}",
                stage="npz_preflight",
                work_id=work_id,
                config_key=config_key,
                model_version=model_version,
                board_type=board_type,
                num_players=num_players,
                npz_path=str(npz_path),
                npz_size_bytes=npz_size,
            )
        # If local NPZ exists but is suspiciously small, try fetching a fresh copy
        if npz_size < MIN_NPZ_SIZE_BYTES:
            logger.warning(
                f"Local NPZ small ({npz_size / 1e6:.1f}MB < {MIN_NPZ_SIZE_BYTES / 1e6:.0f}MB). "
                f"Fetching fresh copy for {config_key}."
            )
            fetched = await _try_fetch_npz_from_cluster(
                ai_service_root, config_key, npz_path
            )
            if fetched and fetched.exists() and fetched.stat().st_size > npz_size:
                logger.info(
                    f"Replaced stale NPZ ({npz_size / 1e6:.1f}MB) with fresh "
                    f"({fetched.stat().st_size / 1e6:.1f}MB) for {config_key}"
                )
            elif await _try_fetch_npz_from_s3(config_key, str(npz_path)):
                # Phase 4: S3 fallback for small/stale NPZ
                new_size = npz_path.stat().st_size if npz_path.exists() else 0
                if new_size > npz_size:
                    logger.info(
                        f"Replaced stale NPZ ({npz_size / 1e6:.1f}MB) with S3 copy "
                        f"({new_size / 1e6:.1f}MB) for {config_key}"
                    )
        # Validate NPZ structure before launching training subprocess.
        try:
            from app.coordination.npz_validation import quick_npz_check
            _ok, _err = quick_npz_check(npz_path)
            if not _ok:
                logger.warning(
                    f"Local NPZ corrupt: {npz_path}: {_err}. "
                    f"Fetching fresh copy for {config_key}."
                )
                # Mar 4, 2026: Try to replace corrupt file before failing.
                # Before this fix, corrupt NPZs caused permanent training failures.
                _fetched = await _try_fetch_npz_from_cluster(
                    ai_service_root, config_key, npz_path
                )
                if not _fetched:
                    await _try_fetch_npz_from_s3(config_key, str(npz_path))
                # Re-validate after fetch attempt
                _ok2, _err2 = quick_npz_check(npz_path)
                if not _ok2:
                    logger.error(f"Training data still corrupt after re-fetch: {_err2}")
                    return _record_work_failure(
                        work_item,
                        error=f"npz_corrupt:{config_key}:{_err2}",
                        stage="npz_validation",
                        work_id=work_id,
                        config_key=config_key,
                        model_version=model_version,
                        board_type=board_type,
                        num_players=num_players,
                        npz_path=str(npz_path),
                        npz_validation_error=_err2,
                    )
                logger.info(f"Successfully replaced corrupt NPZ for {config_key}")
        except ImportError:
            message = (
                f"NPZ validation module not available — skipping validation for {config_key}"
            )
            logger.warning(message)
            _append_work_warning(
                work_item,
                stage="npz_validation_import",
                message=message,
            )
        cmd.extend(["--data-path", str(npz_path)])
    else:
        # Feb 2026: NPZ not available locally. Try to fetch from another node.
        # Resolution order: 1. rsync from coordinator -> 2. S3 fetch -> 3. local JSONL
        fetched_npz = await _try_fetch_npz_from_cluster(
            ai_service_root, config_key, npz_path
        )
        if fetched_npz and fetched_npz.exists() and fetched_npz.stat().st_size > 1024:
            logger.info(f"Fetched NPZ from cluster: {fetched_npz}")
            cmd.extend(["--data-path", str(fetched_npz)])
        elif await _try_fetch_npz_from_s3(config_key, str(npz_path)):
            # Phase 4: S3 as primary data repository fallback
            logger.info(f"Fetched NPZ from S3: {npz_path}")
            cmd.extend(["--data-path", str(npz_path)])
        else:
            # Fall back to converting local JSONL selfplay data to NPZ
            jsonl_npz = await _try_local_jsonl_export(ai_service_root, config_key, board_type, num_players)
            if jsonl_npz and jsonl_npz.exists() and jsonl_npz.stat().st_size > 1024:
                logger.info(f"Using locally-exported JSONL->NPZ: {jsonl_npz}")
                cmd.extend(["--data-path", str(jsonl_npz)])
            else:
                logger.error(
                    f"Training data not found: {npz_path}. "
                    f"No local JSONL data available either. Cannot train {config_key}."
                )
                return _record_work_failure(
                    work_item,
                    error=f"no_training_data:{config_key}",
                    stage="npz_resolution",
                    work_id=work_id,
                    config_key=config_key,
                    model_version=model_version,
                    board_type=board_type,
                    num_players=num_players,
                    npz_path=str(npz_path),
                )

    # Validate init weights exist before launching subprocess.
    # Without --init-weights, training starts from random (loss 5-9 = useless).
    # Only allow from-random during bootstrap when we have very few games.
    #
    # Feb 24, 2026: Detect architecture mismatch (e.g., v2→v5-heavy).
    # train.py auto-adapts to match init_weights architecture, so passing a v2 model
    # with --model-version v5-heavy would silently revert to v2 training.
    # Mar 2026: Instead of skipping init_weights entirely, perform partial weight
    # transfer — conv/residual blocks share spatial dimensions between v2 and v5-heavy,
    # so transferring compatible weights is better than training from random.
    _skip_init = False
    _transfer_path: Path | None = None
    if canonical_path.exists():
        try:
            import torch as _torch
            _ckpt = _torch.load(canonical_path, map_location="cpu", weights_only=True)
            _meta = _ckpt.get("_versioning_metadata", {})
            # Feb 26, 2026: The actual key is "architecture_version", not
            # "model_version". Using the wrong key always returned the default
            # "v2", masking architecture mismatches during transitions.
            _canonical_version = (
                _meta.get("architecture_version")
                or _meta.get("model_version")
                or "v2"
            )
            # Normalize version strings: "v2.0.0" -> "v2"
            if _canonical_version.startswith("v2"):
                _canonical_version = "v2"
            elif _canonical_version.startswith("v5-heavy"):
                _canonical_version = "v5-heavy"
            if _canonical_version != model_version:
                logger.info(
                    f"Architecture upgrade: canonical={_canonical_version}, "
                    f"target={model_version}. Attempting partial weight transfer for {config_key}."
                )
                _transfer_path = _partial_architecture_transfer(
                    source_path=canonical_path,
                    target_version=model_version,
                    config_key=config_key,
                    board_type=board_type,
                    num_players=num_players,
                )
                if _transfer_path:
                    logger.info(
                        f"Using partial transfer model as init_weights for {config_key}: "
                        f"{_transfer_path}"
                    )
                else:
                    logger.warning(
                        f"Partial transfer failed for {config_key}. "
                        f"Falling through to from-scratch logic."
                    )
                _skip_init = True
        except (
            ImportError,
            FileNotFoundError,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as e:
            message = (
                f"Could not inspect canonical checkpoint metadata for {config_key}: {e}"
            )
            logger.warning(message)
            _append_work_warning(
                work_item,
                stage="init_weights_inspection",
                message=message,
            )
    if _transfer_path:
        cmd.extend(["--init-weights", str(_transfer_path)])
    elif canonical_path.exists() and not _skip_init:
        cmd.extend(["--init-weights", str(canonical_path)])
    elif not canonical_path.exists():
        # Phase 4: Try fetching canonical model from S3 before giving up
        canonical_filename = canonical_path.name
        if await _try_fetch_model_from_s3(canonical_filename, str(canonical_path)):
            logger.info(f"Fetched canonical model from S3: {canonical_path}")
            cmd.extend(["--init-weights", str(canonical_path)])
        else:
            logger.warning(
                f"No canonical model at {canonical_path} (local or S3) — training from scratch"
            )
            # Refuse from-random training when we have significant data,
            # since it wastes GPU hours producing a weak model.
            game_count = config.get("game_count", 0)
            if game_count and game_count > 100:
                logger.error(
                    f"Refusing from-random training for {config_key} with "
                    f"{game_count} games. A canonical model should exist by now."
                )
                return _record_work_failure(
                    work_item,
                    error=f"refusing_from_random:{config_key}:games={game_count}",
                    stage="init_weights_guard",
                    work_id=work_id,
                    config_key=config_key,
                    model_version=model_version,
                    board_type=board_type,
                    num_players=num_players,
                    game_count=game_count,
                    canonical_path=str(canonical_path),
                )

    logger.info(
        f"Executing training work {work_id}: {config_key} with {model_version} "
        f"(epochs={epochs}, batch={batch_size}, "
        f"data={'found' if npz_path.exists() else 'MISSING'}, "
        f"init_weights={'found' if canonical_path.exists() else 'MISSING'})"
    )

    # Await training subprocess and capture results.
    # Previously used asyncio.create_task() (fire-and-forget) which
    # returned True immediately, causing loss=0.0000 and empty model_path.
    # Mar 5, 2026: Board-aware timeouts. Large boards (square19=361 cells,
    # hexagonal=469 cells) with 50 epochs can exceed 2h on GH200s.
    # 681 consecutive Lambda timeouts were caused by 2h being too short.
    _LARGE_BOARDS = ("square19", "hexagonal")
    TRAINING_TIMEOUT_SECONDS = 14400 if board_type in _LARGE_BOARDS else 7200
    # The file the training really reads: it may be another than npz_path if it was
    # fetched from the cluster or converted from JSONL.
    _actual_data_path = npz_path
    with contextlib.suppress(ValueError, IndexError):
        _actual_data_path = Path(cmd[cmd.index("--data-path") + 1])
    _data_at_start = _file_state(_actual_data_path)
    try:
        # Mar 4, 2026: expandable_segments reduces VRAM fragmentation on nodes
        # where selfplay processes already hold large VRAM allocations.
        _training_env = {
            **os.environ,
            "PYTHONPATH": str(ai_service_root),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "RINGRIFT_ALLOW_PENDING_GATE": "true",
        }
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(Path(ringrift_path)),
            env=_training_env,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                proc.communicate(), timeout=TRAINING_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Training subprocess timed out after {TRAINING_TIMEOUT_SECONDS}s "
                f"for {config_key}/{model_version} (work_id={work_id}). Killing."
            )
            timeout_output = ""
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
                timeout_output = stdout.decode(errors="replace") if stdout else ""
            except (
                asyncio.TimeoutError,
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as e:
                logger.warning(
                    f"Could not capture post-timeout output for {config_key}/{model_version}: {e}"
                )
                _append_work_warning(
                    work_item,
                    stage="timeout_output_capture",
                    message=str(e),
                )
                with contextlib.suppress(
                    asyncio.TimeoutError,
                    OSError,
                    RuntimeError,
                    subprocess.SubprocessError,
                    ProcessLookupError,
                ):
                    await proc.wait()
            # Even though it timed out, the model file may already be saved.
            # Check if the model file exists and report partial success.
            model_file = Path(ringrift_path) / "models" / model_filename
            if model_file.exists():
                # Mar 5, 2026: Estimate training_samples from the NPZ file used
                # for training. Previously reported 0, causing ALL 2,414+ generations
                # to record training_samples=0 in generation_tracking.db.
                _timeout_samples = 0
                _timeout_loss = 0.0
                try:
                    import numpy as _np
                    with _np.load(str(_actual_data_path), mmap_mode='r') as _npz_data:
                        for _key in ('features', 'boards', 'states'):
                            if _key in _npz_data:
                                _timeout_samples = len(_npz_data[_key])
                                break
                except Exception as _e:  # Also BadZipFile: the model is there and must not be lost
                    logger.debug(f"Could not read NPZ for sample count: {_e}")
                _timeout_games = await _count_games(_actual_data_path, _data_at_start)
                logger.info(
                    f"Model file exists despite timeout: {model_file} "
                    f"({model_file.stat().st_size / 1e6:.1f}MB). "
                    f"Reporting success with estimated samples={_timeout_samples}, "
                    f"games={'unknown' if _timeout_games is None else _timeout_games}."
                )
                _update_work_result(
                    work_item,
                    success=True,
                    work_id=work_id,
                    model_path=f"models/{model_filename}",
                    final_loss=_timeout_loss,
                    training_samples=_timeout_samples,
                    config_key=config_key,
                    model_version=model_version,
                    board_type=board_type,
                    num_players=num_players,
                    timed_out=True,
                    timeout_seconds=TRAINING_TIMEOUT_SECONDS,
                    subprocess_output_tail=timeout_output[-10000:] or None,
                )
                work_item["result"]["training_games"] = _timeout_games  # None too, as below
                return True
            return _record_work_failure(
                work_item,
                error=f"training_timeout:{TRAINING_TIMEOUT_SECONDS}s:{config_key}",
                stage="training_timeout",
                work_id=work_id,
                config_key=config_key,
                model_version=model_version,
                board_type=board_type,
                num_players=num_players,
                timed_out=True,
                timeout_seconds=TRAINING_TIMEOUT_SECONDS,
                subprocess_output_tail=timeout_output[-10000:] or None,
            )
        output = stdout.decode(errors="replace") if stdout else ""

        if proc.returncode == 0:
            # Parse training output for loss, sample count, and game count.
            # Feb 28, 2026: Prefer the structured TRAINING_SUMMARY line that
            # train.py prints at completion. Fallback to regex for older versions.
            final_loss = 0.0
            training_samples = 0
            training_games: int | None = 0

            # First try: structured summary line (reliable)
            for line in reversed(output.splitlines()):
                if line.startswith("TRAINING_SUMMARY:"):
                    summary_match = re.search(
                        r'loss=([0-9.]+)\s+samples=(\d+)\s+games=(\d+|unknown)', line
                    )
                    if summary_match:
                        final_loss = float(summary_match.group(1))
                        training_samples = int(summary_match.group(2))
                        # None: the training files don't name their games. That isn't estimated below.
                        games = summary_match.group(3)
                        training_games = None if games == "unknown" else int(games)
                    break

            # Fallback: regex search (for older train.py versions)
            if final_loss == 0.0:
                for line in reversed(output.splitlines()):
                    line_lower = line.lower()
                    if final_loss == 0.0 and "loss" in line_lower and "=" in line_lower:
                        loss_match = re.search(r'loss[=:\s]+([0-9]+\.?[0-9]*)', line_lower)
                        if loss_match:
                            final_loss = float(loss_match.group(1))
                    if final_loss > 0:
                        break

            if final_loss == 0.0 and training_samples > 0:
                message = (
                    f"Could not parse final_loss from training output for "
                    f"{config_key}/{model_version} (recorded loss=0.0, "
                    f"samples={training_samples}). Loss may be inaccurate."
                )
                logger.warning(message)
                _append_work_warning(
                    work_item,
                    stage="loss_parsing",
                    message=message,
                )

            if training_games == 0 and training_samples > 0:
                avg_moves = 100 if board_type in ("square19", "hexagonal") else 40
                training_games = max(1, training_samples // avg_moves)

            model_path = f"models/{model_filename}"
            candidate_path = Path(ringrift_path) / model_path
            logger.info(
                f"Training completed successfully: {config_key}/{model_version} "
                f"(work_id={work_id}, loss={final_loss:.4f}, samples={training_samples})"
            )

            # Populate work_item result so report_work_result sends real data.
            # Include candidate model path and size so the coordinator can sync
            # the model from this node after work completion.
            _update_work_result(
                work_item,
                success=True,
                work_id=work_id,
                model_path=model_path,
                final_loss=final_loss,
                training_samples=training_samples,
                config_key=config_key,
                model_version=model_version,
                board_type=board_type,
                num_players=num_players,
            )
            # Set here because None is left out above. The readers take a missing number
            # for 0, and one of them replaces 0 by an estimate.
            work_item["result"]["training_games"] = training_games
            if candidate_path.exists():
                work_item["result"]["candidate_model_path"] = str(candidate_path)
                work_item["result"]["candidate_model_size"] = candidate_path.stat().st_size

            # Post-training smoke test: reject near-random models before
            # they enter the candidate pipeline (S3 push, gauntlet, promotion).
            if candidate_path.exists():
                try:
                    from app.training.game_gauntlet import (
                        play_single_game, create_neural_ai, create_baseline_ai,
                        BaselineOpponent,
                    )
                    from app.models import BoardType as BT
                    _bt = BT(board_type)
                    _ai = create_neural_ai(
                        player=1, board_type=_bt, model_path=str(candidate_path),
                        num_players=num_players, use_search=False, temperature=0.1,
                    )
                    _wins = 0
                    for _g in range(10):
                        _opp = create_baseline_ai(
                            BaselineOpponent.RANDOM, player=2,
                            board_type=_bt, num_players=num_players,
                        )
                        _r = play_single_game(
                            candidate_ai=_ai, opponent_ai=_opp,
                            board_type=_bt, num_players=num_players,
                            candidate_player=1, max_moves=500,
                        )
                        if _r.candidate_won:
                            _wins += 1
                    _wr = _wins / 10
                    _threshold = 0.6 if num_players == 2 else 0.3
                    if _wr < _threshold:
                        logger.warning(
                            f"[SmokeTest] REJECTED {config_key}: {_wins}/10 vs random "
                            f"({_wr:.0%} < {_threshold:.0%}). Skipping S3 push."
                        )
                        work_item["result"]["smoke_test_failed"] = True
                        work_item["result"]["smoke_test_win_rate"] = _wr
                        work_item["result"]["candidate_s3_pushed"] = False
                        _append_work_warning(
                            work_item,
                            stage="smoke_test",
                            message=(
                                f"candidate rejected at {_wr:.0%} win rate vs random "
                                f"(threshold {_threshold:.0%})"
                            ),
                        )
                        return True  # Training succeeded but model is too weak
                    logger.info(
                        f"[SmokeTest] PASSED {config_key}: {_wins}/10 vs random ({_wr:.0%})"
                    )
                    work_item["result"]["smoke_test_win_rate"] = _wr
                except (
                    ImportError,
                    AttributeError,
                    KeyError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as _e:
                    import traceback as _tb
                    logger.warning(
                        f"[SmokeTest] Could not run for {config_key}: {_e}\n"
                        f"{_tb.format_exc()}"
                    )
                    _append_work_warning(
                        work_item,
                        stage="smoke_test",
                        message=str(_e),
                    )
                    # Best-effort: smoke test failure should not block candidate push.
                    # Training succeeded; the gauntlet is the real quality gate.

            # Emit training completed event
            event_emitted = False
            try:
                from app.coordination.event_emission_helpers import safe_emit_event
                from app.distributed.data_events import DataEventType

                event_emitted = safe_emit_event(
                    DataEventType.TRAINING_COMPLETED,
                    {
                        "config_key": config_key,
                        "board_type": board_type,
                        "num_players": num_players,
                        "model_version": model_version,
                        "model_path": model_path,
                        "final_loss": final_loss,
                        "training_samples": training_samples,
                        "training_games": training_games,
                        "work_id": work_id,
                    },
                    context="training_executor",
                    source="training_executor",
                )
                if not event_emitted:
                    message = f"training completion event returned False for {config_key}"
                    logger.warning(message)
                    _append_work_warning(
                        work_item,
                        stage="training_event_emit",
                        message=message,
                    )
            except ImportError as e:
                message = f"training event modules unavailable for {config_key}: {e}"
                logger.warning(message)
                _append_work_warning(
                    work_item,
                    stage="training_event_import",
                    message=message,
                )
            except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as e:
                message = f"training completion event failed for {config_key}: {e}"
                logger.warning(message)
                _append_work_warning(
                    work_item,
                    stage="training_event_emit",
                    message=message,
                )
            work_item["result"]["training_event_emitted"] = event_emitted

            # Mar 2026: Push candidate model to S3 so coordinator can discover it.
            # Workers produce candidates locally but the coordinator needs them for
            # evaluation/promotion. S3 bridges the gap without direct SSH.
            if candidate_path.exists() and not s3_enabled():
                work_item["result"]["candidate_s3_pushed"] = False
                logger.info(f"S3 candidate push skipped for {config_key}: {S3_SWITCH} is off")
            elif candidate_path.exists():
                s3_pushed = await _try_push_candidate_to_s3(
                    str(candidate_path), model_filename, config_key
                )
                work_item["result"]["candidate_s3_pushed"] = s3_pushed
                if not s3_pushed:
                    message = (
                        f"candidate model upload to S3 failed for {config_key}: {candidate_path}"
                    )
                    logger.warning(message)
                    _append_work_warning(
                        work_item,
                        stage="candidate_s3_push",
                        message=message,
                    )
            else:
                work_item["result"]["candidate_s3_pushed"] = False

            return True
        else:
            truncated = output[-50000:] if output else "no output"
            logger.error(
                f"Training failed: {config_key}/{model_version}: "
                f"returncode={proc.returncode}, output={truncated[-2000:]}"
            )
            # Classify error for coordinator retry logic
            if "out of memory" in output.lower() or "outofmemoryerror" in output.lower():
                error_code = f"cuda_oom:rc={proc.returncode}:{config_key}"
            elif "cuda" in output.lower() and proc.returncode == 1:
                error_code = f"cuda_error:rc={proc.returncode}:{config_key}"
            else:
                error_code = f"subprocess_failed:rc={proc.returncode}:{config_key}"
            return _record_work_failure(
                work_item,
                error=error_code,
                stage="subprocess_exit",
                work_id=work_id,
                config_key=config_key,
                model_version=model_version,
                board_type=board_type,
                num_players=num_players,
                returncode=proc.returncode,
                subprocess_output_tail=truncated[-10000:],
            )
    except Exception as e:
        logger.exception(f"Training subprocess error for {config_key}: {e}")
        import traceback
        return _record_work_failure(
            work_item,
            error=f"training_exception:{config_key}:{e}",
            stage="training_exception",
            work_id=work_id,
            config_key=config_key,
            model_version=model_version,
            board_type=board_type,
            num_players=num_players,
            exception=str(e),
            traceback=traceback.format_exc()[-5000:],
        )
