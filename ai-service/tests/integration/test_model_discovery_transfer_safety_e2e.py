"""End-to-end tests for Model Discovery, Cluster/OWC Discovery, and Player-Count Transfer Safety.

Verifies real filesystem/checkpoint roundtrips and negative controls across:
1. Local model discovery (`app/models/discovery.py`)
2. Cluster model discovery (`app/models/cluster_discovery.py`)
3. OWC model discovery (`app/models/owc_discovery.py`)
4. Same-board player-count transfer (`app/training/player_count_transfer.py`)
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.models.cluster_discovery import ClusterModelDiscovery, RemoteModelInfo
from app.models.discovery import (
    ModelInfo,
    extract_metadata_from_checkpoint,
    find_tournament_models,
    get_model_info,
    read_model_sidecar,
    write_model_sidecar,
)
from app.models.owc_discovery import (
    DiscoveredModel,
    OWCDiscoveryConfig,
    OWCModelDiscovery,
    _is_running_on_owc_host,
)
from app.training.model_versioning import (
    ModelVersionManager,
    validate_checkpoint_for_evaluation,
)
from app.training.player_count_transfer import transfer_model_players


def test_discovery_sidecar_atomicity_corrupt_inputs_and_broken_symlink_guard(
    tmp_path: Path,
) -> None:
    """Prove discovery rejects non-finite sidecars, survives non-dict sidecars/checkpoints, and ignores dangling symlinks."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    canonical = models_dir / "canonical_hex8_2p.pth"
    canonical.write_bytes(b"real-canonical-bytes")

    # 1. Negative controls: NaN/Inf/bool elo and bad num_players must raise ValueError without leaving .tmp files
    for bad_elo in (float("nan"), float("inf"), float("-inf"), True, "1500"):
        with pytest.raises(ValueError):
            write_model_sidecar(canonical, board_type="hex8", num_players=2, elo=bad_elo)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        write_model_sidecar(canonical, board_type="hex8", num_players=True)  # type: ignore[arg-type]
    assert not list(models_dir.glob("*.tmp"))

    # Valid sidecar writes atomically and round-trips
    sidecar = write_model_sidecar(canonical, board_type="hex8", num_players=2, elo=1625.5)
    assert sidecar.exists()
    assert read_model_sidecar(canonical)["elo"] == 1625.5

    # 2. Corrupt non-dict JSON sidecar must return None instead of crashing get_model_info()
    corrupt_model = models_dir / "model_sq8_3p.pth"
    corrupt_model.write_bytes(b"weights")
    Path(str(corrupt_model) + ".json").write_text(json.dumps(["not", "a", "dict"]))
    assert read_model_sidecar(corrupt_model) is None
    info = get_model_info(corrupt_model)
    assert info is not None
    assert info.board_type == "square8"
    assert info.num_players == 3
    assert info.source == "filename"

    # Non-dict checkpoint payload must return None cleanly in extract_metadata_from_checkpoint()
    non_dict_ckpt = models_dir / "mystery_weights.pth"
    torch.save([1, 2, 3], non_dict_ckpt)
    assert extract_metadata_from_checkpoint(non_dict_ckpt) is None

    # 3. Broken ringrift_best_* symlink must NOT shadow a valid canonical_* model
    dangling_best = models_dir / "ringrift_best_hex8_2p.pth"
    dangling_best.symlink_to(models_dir / "does_not_exist.pth")
    tournament_models = find_tournament_models(models_dir=models_dir, include_best=True)
    assert tournament_models[("hex8", 2)] == canonical


def test_cluster_discovery_cache_isolation_shell_quoting_and_atomic_sync(
    tmp_path: Path,
) -> None:
    """Prove ClusterModelDiscovery isolates cache flags, quotes SSH/rsync safely, and preserves synced models on sidecar timeout."""
    cfg_path = tmp_path / "distributed_hosts.yaml"
    cfg_path.write_text("")  # Empty YAML must not crash _load_config()

    manifest = MagicMock()
    manifest.find_models_for_config.return_value = []
    empty_disc = ClusterModelDiscovery(config_path=cfg_path, manifest=manifest)
    assert empty_disc.get_status()["hosts_configured"] == 0

    cfg_path.write_text(
        "hosts:\n"
        "  gpu-train-1:\n"
        "    role: training\n"
        "    ssh_host: 10.0.0.5\n"
        "    ssh_user: ubuntu\n"
        "    ssh_key: /tmp/my key/id_ed25519\n"
        "    ringrift_path: /opt/ringrift/ai-service\n"
    )
    disc = ClusterModelDiscovery(config_path=cfg_path, manifest=manifest)
    disc._models_dir = tmp_path / "local_models"
    disc._models_dir.mkdir()
    local_file = disc._models_dir / "canonical_square8_2p.pth"
    local_file.write_bytes(b"local-model")
    write_model_sidecar(local_file, board_type="square8", num_players=2)

    # 1. Cache isolation: include_local=True vs include_local=False must NOT collide
    local_only = disc.discover_cluster_models(
        "square8", 2, include_local=True, include_remote=False
    )
    assert len(local_only) == 1
    assert local_only[0].is_local is True

    # Remote-only query on same (square8, 2p) must not return cached local_only result
    with patch.object(disc, "_discover_remote_models", return_value=[]) as mock_remote:
        remote_only = disc.discover_cluster_models(
            "square8", 2, include_local=False, include_remote=True
        )
    mock_remote.assert_called_once()
    assert remote_only == []
    # cached_discoveries reflects exact entry count (2 keys), not 2x inflated with _time entries
    assert disc.get_status()["cached_discoveries"] == 2

    # 2. Atomic sync: sidecar rsync TimeoutExpired must NOT discard successfully synced model,
    #    and failed main rsync must leave existing local file untouched.
    remote_model = RemoteModelInfo(
        model_info=ModelInfo(
            path="/remote/models/canonical_hex8_2p.pth",
            name="canonical_hex8_2p",
            model_type="nn",
            board_type="hex8",
            num_players=2,
            architecture_version="v4.0.0",
        ),
        node_id="gpu-train-1",
        remote_path="/remote/models/canonical_hex8_2p.pth",
        is_local=False,
    )
    dest_dir = tmp_path / "sync_dest"
    dest_dir.mkdir()
    existing_model = dest_dir / "canonical_hex8_2p.pth"
    existing_model.write_bytes(b"old-good-weights")

    # Failed rsync leaves existing_model intact and cleans up temp file
    def _failing_rsync(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"partial-corrupt")
        return subprocess.CompletedProcess(cmd, 23, stdout="", stderr="partial transfer")

    with patch("subprocess.run", side_effect=_failing_rsync):
        assert disc.sync_model_to_local(remote_model, local_dir=dest_dir) is None
    assert existing_model.read_bytes() == b"old-good-weights"
    assert not list(dest_dir.glob("*.tmp"))

    # Successful model rsync + timed-out sidecar rsync still returns valid local_path
    call_count = {"n": 0}

    def _model_ok_sidecar_timeout(cmd, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            assert "BatchMode=yes" in cmd[cmd.index("-e") + 1]
            assert "'/tmp/my key/id_ed25519'" in cmd[cmd.index("-e") + 1]
            Path(cmd[-1]).write_bytes(b"new-verified-weights")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd, 30)

    with patch("subprocess.run", side_effect=_model_ok_sidecar_timeout):
        synced = disc.sync_model_to_local(remote_model, local_dir=dest_dir)
    assert synced == existing_model
    assert existing_model.read_bytes() == b"new-verified-weights"
    assert not list(dest_dir.glob("*.tmp"))


def test_owc_discovery_dedup_hash_disambiguation_and_empty_host_guard(
    tmp_path: Path,
) -> None:
    """Prove OWCModelDiscovery rejects empty host, deduplicates overlapping model_paths, and disambiguates duplicate basenames."""
    # 1. Negative control: empty/whitespace owc_host must NOT match localhost
    assert _is_running_on_owc_host("") is False
    assert _is_running_on_owc_host("   ") is False

    # 2. Overlapping model_paths ("models/archived" and "models") must deduplicate and not double-count
    archived_dir = tmp_path / "models" / "archived"
    archived_dir.mkdir(parents=True)
    m1 = archived_dir / "canonical_hex8_2p.pth"
    m2 = tmp_path / "models" / "canonical_hex8_2p.pth"
    m1.write_bytes(b"A" * 2048)
    m2.write_bytes(b"B" * 2048)

    cfg = OWCDiscoveryConfig(
        owc_host="localhost",
        owc_base_path=str(tmp_path),
        model_paths=["models/archived", "models"],
        min_model_size_bytes=1024,
        compute_hashes=False,
    )
    owc = OWCModelDiscovery(cfg)

    async def _run() -> None:
        models_no_hash = await owc.discover_all_models(include_hashes=False)
        assert len(models_no_hash) == 2
        assert {m.path for m in models_no_hash} == {
            "models/archived/canonical_hex8_2p.pth",
            "models/canonical_hex8_2p.pth",
        }
        assert all(m.sha256 is None for m in models_no_hash)

        # Cached call requesting include_hashes=True computes missing hashes instead of returning None
        models_with_hash = await owc.discover_all_models(include_hashes=True)
        assert len(models_with_hash) == 2
        by_path = {m.path: m.sha256 for m in models_with_hash}
        assert by_path["models/archived/canonical_hex8_2p.pth"] is not None
        assert by_path["models/canonical_hex8_2p.pth"] is not None
        assert by_path["models/archived/canonical_hex8_2p.pth"] != by_path["models/canonical_hex8_2p.pth"]

        # get_model_count() must also deduplicate overlapping roots (2, not 3!)
        assert await owc.get_model_count() == 2

        # 3. Remote hash disambiguation: two identical basenames in different dirs get exact per-path hashes
        remote_cfg = OWCDiscoveryConfig(
            owc_host="remote-owc-host",
            owc_base_path="/Volumes/OWC",
            compute_hashes=True,
        )
        remote_owc = OWCModelDiscovery(remote_cfg)
        remote_owc._is_local = False
        d1 = DiscoveredModel("models/archived/canonical_hex8_2p.pth", "canonical_hex8_2p.pth", "hex8", 2, None, 2048)
        d2 = DiscoveredModel("models/canonical_hex8_2p.pth", "canonical_hex8_2p.pth", "hex8", 2, None, 2048)

        fake_sha_output = (
            "1111111111111111111111111111111111111111111111111111111111111111  */Volumes/OWC/models/canonical_hex8_2p.pth\n"
            "2222222222222222222222222222222222222222222222222222222222222222  /Volumes/OWC/models/archived/canonical_hex8_2p.pth"
        )

        async def _fake_run_cmd(cmd: str) -> tuple[bool, str]:
            return True, fake_sha_output

        with patch.object(remote_owc, "_run_command", side_effect=_fake_run_cmd):
            await remote_owc._compute_hashes([d1, d2])

        assert d1.sha256 == "2222222222222222222222222222222222222222222222222222222222222222"
        assert d2.sha256 == "1111111111111111111111111111111111111111111111111111111111111111"

    asyncio.run(_run())


def test_player_count_transfer_preserves_versioning_atomic_staging_and_rejects_cross_board(
    tmp_path: Path,
) -> None:
    """Prove transfer_model_players preserves strict versioning metadata, updates checksum, stages atomically, and rejects cross-board transfers."""
    src_path = tmp_path / "canonical_hex8_2p.pth"
    dst_path = tmp_path / "transfer_hex8_4p.pth"

    state_dict = {
        "conv1.weight": torch.randn(8, 16, 3, 3),
        "value_fc2.weight": torch.randn(2, 16),
        "value_fc2.bias": torch.randn(2),
        "rank_dist_fc2.weight": torch.randn(4, 16),
        "rank_dist_fc2.bias": torch.randn(4),
    }
    src_ckpt = {
        "model_state_dict": state_dict,
        "board_type": "hex8",
        "num_players": 2,
        "_versioning_metadata": {
            "architecture_version": "v3.1.0",
            "model_class": "HexNeuralNet_v3",
            "board_type": "hex8",
            "board_size": 9,
            "num_players": 2,
            "policy_size": 4500,
            "memory_tier": "v3-low",
            "config": {
                "board_type": "hex8",
                "board_size": 9,
                "num_players": 2,
                "num_filters": 8,
            },
            "training_info": {"epochs": 12},
            "checksum": "stale-2p-checksum",
        },
    }
    torch.save(src_ckpt, src_path)

    # 1. Negative control: cross-board transfer (hex8 source -> square8 target) must fail without creating dst_path
    with pytest.raises(ValueError, match="Cross-board transfer rejected"):
        transfer_model_players(str(src_path), str(dst_path), board_type="square8", target_players=4)
    assert not dst_path.exists()

    # Negative control: bool target_players / source_players rejected
    with pytest.raises(ValueError):
        transfer_model_players(str(src_path), str(dst_path), board_type="hex8", target_players=True)  # type: ignore[arg-type]

    # 2. Failed strict verification must NOT overwrite an existing valid dst_path or leave .tmp files
    dst_path.write_bytes(b"existing-good-4p-checkpoint")
    with (
        patch(
            "app.training.player_count_transfer._strict_verify_target_model",
            side_effect=RuntimeError("synthetic strict verification failure"),
        ),
        pytest.raises(RuntimeError, match="synthetic strict verification failure"),
    ):
        transfer_model_players(str(src_path), str(dst_path), board_type="hex8", target_players=4)
    assert dst_path.read_bytes() == b"existing-good-4p-checkpoint"
    assert not list(tmp_path.glob("*.tmp"))

    # 3. Real end-to-end 2p -> 4p transfer passes ModelVersionManager strict load + checksum + eval pre-flight
    transfer_model_players(str(src_path), str(dst_path), board_type="hex8", target_players=4)
    mgr = ModelVersionManager()
    loaded_sd, meta = mgr.load_checkpoint(
        str(dst_path),
        strict=True,
        expected_version="v3.1.0",
        expected_class="HexNeuralNet_v3",
        verify_checksum=True,
    )
    assert loaded_sd["value_fc2.weight"].shape == (4, 16)
    assert loaded_sd["value_fc2.bias"].shape == (4,)
    assert loaded_sd["rank_dist_fc2.weight"].shape == (16, 16)
    assert loaded_sd["rank_dist_fc2.bias"].shape == (16,)
    assert meta.board_type == "hex8"
    assert meta.num_players == 4
    assert meta.memory_tier == "v3-low"
    assert meta.parent_checkpoint == str(src_path)
    assert meta.checksum != "stale-2p-checksum"

    is_valid, warn = validate_checkpoint_for_evaluation(str(dst_path), "hex8", 4)
    assert is_valid is True
    assert warn is None
