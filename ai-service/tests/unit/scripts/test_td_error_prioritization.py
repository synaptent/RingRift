"""Offline replay priorities on synthetic exports and untrained networks."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from app.training.data_quality import embed_checksums_in_save_kwargs, verify_npz_checksums
from scripts import td_error_prioritization as td


def export(path, *, checked=False, **changes):
    policies = np.empty(3, dtype=object)
    policies[:] = [np.array([0, 4]), np.array([8]), np.array([9])]
    columns = {
        "features": np.zeros((3, 56, 8, 8), np.float32),
        "globals": np.zeros((3, 20), np.float32),
        "values": np.array([1.0, -1.0, 0.0], np.float32),
        "board_type": np.asarray("square8"),
        "feature_version": np.asarray(2),
        "policy_indices": policies,
        "game_ids": np.array(["one", "one", "two"]),
        "move_numbers": np.arange(3),
        "sample_weights": np.array([0.5, 1.0, 0.25]),
        **changes,
    }
    if checked:
        embed_checksums_in_save_kwargs(columns)
    np.savez_compressed(path, **columns)
    return path


@pytest.mark.parametrize("checked", [True, False])
def test_priorities_preserve_original_columns_and_refresh_existing_integrity_data(tmp_path, checked):
    source = export(tmp_path / "experimental_samples.npz", checked=checked, td_priorities=np.zeros(3))
    before = source.read_bytes()
    output = tmp_path / "scores.npz"
    errors = np.array([0.0, 2.0, 4.0])
    result = td.create_prioritized_dataset(source, errors, output, alpha=1.0)
    assert result["n_samples"] == 3 and result["mean_td_error"] == 2
    assert source.read_bytes() == before
    assert verify_npz_checksums(output)[0]
    with np.load(output, allow_pickle=True) as data:
        assert ("data_checksums" in data.files) == checked
        assert data["game_ids"].tolist() == ["one", "one", "two"]
        assert data["feature_version"].item() == 2
        assert data["board_type"].item() == "square8"
        assert data["policy_indices"][0].tolist() == [0, 4]
        np.testing.assert_array_equal(data["sample_weights"], [0.5, 1, 0.25])
        np.testing.assert_array_equal(data["td_errors"], errors)
        np.testing.assert_allclose(data["td_priorities"], (errors + 1e-6) / (6.0 + 3e-6))


@pytest.mark.parametrize(
    "errors",
    [
        [],
        [0.0],
        [0, 1, 2, 3],
        [1, -1, 2],
        [0, np.nan, 1],
        [np.inf, 1, 2],
        [[0], [1], [2]],
    ],
)
def test_wrong_priorities_cannot_publish_an_unusable_archive(tmp_path, errors):
    source = export(tmp_path / "experimental_samples.npz")
    out = tmp_path / "scores.npz"
    with pytest.raises(ValueError):
        td.create_prioritized_dataset(source, np.asarray(errors), out)
    assert not out.exists()


@pytest.mark.parametrize("alpha", [-0.1, np.inf, np.nan])
def test_invalid_alpha_leaves_no_file(tmp_path, alpha):
    source = export(tmp_path / "experimental_samples.npz")
    output = tmp_path / "scores.npz"
    with pytest.raises(ValueError):
        td.create_prioritized_dataset(source, np.ones(3), output, alpha)
    assert not output.exists()


def test_no_partial_or_replaced_output(tmp_path, monkeypatch):
    source = export(tmp_path / "experimental_samples.npz")
    original = source.read_bytes()
    with pytest.raises(FileExistsError):
        td.create_prioritized_dataset(source, np.ones(3), source)
    assert source.read_bytes() == original

    def fail(stream, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", fail)
    output = tmp_path / "scores.npz"
    with pytest.raises(OSError, match="disk full"):
        td.create_prioritized_dataset(source, np.ones(3), output)
    assert not output.exists()


def test_bad_source_integrity_is_not_relabelled(tmp_path):
    source = export(tmp_path / "experimental_samples.npz", data_checksums=np.asarray("{}"))
    out = tmp_path / "scores.npz"
    with pytest.raises(ValueError, match="checksums"):
        td.create_prioritized_dataset(source, np.ones(3), out)
    assert not out.exists()


def checkpoint(path, per_seat=False):
    torch = pytest.importorskip("torch")
    from app.ai.neural_net.square_architectures import RingRiftCNN_v2

    net = RingRiftCNN_v2(
        board_size=8,
        in_channels=14,
        global_features=20,
        num_res_blocks=1,
        num_filters=96,
        policy_size=7000,
        num_players=3,
    )
    # A known constant output, with distinct values for each seat.
    with torch.no_grad():
        net.value_fc2.weight.zero_()
        net.value_fc2.bias.copy_(torch.atanh(torch.tensor([0.5, -0.25, 0.75])))
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "_versioning_metadata": {"training_info": {"per_player_value_heads": per_seat}},
        },
        path,
    )
    return path


def test_real_cpu_loader_uses_mover_values_including_a_singleton_tail(tmp_path):
    source = export(tmp_path / "experimental_samples.npz")
    model = checkpoint(tmp_path / "experimental_net.pth")
    errors = td.compute_td_errors(model, source, batch_size=2)
    assert errors.shape == (3,) and errors.dtype == np.float32
    np.testing.assert_allclose(errors, [0.5, 1.5, 0.5], atol=1e-6)


def test_seat_values_ignore_padding_and_require_all_active_targets(tmp_path):
    source = export(
        tmp_path / "experimental_samples.npz",
        values_mp=np.array([[1, 0, 8, 9], [0, -1, 0, 9], [0.5, -0.25, 0.75, 9]]),
        num_players=np.array([2, 3, 3]),
    )
    model = checkpoint(tmp_path / "experimental_net.pth", per_seat=True)
    np.testing.assert_allclose(td.compute_td_errors(model, source, batch_size=2), [0.375, 2 / 3, 0.0], atol=1e-6)
    missing = export(tmp_path / "no-seat-targets.npz")
    with pytest.raises(ValueError, match="values_mp"):
        td.compute_td_errors(model, missing)
    short = export(
        tmp_path / "missing-fourth-head.npz",
        values_mp=np.zeros((3, 4)),
        num_players=np.array([2, 4, 3]),
    )
    with pytest.raises(ValueError, match="active seat"):
        td.compute_td_errors(model, short)


@pytest.mark.parametrize(
    "changes",
    [
        {"board_type": np.asarray("hex8")},
        {"feature_version": np.asarray(4)},
        {"globals": np.zeros((2, 20))},
        {"globals": np.zeros((3, 19))},
        {"values": np.array([1, np.nan, 0])},
    ],
)
def test_refuses_incompatible_export_before_scoring(tmp_path, changes):
    source = export(tmp_path / "experimental_samples.npz", **changes)
    with pytest.raises(ValueError):
        td.compute_td_errors(checkpoint(tmp_path / "experimental_net.pth"), source)


def test_cli_compute_only_and_new_output_share_the_scoring_path(tmp_path, monkeypatch):
    source = export(tmp_path / "experimental_samples.npz", checked=True)
    model = checkpoint(tmp_path / "experimental_net.pth")
    argv = ["td_error_prioritization.py", "--data", str(source), "--model", str(model)]
    monkeypatch.setattr(sys, "argv", [*argv, "--compute-only"])
    assert td.main() == 0
    target = tmp_path / "experimental_samples_prioritized.npz"
    assert not target.exists()
    monkeypatch.setattr(sys, "argv", [*argv, "--alpha", "0"])
    assert td.main() == 0
    with np.load(target, allow_pickle=False) as data:
        np.testing.assert_allclose(data["td_priorities"], np.ones(3) / 3)
        np.testing.assert_allclose(data["td_errors"], [0.5, 1.5, 0.5], atol=1e-6)
