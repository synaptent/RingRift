from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.models import BoardType, GameStatus
from app.training.env import TrainingEnvConfig, make_env
from scripts import ingest_policy_selfplay as ingest
from scripts.ingest_policy_selfplay import ingest_policy_selfplay_files


def _write_policy_jsonl(path: Path) -> None:
    env = make_env(TrainingEnvConfig(board_type=BoardType.HEX8, num_players=2, max_moves=400))
    state = env.reset(seed=321)
    moves: list[dict[str, object]] = []

    for move_idx in range(400):
        legal_moves = env.legal_moves()
        assert legal_moves
        move = legal_moves[0]
        move_payload = move.model_dump(by_alias=True, exclude_none=True, mode="json")
        move_payload["mcts_policy"] = {"0": 0.7, "1": 0.3}
        move_payload["policy_target"] = move_idx < 20 and move_idx % 4 != 0
        moves.append(move_payload)
        state, _reward, done, _info = env.step(move)
        for automatic in _info["auto_generated_moves"]:
            moves.append({
                **automatic.model_dump(by_alias=True, exclude_none=True, mode="json"),
                "policy_target": False,
            })
        if done:
            break

    assert state.game_status == GameStatus.COMPLETED
    payload = {
        "game_id": "policy-ingest-1",
        "board_type": "hex8",
        "num_players": 2,
        "winner": state.winner,
        "status": getattr(state.game_status, "value", state.game_status),
        "num_moves": len(moves),
        "moves": moves,
        "timestamp": "2026-04-12T00:00:00Z",
        "provenance": {
            "source": "gumbel_selfplay",
            "engine_mode": "gumbel-mcts",
            "model_sha": "abc123",
            "node_id": "gh200-11",
            "opponent_type": "selfplay",
        },
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def test_ingest_policy_selfplay_creates_supplemental_npz(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setenv("RINGRIFT_MIN_MOVES", "1")

    jsonl_path = tmp_path / "input.jsonl"
    _write_policy_jsonl(jsonl_path)

    output_dir = tmp_path / "supplemental"
    state_dir = tmp_path / "state"

    summary = ingest_policy_selfplay_files(
        input_paths=[jsonl_path],
        output_dir=output_dir,
        state_dir=state_dir,
        board_type="hex8",
        num_players=2,
        completion_rate_threshold=0.0,
    )

    output_npz = Path(summary.output_npz)
    assert output_npz.exists()
    assert summary.games_kept == 1
    assert summary.policy_target_moves > 0

    with np.load(output_npz, allow_pickle=True) as data:
        assert "supplemental_manifest_json" in data.files
        manifest = json.loads(str(data["supplemental_manifest_json"]))
        assert manifest["games_kept"] == 1
        assert manifest["provenance"]["node_ids"] == ["gh200-11"]

    with pytest.raises(ValueError, match="No policy-bearing selfplay records"):
        ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=output_dir,
            state_dir=state_dir,
            board_type="hex8",
            num_players=2,
            completion_rate_threshold=0.0,
        )


@pytest.mark.parametrize("bad_prob", [float("inf"), float("nan"), -0.25])
def test_ingest_rejects_nonfinite_or_negative_policy_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_prob: float
) -> None:
    """Non-finite or negative policy weights must fail closed before conversion."""
    jsonl_path = tmp_path / "bad_policy.jsonl"
    record = {
        "game_id": "bad-policy-1",
        "board_type": "hex8",
        "num_players": 2,
        "status": "completed",
        "moves": [
            {"policy_target": True, "mcts_policy": {"0": bad_prob, "1": 0.5, "2": 0.5}},
        ],
    }
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        ingest,
        "convert_jsonl_to_npz",
        lambda *_a, **_kw: pytest.fail("invalid policy weights bypassed quality gate"),
    )

    with pytest.raises(ValueError):
        ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=tmp_path / "out",
            state_dir=tmp_path / "state",
            board_type="hex8",
            num_players=2,
            policy_entropy_threshold=0.5,
        )


def test_ingest_rejects_nan_fingerprint_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NaN value_std or entropy in NPZ fingerprint must fail closed and publish nothing."""
    jsonl_path = tmp_path / "nan_fp.jsonl"
    record = {
        "game_id": "nan-fp-1",
        "board_type": "hex8",
        "num_players": 2,
        "status": "completed",
        "moves": [{"policy_target": True, "mcts_policy": {"0": 0.5, "1": 0.5}}],
    }
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    def fake_convert(_files, candidate: Path, *_args, **_kwargs):
        np.savez_compressed(candidate, features=np.zeros((2, 1), dtype=np.float32))
        return SimpleNamespace(
            games_skipped_error=0,
            games_processed=1,
            games_left_out={},
            copies_left_out={},
            positions_extracted=2,
        )

    monkeypatch.setattr(ingest, "convert_jsonl_to_npz", fake_convert)
    monkeypatch.setattr(
        ingest,
        "compute_fingerprint",
        lambda _path: SimpleNamespace(value_std=float("nan"), policy_entropy_median=0.8),
    )

    out_dir = tmp_path / "out"
    state_dir = tmp_path / "state"
    with pytest.raises(ValueError, match="Degenerate value targets"):
        ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=out_dir,
            state_dir=state_dir,
            board_type="hex8",
            num_players=2,
        )
    assert not list(out_dir.glob("*.npz"))
    assert not list(state_dir.glob("filtered_*.jsonl"))


def test_ingest_summary_games_kept_matches_manifest_and_cleans_temp_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Summary games_kept must match post-filter manifest count and leave no temp JSONL in state_dir."""
    jsonl_path = tmp_path / "two_games.jsonl"
    records = [
        {
            "game_id": f"game-{i}",
            "board_type": "hex8",
            "num_players": 2,
            "status": "completed",
            "moves": [{"policy_target": True, "mcts_policy": {"0": 0.5, "1": 0.5}}],
        }
        for i in (1, 2)
    ]
    jsonl_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    def fake_convert(_files, candidate: Path, *_args, **_kwargs):
        np.savez_compressed(candidate, features=np.zeros((2, 1), dtype=np.float32))
        return SimpleNamespace(
            games_skipped_error=0,
            games_processed=1,
            games_left_out={"incomplete": 1},
            copies_left_out={},
            positions_extracted=2,
        )

    monkeypatch.setattr(ingest, "convert_jsonl_to_npz", fake_convert)
    monkeypatch.setattr(
        ingest,
        "compute_fingerprint",
        lambda _path: SimpleNamespace(value_std=0.5, policy_entropy_median=0.9),
    )

    out_dir = tmp_path / "out"
    state_dir = tmp_path / "state"
    summary = ingest_policy_selfplay_files(
        input_paths=[jsonl_path],
        output_dir=out_dir,
        state_dir=state_dir,
        board_type="hex8",
        num_players=2,
    )

    with np.load(summary.output_npz, allow_pickle=True) as data:
        manifest = json.loads(str(data["supplemental_manifest_json"]))
    assert manifest["games_kept"] == 1
    assert summary.games_kept == 1
    assert not list(state_dir.glob("filtered_*.jsonl"))


@pytest.mark.parametrize("bad_game_id", [None, "", "   ", True, 123, ["g1"]])
def test_ingest_rejects_null_blank_or_non_string_game_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_game_id: object
) -> None:
    """Null, blank, or non-string game_id must fail closed instead of becoming 'None'."""
    jsonl_path = tmp_path / "null_gid.jsonl"
    record = {
        "game_id": bad_game_id,
        "board_type": "hex8",
        "num_players": 2,
        "status": "completed",
        "moves": [{"policy_target": True, "mcts_policy": {"0": 0.5, "1": 0.5}}],
    }
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        ingest,
        "convert_jsonl_to_npz",
        lambda *_a, **_kw: pytest.fail("invalid game_id bypassed validation"),
    )

    state_dir = tmp_path / "state"
    with pytest.raises(ValueError, match="game ID"):
        ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=tmp_path / "out",
            state_dir=state_dir,
            board_type="hex8",
            num_players=2,
        )
    assert not (state_dir / "seen_game_ids.txt").exists()


def test_ingest_ignores_null_provenance_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Null provenance entries must be omitted instead of stored as the literal string 'None'."""
    jsonl_path = tmp_path / "null_prov.jsonl"
    record = {
        "game_id": "prov-null-1",
        "board_type": "hex8",
        "num_players": 2,
        "status": "completed",
        "moves": [{"policy_target": True, "mcts_policy": {"0": 0.5, "1": 0.5}}],
        "provenance": {
            "node_id": None,
            "model_sha": None,
            "opponent_type": "selfplay",
            "engine_mode": None,
        },
    }
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    def fake_convert(_files, candidate: Path, *_args, **_kwargs):
        np.savez_compressed(candidate, features=np.zeros((2, 1), dtype=np.float32))
        return SimpleNamespace(
            games_skipped_error=0,
            games_processed=1,
            games_left_out={},
            copies_left_out={},
            positions_extracted=2,
        )

    monkeypatch.setattr(ingest, "convert_jsonl_to_npz", fake_convert)
    monkeypatch.setattr(
        ingest,
        "compute_fingerprint",
        lambda _path: SimpleNamespace(value_std=0.5, policy_entropy_median=0.9),
    )

    summary = ingest_policy_selfplay_files(
        input_paths=[jsonl_path],
        output_dir=tmp_path / "out",
        state_dir=tmp_path / "state",
        board_type="hex8",
        num_players=2,
    )

    assert summary.provenance["node_ids"] == []
    assert summary.provenance["model_shas"] == []
    assert summary.provenance["model_sha"] == ""
    assert summary.provenance["engine_modes"] == []
    assert summary.provenance["opponent_types"] == ["selfplay"]

    with np.load(summary.output_npz, allow_pickle=True) as data:
        assert str(data["supplemental_node_ids"]) == ""
        assert str(data["supplemental_model_sha"]) == ""
        assert str(data["supplemental_opponent_types"]) == "selfplay"


@pytest.mark.parametrize("bad_flag", ["false", "true", "0", 1, ["yes"]])
def test_ingest_rejects_non_bool_policy_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_flag: object
) -> None:
    """Non-boolean policy_target values (such as 'false') must fail closed instead of evaluating truthy."""
    jsonl_path = tmp_path / "bad_flag.jsonl"
    record = {
        "game_id": "bad-flag-1",
        "board_type": "hex8",
        "num_players": 2,
        "status": "completed",
        "moves": [{"policy_target": bad_flag, "mcts_policy": {"0": 0.5, "1": 0.5}}],
    }
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        ingest,
        "convert_jsonl_to_npz",
        lambda *_a, **_kw: pytest.fail("invalid policy_target bypassed validation"),
    )

    with pytest.raises(ValueError, match="policy_target"):
        ingest_policy_selfplay_files(
            input_paths=[jsonl_path],
            output_dir=tmp_path / "out",
            state_dir=tmp_path / "state",
            board_type="hex8",
            num_players=2,
        )

