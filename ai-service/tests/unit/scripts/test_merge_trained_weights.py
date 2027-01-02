"""Regression tests for scripts/merge_trained_weights.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ai.heuristic_weights import HEURISTIC_WEIGHT_PROFILES, load_trained_profiles_if_available
from scripts import merge_trained_weights


def _write_json(path: Path, raw: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "raw_payload",
    [
        "[]",
        "null",
        '{"weights": null, "num_players": 2, "fitness": 0.5}',
        '{"weights": [1.0], "num_players": 2, "fitness": 0.5}',
        '{"weights": {}, "num_players": 2, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": "bad"}, "num_players": 2, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": true}, "num_players": 2, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": NaN}, "num_players": 2, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": Infinity}, "num_players": 2, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": 2, "fitness": NaN}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": 2, "fitness": Infinity}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": 2, "fitness": true}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": 2, "fitness": "high"}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": true, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": 0, "fitness": 0.5}',
        '{"weights": {"WEIGHT_STACK_CONTROL": 1.0}, "num_players": "2", "fitness": 0.5}',
    ],
)
def test_load_weights_file_rejects_malformed_payloads(tmp_path: Path, raw_payload: str) -> None:
    """Malformed JSON roots, weights, fitness, or num_players must raise ValueError."""
    path = _write_json(tmp_path / "bad_2p.json", raw_payload)
    with pytest.raises(ValueError):
        merge_trained_weights.load_weights_file(str(path))


@pytest.mark.parametrize(
    "raw_meta",
    [
        "null",
        "[]",
        '{"num_players": true}',
        '{"num_players": "3"}',
        '{"num_players": 99}',
    ],
)
def test_get_num_players_from_path_ignores_malformed_run_meta(
    tmp_path: Path, raw_meta: str
) -> None:
    """Malformed run_meta.json must not crash or return invalid player counts."""
    run_dir = tmp_path / "run_3p"
    _write_json(run_dir / "run_meta.json", raw_meta)
    weights_path = _write_json(run_dir / "best_weights.json", "{}")

    assert merge_trained_weights.get_num_players_from_path(str(weights_path)) == 3


def test_merge_weights_average_skips_corrupt_and_nan_files(tmp_path: Path) -> None:
    """Corrupt non-dict and NaN weight files are skipped instead of crashing or poisoning output."""
    good = _write_json(
        tmp_path / "good_2p.json",
        json.dumps({"weights": {"WEIGHT_STACK_CONTROL": 10.0}, "num_players": 2, "fitness": 0.8}),
    )
    bad_root = _write_json(tmp_path / "list_2p.json", "[1, 2, 3]")
    bad_nan = _write_json(
        tmp_path / "nan_2p.json",
        '{"weights": {"WEIGHT_STACK_CONTROL": NaN}, "num_players": 2, "fitness": 0.9}',
    )

    merged, num_players, meta = merge_trained_weights.merge_weights_average(
        [str(bad_root), str(bad_nan), str(good)],
        mode="fitness-weighted",
    )

    assert num_players == 2
    assert merged["WEIGHT_STACK_CONTROL"] == pytest.approx(10.0)
    assert meta["source_files"] == [str(good)]


def test_expand_glob_patterns_skips_directories(tmp_path: Path) -> None:
    """Glob expansion must only return regular files, never matching directories."""
    (tmp_path / "run_a.json").mkdir()
    real_file = _write_json(tmp_path / "run_b.json", '{"WEIGHT_STACK_CONTROL": 1.0}')

    files = merge_trained_weights.expand_glob_patterns([str(tmp_path / "*.json")])

    assert files == [str(real_file)]


def test_main_player_specific_respects_mode_equal_and_loads_in_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--mode equal must apply in --input-2p/3p/4p mode and output valid profile JSON."""
    f1 = _write_json(
        tmp_path / "r1_2p.json",
        json.dumps({"weights": {"WEIGHT_STACK_CONTROL": 10.0}, "num_players": 2, "fitness": 0.9}),
    )
    f2 = _write_json(
        tmp_path / "r2_2p.json",
        json.dumps({"weights": {"WEIGHT_STACK_CONTROL": 20.0}, "num_players": 2, "fitness": 0.1}),
    )
    out = tmp_path / "profiles.json"

    merge_trained_weights.main(
        ["--input-2p", str(f1), "--input-2p", str(f2), "--mode", "equal", "--output", str(out)]
    )

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["profiles"]["heuristic_v1_2p"]["WEIGHT_STACK_CONTROL"] == pytest.approx(15.0)
    assert payload["metadata"]["profiles"]["heuristic_v1_2p"]["merge_mode"] == "equal"

    # End-to-end compatibility check with live AI service loader.
    monkeypatch.setitem(HEURISTIC_WEIGHT_PROFILES, "heuristic_v1_2p", dict(HEURISTIC_WEIGHT_PROFILES["heuristic_v1_2p"]))
    loaded = load_trained_profiles_if_available(str(out), mode="suffix", suffix="_test_merge")
    assert loaded["heuristic_v1_2p_test_merge"]["WEIGHT_STACK_CONTROL"] == pytest.approx(15.0)
    HEURISTIC_WEIGHT_PROFILES.pop("heuristic_v1_2p_test_merge", None)


def test_main_rejects_directory_output_upfront(tmp_path: Path) -> None:
    """Passing an existing directory as --output must exit 2 via parser.error."""
    f1 = _write_json(
        tmp_path / "r1_2p.json",
        json.dumps({"weights": {"WEIGHT_STACK_CONTROL": 10.0}, "num_players": 2, "fitness": 0.8}),
    )
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()

    with pytest.raises(SystemExit) as exc_info:
        merge_trained_weights.main(["--input", str(f1), "--output", str(out_dir)])
    assert exc_info.value.code == 2


def test_main_player_specific_exits_cleanly_on_player_count_mismatch(tmp_path: Path) -> None:
    """Mismatched player count under --input-2p must exit 1 cleanly instead of uncaught traceback."""
    wrong = _write_json(
        tmp_path / "r1_3p.json",
        json.dumps({"weights": {"WEIGHT_STACK_CONTROL": 10.0}, "num_players": 3, "fitness": 0.8}),
    )
    out = tmp_path / "profiles.json"

    with pytest.raises(SystemExit) as exc_info:
        merge_trained_weights.main(["--input-2p", str(wrong), "--output", str(out)])
    assert exc_info.value.code == 1
    assert not out.exists()
