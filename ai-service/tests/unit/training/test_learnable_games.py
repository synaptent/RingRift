"""Tests for --learn-from all|measured game selection and equal weighting."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.coordination.pipeline_triggers import PipelineTrigger, TriggerConfig
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training import learnable_games
from app.training.datasets import WeightedRingRiftDataset
from app.training.export_cache import ExportCache
from app.training.export_source_policy import needs_serial_options
from app.training.initial_state import create_initial_state
from app.training.learnable_games import (
    BAD_MARKS,
    NEAR_RANDOM,
    NOT_MEASURED,
    NOT_STATED,
    SMALLER_SEARCH,
    STAND_IN,
    MeasuredPlayer,
    learnable_game_reason,
)
from app.training.search_policy import policy_moves
from app.utils.numpy_utils import safe_load_npz


def _play(seed: int, board: BoardType = BoardType.HEX8):
    rng = random.Random(seed)
    start = state = create_initial_state(board, num_players=2)
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return start, moves, state


@pytest.fixture(scope="module")
def games():
    return [_play(seed) for seed in range(21, 33)]


@pytest.fixture(autouse=True)
def _no_cluster_manifest(monkeypatch):
    def no_manifest():
        raise RuntimeError("tests must not touch the real cluster manifest")

    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", no_manifest)


def _store(
    path: Path,
    game,
    game_id: str,
    *,
    source: str = "selfplay",
    extra_metadata: dict | None = None,
) -> Path:
    start, moves, final = game
    metadata = {"source": source, "termination_reason": "territory"}
    if extra_metadata:
        metadata.update(extra_metadata)
    db = GameReplayDB(str(path))
    try:
        db.store_game(
            game_id=game_id,
            initial_state=start,
            final_state=final,
            moves=moves,
            metadata=metadata,
            store_history_entries=False,
        )
    finally:
        db.close()
    return path


def _export(databases: list[Path], out: Path, *extra: str) -> int:
    from scripts.export_replay_dataset import main

    return main([
        *(part for path in databases for part in ("--db", str(path))),
        "--board-type",
        "hex8",
        "--num-players",
        "2",
        "--output",
        str(out),
        "--encoder-version",
        "v2",
        "--board-aware-encoding",
        "--allow-noncanonical",
        "--no-strict",
        "--min-moves",
        "2",
        *extra,
    ])


def _wt_meta(n_moves: int, think_ms: int = 500, origins: list[str] | None = None) -> dict:
    return {
        "move_selection": "whole-turn-search",
        "move_origins": ["search"] * n_moves if origins is None else origins,
        "player_settings": {"player": "turn_race", "think_time_ms": think_ms},
    }


def _gumbel_meta(n_moves: int, budget: int = 64, origins: list[str] | None = None) -> dict:
    return {
        "engine_mode": "gumbel-mcts",
        "move_selection": "gumbel-search",
        "move_origins": ["search"] * n_moves if origins is None else origins,
        "simulation_budget": budget,
    }


def test_default_list_is_empty_and_center_random_is_never_allowed(monkeypatch) -> None:
    assert learnable_games.MEASURED_PLAYERS == ()

    # MeasuredPlayer itself refuses center-random, stand-in, unknown, or missing player names.
    for bad_name in ("", "   ", "unknown", "UNKNOWN", "center-random", "policy-network+center-random"):
        with pytest.raises(ValueError, match="named player"):
            MeasuredPlayer(
                move_selection=bad_name,
                board_type="hex8",
                num_players=2,
                min_search_size=1,
                search_size_field="simulation_budget",
                report="synthetic-test",
            )

    # Even if a test bypasses MeasuredPlayer validation and injects center-random onto the list,
    # it is still permanently refused as near_random.
    fake_entry = SimpleNamespace(
        move_selection="center-random",
        board_type="hex8",
        num_players=2,
        min_search_size=1,
        search_size_field="simulation_budget",
        report="synthetic-test",
    )
    monkeypatch.setattr(learnable_games, "MEASURED_PLAYERS", (fake_entry,))
    meta = {
        "source": "gumbel_selfplay",
        "engine_mode": "gumbel-mcts",
        "move_selection": "center-random",
        "simulation_budget": 9999,
    }
    assert learnable_game_reason(meta, BoardType.HEX8, 2, 10) == NEAR_RANDOM


@pytest.mark.parametrize("source", ["gauntlet", "gauntlet_gumbel", "gauntlet_eval", "baseline_calibration"])
@pytest.mark.parametrize("missing_selection", [None, "", "   ", "unknown", "UNKNOWN"])
def test_rating_games_without_named_player_are_never_accepted(monkeypatch, source, missing_selection) -> None:
    # Even if a fake entry with an empty/missing/unknown player name is injected into MEASURED_PLAYERS,
    # a game that names no player is always refused as not_stated.
    fake_entries = tuple(
        SimpleNamespace(
            move_selection=name,
            board_type="hex8",
            num_players=2,
            min_search_size=0,
            search_size_field="simulation_budget",
            report="synthetic-test",
        )
        for name in ("", "   ", "unknown", None)
    )
    monkeypatch.setattr(learnable_games, "MEASURED_PLAYERS", fake_entries)
    meta = {"source": source, "simulation_budget": 800}
    if missing_selection is not None:
        meta["move_selection"] = missing_selection
    assert learnable_game_reason(meta, BoardType.HEX8, 2, 10) == NOT_STATED


def test_without_option_and_with_all_keep_same_columns_arrays_and_cache(tmp_path, games, monkeypatch, capsys) -> None:
    cache = ExportCache(cache_dir=tmp_path / "cache")
    monkeypatch.setattr("scripts.export_replay_dataset.get_export_cache", lambda: cache)

    db = _store(tmp_path / "games.db", games[0], "g0")
    out_default = tmp_path / "experimental_default.npz"
    out_all = tmp_path / "experimental_all.npz"

    assert _export([db], out_default, "--single-threaded", "--use-cache") == 0
    capsys.readouterr()
    # Passing --learn-from all explicitly must hit the exact same cache entry as omitting it.
    assert _export([db], out_default, "--single-threaded", "--use-cache", "--learn-from", "all") == 0
    assert "[CACHE HIT]" in capsys.readouterr().out

    assert _export([db], out_all, "--single-threaded", "--learn-from", "all") == 0
    with safe_load_npz(out_default) as a, safe_load_npz(out_all) as b:
        assert "learn_from" not in a.files
        assert "learn_from_left_out" not in a.files
        assert set(a.files) == set(b.files)
        for name in sorted(set(a.files) - {"metadata", "data_checksums"}):
            left, right = a[name], b[name]
            if left.dtype == object:
                assert len(left) == len(right)
                for i in range(len(left)):
                    if isinstance(left[i], np.ndarray):
                        assert np.array_equal(left[i], right[i])
                    else:
                        assert left[i] == right[i]
            else:
                assert np.array_equal(left, right)


def test_all_seven_table_rows_and_exact_per_game_counts(tmp_path, games, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        learnable_games,
        "MEASURED_PLAYERS",
        (
            MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),
            MeasuredPlayer("gumbel-search", "hex8", 2, 64, "gumbel-report"),
        ),
    )

    db1 = tmp_path / "db1.db"
    db2 = tmp_path / "db2.db"

    # Row 1 (bad_marks): wrong length (stored in BOTH DBs to verify counted once!) + unknown word
    _store(db1, games[0], "bad_len_1", extra_metadata=_wt_meta(len(games[0][1]), origins=["search"]))
    _store(db2, games[0], "bad_len_2", extra_metadata=_wt_meta(len(games[0][1]), origins=["search"]))
    bad_words = ["search"] * len(games[1][1])
    bad_words[0] = "bogus"
    _store(db1, games[1], "bad_word", extra_metadata=_wt_meta(len(games[1][1]), origins=bad_words))

    # Row 2 (stand_in): fallback move + policy-network+center-random
    fb_origins = ["search"] * len(games[2][1])
    fb_origins[1] = "fallback"
    _store(db1, games[2], "has_fallback", extra_metadata=_wt_meta(len(games[2][1]), origins=fb_origins))
    _store(db1, games[3], "stand_in_sel", extra_metadata={"move_selection": "policy-network+center-random"})

    # Row 3 (near_random): source & engine_mode claim gumbel, but move_selection says center-random -> out!
    _store(
        db1,
        games[4],
        "disguised_random",
        source="gumbel_selfplay",
        extra_metadata={"engine_mode": "gumbel-mcts", "move_selection": "center-random"},
    )

    # Row 4 (not_stated): missing move_selection + "unknown"
    _store(db1, games[5], "missing_sel", extra_metadata={})
    _store(db1, games[6], "unknown_sel", extra_metadata={"move_selection": "unknown"})

    # Row 5 (not_measured): unlisted move_selection
    _store(db1, games[7], "hybrid_unmeasured", extra_metadata={"move_selection": "hybrid-search"})

    # Row 6 (smaller_search): think_time_ms too small + missing search size
    _store(db1, games[8], "small_wt", extra_metadata=_wt_meta(len(games[8][1]), think_ms=250))
    _store(
        db1,
        games[9],
        "missing_size",
        extra_metadata={"move_selection": "whole-turn-search", "move_origins": ["search"] * len(games[9][1])},
    )

    # Row 7 (accepted): whole-turn-search and gumbel-search meeting their minimums
    _store(db1, games[10], "good_wt", source="whole_turn_selfplay", extra_metadata=_wt_meta(len(games[10][1]), 500))
    _store(db2, games[11], "good_gumbel", source="gumbel_selfplay", extra_metadata=_gumbel_meta(len(games[11][1]), 64))

    out = tmp_path / "experimental_measured.npz"
    # Using --workers 2 proves needs_serial_options auto-dispatches to serial!
    assert (
        _export([db1, db2], out, "--workers", "2", "--policy-targets", "search", "--learn-from", "measured") == 0
    )
    stdout = capsys.readouterr().out
    assert "Learn-from filter (measured): left out 10 games" in stdout

    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"good_wt", "good_gumbel"}
        assert set(map(str, data["engine_modes"])) == {"whole-turn-search", "gumbel-search"}
        assert json.loads(data["learn_from_left_out"].item()) == {
            BAD_MARKS: 2,
            STAND_IN: 2,
            NEAR_RANDOM: 1,
            NOT_STATED: 2,
            NOT_MEASURED: 1,
            SMALLER_SEARCH: 2,
        }
        spec = json.loads(data["learn_from"].item())
        assert spec["mode"] == "measured"
        assert len(spec["players"]) == 2


def test_marked_and_unmarked_copies_go_in_once_in_either_db_order(tmp_path, games, monkeypatch) -> None:
    monkeypatch.setattr(
        learnable_games,
        "MEASURED_PLAYERS",
        (MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),),
    )
    game = games[0]
    db_unmarked = _store(tmp_path / "unmarked.db", game, "unmarked_copy", extra_metadata={})
    db_marked = _store(tmp_path / "marked.db", game, "marked_copy", extra_metadata=_wt_meta(len(game[1]), 500))

    for idx, order in enumerate(([db_unmarked, db_marked], [db_marked, db_unmarked])):
        out = tmp_path / f"experimental_order_{idx}.npz"
        assert _export(order, out, "--single-threaded", "--policy-targets", "search", "--learn-from", "measured") == 0
        with safe_load_npz(out) as data:
            assert set(map(str, data["game_ids"])) == {"marked_copy"}
            assert len(data["values"]) == len(game[1])
            assert json.loads(data["learn_from_left_out"].item()) == {}


async def test_a_file_with_both_options_passes_the_check_before_training(tmp_path, games, monkeypatch) -> None:
    """That check compares a column named policy_targets with numbers, so the rule needs another name."""
    monkeypatch.setattr(
        learnable_games, "MEASURED_PLAYERS", (MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),)
    )
    db = _store(tmp_path / "games.db", games[0], "g0", extra_metadata=_wt_meta(len(games[0][1])))
    folder = tmp_path / "data" / "training"
    folder.mkdir(parents=True)
    options = ("--single-threaded", "--policy-targets", "search", "--learn-from", "measured")
    assert _export([db], tmp_path / "experimental_out.npz", *options) == 0
    (tmp_path / "experimental_out.npz").rename(folder / "hex8_2p.npz")
    with safe_load_npz(folder / "hex8_2p.npz") as data:
        assert data["policy_target_rule"].item() == "search"
        assert json.loads(data["learn_from"].item())["mode"] == "measured"

    config = TriggerConfig(ai_service_root=tmp_path, min_samples_for_training=1, min_npz_size_bytes=0)
    result = await PipelineTrigger(config).check_npz_exists("hex8", 2)
    assert result.passed, result.message


def test_whole_turn_and_gumbel_writers_round_trip_and_equal_weights(tmp_path, games, monkeypatch) -> None:
    from scripts import (
        generate_gumbel_selfplay as ggs,
        run_whole_turn_selfplay as wt,
    )

    monkeypatch.setattr(
        learnable_games,
        "MEASURED_PLAYERS",
        (
            MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),
            MeasuredPlayer("gumbel-search", "hex8", 2, 64, "gumbel-report"),
        ),
    )

    # 1. Real run_whole_turn_selfplay.py writer (stub only the C++ search AI, keep real play_game + metadata + DB writer)
    class _FastStubTurnRaceAI:
        def __init__(self, player_number, config):
            self._rng = random.Random(config.rng_seed)
            self.thoughts = []

        def select_move(self, state):
            choices = policy_moves(state)
            self.thoughts.append({"value": 0.0, "exact": False, "expansions": 1})
            return self._rng.choice(choices)

    monkeypatch.setattr(wt.fts, "get_core", lambda: object())
    monkeypatch.setattr(wt, "TurnRaceAI", _FastStubTurnRaceAI)
    monkeypatch.setattr(wt, "source_hash", lambda: "stub-hash")

    wt_db = tmp_path / "whole_turn.db"
    counts = wt.run(BoardType.HEX8, games=1, cpu_seconds=30.0, seed=101, output=wt_db, think_ms=500, opening_turns=2)
    assert counts["saved"] == 1

    # 2. Real generate_gumbel_selfplay.py writer (save_game_to_db + _provenance)
    start, moves, final = games[0]
    gumbel_result = ggs.GameResult(
        game_id="gumbel_written_1",
        board_type="hex8",
        num_players=2,
        winner=final.winner,
        status=final.game_status.value,
        num_moves=len(moves),
        duration_ms=10.0,
        moves=[m.model_dump(by_alias=True, exclude_none=True, mode="json") for m in moves],
        initial_state=start,
        final_state=final,
        seed=42,
        move_origins=["search"] * len(moves),
    )
    gumbel_cfg = ggs.GumbelSelfplayConfig(board_type="hex8", num_players=2, num_games=1, simulation_budget=64)
    gumbel_db = tmp_path / "gumbel.db"
    db = GameReplayDB(str(gumbel_db))
    try:
        ggs.save_game_to_db(gumbel_result, db, config=gumbel_cfg)
    finally:
        db.close()

    out = tmp_path / "experimental_writers.npz"
    assert (
        _export([wt_db, gumbel_db], out, "--single-threaded", "--policy-targets", "search", "--learn-from", "measured")
        == 0
    )
    with safe_load_npz(out) as data:
        assert set(map(str, data["engine_modes"])) == {"whole-turn-search", "gumbel-search"}
        assert json.loads(data["learn_from_left_out"].item()) == {}

    # 3. Equal weights in both "source" and "quality_combined" when game length / position / winner match.
    # Use two distinct games of the same structure? Even better: construct a controlled pair of equal-length
    # games (game_a vs game_a with one different move would vary length; instead compare positions at the same
    # progress fraction using two exports or two equal-length games). Here we verify exact weight equality
    # across two synthetic games with identical move count by checking both source weighting and quality_combined
    # on a matched-length pair.
    same_len_pair = None
    by_len: dict[int, list] = {}
    for g in games:
        if len(g[1]) >= 60:
            by_len.setdefault(len(g[1]), []).append(g)
    for bucket in by_len.values():
        if len(bucket) >= 2:
            same_len_pair = bucket[:2]
            break
    if same_len_pair is None:
        # Find two distinct seeds with the same move count (>= 60 so total >= MIN_SAMPLES_FOR_TRAINING).
        for seed in range(40, 300):
            g = _play(seed)
            if len(g[1]) < 60:
                continue
            bucket = by_len.setdefault(len(g[1]), [])
            bucket.append(g)
            if len(bucket) >= 2:
                same_len_pair = bucket[:2]
                break
    assert same_len_pair is not None
    g_wt, g_gu = same_len_pair
    eq_db = tmp_path / "equal_weights.db"
    _store(eq_db, g_wt, "wt_eq", source="whole_turn_selfplay", extra_metadata=_wt_meta(len(g_wt[1]), 500))
    _store(eq_db, g_gu, "gu_eq", source="gumbel_selfplay", extra_metadata=_gumbel_meta(len(g_gu[1]), 64))

    out_measured = tmp_path / "experimental_eq_measured.npz"
    assert (
        _export([eq_db], out_measured, "--single-threaded", "--policy-targets", "search", "--learn-from", "measured")
        == 0
    )

    ds_source = WeightedRingRiftDataset(
        str(out_measured), board_type=BoardType.HEX8, weighting="source", filter_empty_policies=False
    )
    assert np.allclose(ds_source.sample_weights, 1.0)

    ds_qc = WeightedRingRiftDataset(
        str(out_measured), board_type=BoardType.HEX8, weighting="quality_combined", filter_empty_policies=False
    )
    with safe_load_npz(out_measured) as data:
        gids = [str(g) for g in data["game_ids"]]
        mnums = [int(m) for m in data["move_numbers"]]
    wt_weights = {m: float(ds_qc.sample_weights[i]) for i, (g, m) in enumerate(zip(gids, mnums, strict=True)) if g == "wt_eq"}
    gu_weights = {m: float(ds_qc.sample_weights[i]) for i, (g, m) in enumerate(zip(gids, mnums, strict=True)) if g == "gu_eq"}
    assert set(wt_weights) == set(gu_weights)
    for move_num in wt_weights:
        assert np.isclose(wt_weights[move_num], gu_weights[move_num])

    # Negative control: with --learn-from all, gumbel_selfplay gets 3x weight over whole_turn_selfplay!
    out_all = tmp_path / "experimental_eq_all.npz"
    assert _export([eq_db], out_all, "--single-threaded", "--learn-from", "all") == 0
    ds_all_source = WeightedRingRiftDataset(
        str(out_all), board_type=BoardType.HEX8, weighting="source", filter_empty_policies=False
    )
    with safe_load_npz(out_all) as data:
        gids_all = [str(g) for g in data["game_ids"]]
    wt_src = {round(float(ds_all_source.sample_weights[i]), 6) for i, g in enumerate(gids_all) if g == "wt_eq"}
    gu_src = {round(float(ds_all_source.sample_weights[i]), 6) for i, g in enumerate(gids_all) if g == "gu_eq"}
    assert len(wt_src) == 1 and len(gu_src) == 1
    assert np.isclose(next(iter(gu_src)) / next(iter(wt_src)), 3.0)


@pytest.mark.parametrize(
    "bad_flags,match",
    [
        (["--learn-from", "measured"], "--policy-targets search"),
        (["--learn-from", "measured", "--policy-targets", "all"], "--policy-targets search"),
        (["--learn-from", "measured", "--policy-targets", "search", "--quality-tier", "standard"], "--quality-tier"),
        (["--learn-from", "measured", "--policy-targets", "search", "--quality-tier", "bootstrap"], "--quality-tier"),
        (["--learn-from", "measured", "--policy-targets", "search", "--quality-weighted"], "--quality-weighted"),
    ],
)
def test_refused_option_combinations(tmp_path, games, bad_flags, match) -> None:
    db = _store(tmp_path / "games.db", games[0], "g0")
    out = tmp_path / "experimental_refused.npz"
    with pytest.raises(ValueError, match=match):
        _export([db], out, "--single-threaded", *bad_flags)
    assert not out.exists()


def test_single_db_wrapper_passes_learn_from_and_policy_targets(tmp_path, games, monkeypatch) -> None:
    from scripts.export_replay_dataset import export_replay_dataset

    monkeypatch.setattr(
        learnable_games,
        "MEASURED_PLAYERS",
        (MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),),
    )
    db = _store(tmp_path / "single.db", games[0], "g0", extra_metadata=_wt_meta(len(games[0][1]), 500))
    out = tmp_path / "experimental_wrapper.npz"

    with pytest.raises(ValueError, match="--policy-targets search"):
        export_replay_dataset(str(db), BoardType.HEX8, 2, str(out), learn_from="measured", policy_targets="all")

    export_replay_dataset(
        str(db),
        BoardType.HEX8,
        2,
        str(out),
        encoder_version="v2",
        fail_on_orphans=False,
        policy_targets="search",
        learn_from="measured",
    )
    with safe_load_npz(out) as data:
        assert json.loads(data["learn_from"].item())["mode"] == "measured"


def test_append_sums_learn_from_left_out_and_refuses_other_list(tmp_path, games, monkeypatch) -> None:
    list_a = (MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report-v1"),)
    list_b = (MeasuredPlayer("whole-turn-search", "hex8", 2, 600, "wt-report-v2"),)
    monkeypatch.setattr(learnable_games, "MEASURED_PLAYERS", list_a)

    db1 = tmp_path / "db1.db"
    _store(db1, games[0], "ok1", extra_metadata=_wt_meta(len(games[0][1]), 500))
    _store(db1, games[1], "nr1", extra_metadata={"move_selection": "center-random"})

    db2 = tmp_path / "db2.db"
    _store(db2, games[2], "ok2", extra_metadata=_wt_meta(len(games[2][1]), 500))
    _store(db2, games[3], "nr2", extra_metadata={"move_selection": "center-random"})
    _store(db2, games[4], "ns2", extra_metadata={})

    db3 = _store(tmp_path / "db3.db", games[5], "ok3", extra_metadata=_wt_meta(len(games[5][1]), 600))

    out = tmp_path / "experimental_append.npz"
    assert _export([db1], out, "--single-threaded", "--policy-targets", "search", "--learn-from", "measured") == 0
    assert (
        _export([db2], out, "--single-threaded", "--append", "--policy-targets", "search", "--learn-from", "measured")
        == 0
    )
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"ok1", "ok2"}
        assert json.loads(data["learn_from_left_out"].item()) == {NEAR_RANDOM: 2, NOT_STATED: 1}

    # Changing the accepted-players list must refuse append and leave the existing file untouched.
    before = out.read_bytes()
    monkeypatch.setattr(learnable_games, "MEASURED_PLAYERS", list_b)
    with pytest.raises(ValueError, match="Cannot append"):
        _export([db3], out, "--single-threaded", "--append", "--policy-targets", "search", "--learn-from", "measured")
    assert out.read_bytes() == before

    # Appending with --learn-from all to a measured file must also be refused.
    with pytest.raises(ValueError, match="Cannot append"):
        _export([db3], out, "--single-threaded", "--append", "--policy-targets", "search", "--learn-from", "all")
    assert out.read_bytes() == before


def test_cache_misses_when_measured_players_list_changes(tmp_path, games, monkeypatch, capsys) -> None:
    cache = ExportCache(cache_dir=tmp_path / "cache")
    monkeypatch.setattr("scripts.export_replay_dataset.get_export_cache", lambda: cache)

    list_a = (MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),)
    list_b = (
        MeasuredPlayer("whole-turn-search", "hex8", 2, 500, "wt-report"),
        MeasuredPlayer("gumbel-search", "hex8", 2, 64, "gumbel-report"),
    )

    db = tmp_path / "cache_list.db"
    _store(db, games[0], "wt0", extra_metadata=_wt_meta(len(games[0][1]), 500))
    _store(db, games[1], "gu1", source="gumbel_selfplay", extra_metadata=_gumbel_meta(len(games[1][1]), 64))
    out = tmp_path / "experimental_cached_measured.npz"

    monkeypatch.setattr(learnable_games, "MEASURED_PLAYERS", list_a)
    assert (
        _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "search", "--learn-from", "measured")
        == 0
    )
    capsys.readouterr()
    assert (
        _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "search", "--learn-from", "measured")
        == 0
    )
    assert "[CACHE HIT]" in capsys.readouterr().out
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"wt0"}

    # Expanding the accepted-players list MUST miss the cache and include gu1.
    monkeypatch.setattr(learnable_games, "MEASURED_PLAYERS", list_b)
    assert (
        _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "search", "--learn-from", "measured")
        == 0
    )
    assert "[CACHE MISS]" in capsys.readouterr().out
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"wt0", "gu1"}


def test_no_games_left_names_reasons_and_preserves_existing_file(tmp_path, games, capsys) -> None:
    # Uses the real default empty MEASURED_PLAYERS = () with no monkeypatch.
    db = tmp_path / "empty_result.db"
    _store(db, games[0], "wt0", extra_metadata=_wt_meta(len(games[0][1]), 500))
    _store(db, games[1], "nr1", extra_metadata={"move_selection": "center-random"})
    out = tmp_path / "experimental_existing.npz"
    out.write_bytes(b"preserve-me")

    rc = _export([db], out, "--single-threaded", "--policy-targets", "search", "--learn-from", "measured")
    assert rc == 1
    assert out.read_bytes() == b"preserve-me"
    stdout = capsys.readouterr().out
    assert "No games left under --learn-from measured" in stdout
    assert NOT_MEASURED in stdout
    assert NEAR_RANDOM in stdout


def test_needs_serial_options_and_help_text(capsys) -> None:
    args = SimpleNamespace(
        max_move_index=None,
        parity_fixtures_dir=None,
        exclude_recovery=False,
        no_rank_aware_values=False,
        min_quality=None,
        min_elo=None,
        quality_tier="bootstrap",
        quality_weighted=False,
        policy_targets="all",
        learn_from="all",
    )
    assert not needs_serial_options(args)
    args.learn_from = "measured"
    assert needs_serial_options(args)

    from scripts.export_replay_dataset import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(["--help"])
    compact = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    assert "--learn-from" in compact
    assert "source" in compact
    assert "imported file" in compact
