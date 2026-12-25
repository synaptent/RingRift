"""Tests for --policy-targets all|search move-target selection in training export."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.export_cache import ExportCache
from app.training.export_source_policy import needs_serial_options
from app.training.initial_state import create_initial_state
from app.training.move_targets import (
    USE_NONE,
    USE_PLAYED_MOVE,
    USE_SEARCH_PROBS,
    select_move_target,
    validate_move_origins,
)
from app.training.search_policy import policy_moves, search_key
from app.utils.numpy_utils import safe_load_npz


def _play(seed: int, board: BoardType = BoardType.HEX8):
    rng = random.Random(seed)
    start = state = create_initial_state(board, num_players=2)
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return start, moves, state


def _choice_move_indices(game) -> list[int]:
    """Move indices where at least two legal moves exist (so move_probs can be stored)."""
    state, moves, _ = game
    indices = []
    for idx, move in enumerate(moves):
        if len(policy_moves(state)) >= 2:
            indices.append(idx)
        state = GameEngine.apply_move(state, move)
    return indices


@pytest.fixture(scope="module")
def game_a():
    return _play(11)


@pytest.fixture(scope="module")
def game_b():
    return _play(12)


@pytest.fixture(scope="module")
def game_c():
    return _play(13)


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


def _add_probabilities_at(path: Path, game, game_id: str, move_indices: list[int]) -> None:
    """Attach valid 2-way search move_probs at specific move indices."""
    state, moves, _ = game
    target_set = set(move_indices)
    with closing(sqlite3.connect(path)) as conn:
        for idx, move in enumerate(moves):
            if idx in target_set:
                choices = policy_moves(state)[:2]
                assert len(choices) == 2
                probs = {search_key(choices[0]): 0.75, search_key(choices[1]): 0.25}
                conn.execute(
                    "UPDATE game_moves SET move_probs = ? WHERE game_id = ? AND move_number = ?",
                    (json.dumps(probs), game_id, idx),
                )
            state = GameEngine.apply_move(state, move)
        conn.commit()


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


def _assert_arrays_equal(first: Path, second: Path, *, exclude: set[str]) -> None:
    with safe_load_npz(first) as a, safe_load_npz(second) as b:
        assert set(a.files) - exclude == set(b.files) - exclude
        for name in sorted(set(a.files) - exclude):
            left, right = a[name], b[name]
            if left.dtype == object:
                assert len(left) == len(right), f"length mismatch on {name}"
                for i in range(len(left)):
                    if isinstance(left[i], np.ndarray):
                        assert np.array_equal(left[i], right[i]), f"mismatch at {name}[{i}]"
                    else:
                        assert left[i] == right[i], f"mismatch at {name}[{i}]"
            else:
                assert np.array_equal(left, right), f"mismatch on {name}"


def test_rule_function_covers_all_six_rows_and_validation() -> None:
    # Row 1: fallback always produces None, even with search probs
    assert select_move_target("fallback", has_search_probs=True, move_selection="hybrid-search") == (
        USE_NONE,
        "fallback",
    )
    assert select_move_target("fallback", has_search_probs=False) == (USE_NONE, "fallback")

    # Row 2: search probs kept for unmarked, search, and random
    for origin in (None, "search", "random"):
        assert select_move_target(origin, has_search_probs=True) == (USE_SEARCH_PROBS, "search_probs")

    # Row 3: marked search without probs -> played move
    assert select_move_target("search", has_search_probs=False) == (USE_PLAYED_MOVE, "search_played")

    # Row 4: random, forced, drawn -> None (forced/drawn even with probs)
    assert select_move_target("random", has_search_probs=False) == (USE_NONE, "random")
    for origin in ("forced", "drawn"):
        assert select_move_target(origin, has_search_probs=False) == (USE_NONE, origin)
        assert select_move_target(origin, has_search_probs=True) == (USE_NONE, origin)

    # Row 5: unmarked hybrid-search / maxn-search -> played move
    for sel in ("hybrid-search", "maxn-search"):
        assert select_move_target(None, has_search_probs=False, move_selection=sel) == (
            USE_PLAYED_MOVE,
            "unmarked_search_played",
        )

    # Row 6: everything else -> None
    for sel in (
        "center-random",
        "heuristic-weights",
        "policy-network",
        "policy-network+center-random",
        "unknown",
        "",
        None,
    ):
        assert select_move_target(None, has_search_probs=False, move_selection=sel) == (
            USE_NONE,
            "unmarked_other",
        )

    # move_origins validation
    assert validate_move_origins({}, 3) == (None, None)
    assert validate_move_origins({"move_origins": None}, 3) == (None, None)
    assert validate_move_origins({"move_origins": ["search", "random", "forced"]}, 3) == (
        ("search", "random", "forced"),
        None,
    )
    assert validate_move_origins({"move_origins": ["search", "random"]}, 3) == (None, "wrong_length")
    assert validate_move_origins({"move_origins": "search"}, 6) == (None, "wrong_length")
    assert validate_move_origins({"move_origins": ["search", "mcts", "forced"]}, 3) == (
        None,
        "unknown_word",
    )
    assert validate_move_origins({"move_origins": ["search", 123, "forced"]}, 3) == (
        None,
        "unknown_word",
    )


def test_default_and_all_produce_identical_arrays_and_columns(tmp_path, game_a) -> None:
    db = _store(tmp_path / "games.db", game_a, "g1")
    out_default = tmp_path / "experimental_default.npz"
    out_all = tmp_path / "experimental_all.npz"

    assert _export([db], out_default, "--single-threaded") == 0
    assert _export([db], out_all, "--single-threaded", "--policy-targets", "all") == 0

    with safe_load_npz(out_default) as d_default, safe_load_npz(out_all) as d_all:
        assert "policy_target_rule" not in d_default.files
        assert "policy_target_rule" not in d_all.files
    _assert_arrays_equal(out_default, out_all, exclude={"metadata", "data_checksums"})


def test_search_keeps_all_non_policy_arrays_identical_to_all(tmp_path, game_a) -> None:
    n_moves = len(game_a[1])
    origins = ["search" if i % 2 == 0 else "random" for i in range(n_moves)]
    db = _store(tmp_path / "games.db", game_a, "g1", extra_metadata={"move_origins": origins})

    out_all = tmp_path / "experimental_all.npz"
    out_search = tmp_path / "experimental_search.npz"
    assert _export([db], out_all, "--single-threaded", "--policy-targets", "all") == 0
    assert _export([db], out_search, "--single-threaded", "--policy-targets", "search") == 0

    _assert_arrays_equal(
        out_all,
        out_search,
        exclude={
            "policy_indices", "policy_values", "max_policy_index", "policy_target_rule", "metadata", "data_checksums",
        },
    )
    with safe_load_npz(out_search) as data:
        assert data["policy_target_rule"].item() == "search"
        assert len(data["values"]) == n_moves
        for i in range(n_moves):
            if i % 2 == 0:
                assert len(data["policy_indices"][i]) == 1
                assert len(data["policy_values"][i]) == 1
            else:
                assert len(data["policy_indices"][i]) == 0
                assert len(data["policy_values"][i]) == 0


def test_each_row_of_table_in_real_export(tmp_path, game_a, game_b, game_c) -> None:
    # Game 1: exercises rows 1, 2 (search + random with probs), 3 (search no probs),
    # and 4 (random, forced, drawn — including forced & drawn WITH probs).
    choices_a = _choice_move_indices(game_a)
    assert len(choices_a) >= 6
    n_a = len(game_a[1])
    origins_a = ["forced"] * n_a
    # Row 1: fallback with probs, and fallback without probs
    idx_fb_probs = choices_a[0]
    origins_a[idx_fb_probs] = "fallback"
    idx_fb_plain = next(i for i in range(n_a) if i not in set(choices_a[:6]))
    origins_a[idx_fb_plain] = "fallback"
    # Row 2: search + probs, random + probs
    idx_s_probs = choices_a[1]
    origins_a[idx_s_probs] = "search"
    idx_r_probs = choices_a[2]
    origins_a[idx_r_probs] = "random"
    # Row 3: search without probs
    idx_s_plain = choices_a[3]
    origins_a[idx_s_plain] = "search"
    # Row 4: random without probs, forced with probs, drawn with probs
    idx_r_plain = choices_a[4]
    origins_a[idx_r_plain] = "random"
    idx_drawn_probs = choices_a[5]
    origins_a[idx_drawn_probs] = "drawn"

    db_marked = _store(tmp_path / "marked.db", game_a, "marked", extra_metadata={"move_origins": origins_a})
    _add_probabilities_at(db_marked, game_a, "marked", [idx_fb_probs, idx_s_probs, idx_r_probs, idx_drawn_probs])

    # Game 2: row 2 (unmarked with probs) + row 6 (unmarked center-random, even with gumbel source/engine_mode)
    choices_b = _choice_move_indices(game_b)
    db_unmarked_other = _store(
        tmp_path / "unmarked_other.db",
        game_b,
        "unmarked_other",
        source="gumbel_selfplay",
        extra_metadata={"engine_mode": "gumbel-mcts", "move_selection": "center-random"},
    )
    _add_probabilities_at(db_unmarked_other, game_b, "unmarked_other", [choices_b[0]])

    # Game 3: row 5 (unmarked hybrid-search -> played move)
    db_hybrid = _store(
        tmp_path / "hybrid.db",
        game_c,
        "hybrid",
        extra_metadata={"move_selection": "hybrid-search"},
    )

    out = tmp_path / "experimental_table.npz"
    # Note: default workers (>1) must auto-switch to serial via needs_serial_options!
    assert _export([db_marked, db_unmarked_other, db_hybrid], out, "--workers", "2", "--policy-targets", "search") == 0

    with safe_load_npz(out) as data:
        by_game_move: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        for i in range(len(data["values"])):
            by_game_move[(str(data["game_ids"][i]), int(data["move_numbers"][i]))] = (
                data["policy_indices"][i],
                data["policy_values"][i],
            )

        # Row 1: fallback with and without probs -> empty
        assert len(by_game_move[("marked", idx_fb_probs)][0]) == 0
        assert len(by_game_move[("marked", idx_fb_plain)][0]) == 0
        # Row 2: search+probs, random+probs, unmarked+probs -> soft probs (2 entries summing to 1.0)
        for gid, midx in (("marked", idx_s_probs), ("marked", idx_r_probs), ("unmarked_other", choices_b[0])):
            p_idx, p_val = by_game_move[(gid, midx)]
            assert len(p_idx) == 2
            assert np.isclose(float(np.sum(p_val)), 1.0)
        # Row 3: search without probs -> 1-hot played move
        p_idx, p_val = by_game_move[("marked", idx_s_plain)]
        assert len(p_idx) == 1 and np.isclose(float(p_val[0]), 1.0)
        # Row 4: random without probs, drawn even with probs, forced -> empty
        assert len(by_game_move[("marked", idx_r_plain)][0]) == 0
        assert len(by_game_move[("marked", idx_drawn_probs)][0]) == 0
        # Row 5: unmarked hybrid-search -> all played moves 1-hot
        for midx in range(len(game_c[1])):
            p_idx, p_val = by_game_move[("hybrid", midx)]
            assert len(p_idx) == 1 and np.isclose(float(p_val[0]), 1.0)
        # Row 6: unmarked center-random (despite source="gumbel_selfplay", engine_mode="gumbel-mcts") -> empty
        for midx in range(len(game_b[1])):
            if midx != choices_b[0]:
                assert len(by_game_move[("unmarked_other", midx)][0]) == 0


def test_bad_move_origins_games_are_left_out_and_counted(tmp_path, game_a, game_b, game_c, capsys) -> None:
    db = tmp_path / "mixed_bad.db"
    _store(db, game_a, "wrong_len", extra_metadata={"move_origins": ["search"] * (len(game_a[1]) - 1)})
    bad_words = ["search"] * len(game_b[1])
    bad_words[0] = "bogus_origin"
    _store(db, game_b, "bad_word", extra_metadata={"move_origins": bad_words})
    _store(db, game_c, "valid_game", extra_metadata={"move_origins": ["search"] * len(game_c[1])})

    out = tmp_path / "experimental_bad_marks.npz"
    assert _export([db], out, "--single-threaded", "--policy-targets", "search") == 0
    stdout = capsys.readouterr().out
    assert "wrong_length 1" in stdout
    assert "unknown_word 1" in stdout
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"valid_game"}


def test_uses_chosen_copy_marks_when_switching_copies(tmp_path, game_a) -> None:
    n_moves = len(game_a[1])
    choices = _choice_move_indices(game_a)[:2]
    # Copy 1 in db1 has no probs and all "random" marks; Copy 2 in db2 has 2 probs and all "search" marks.
    db1 = _store(tmp_path / "db1.db", game_a, "copy_a", extra_metadata={"move_origins": ["random"] * n_moves})
    db2 = _store(tmp_path / "db2.db", game_a, "copy_b", extra_metadata={"move_origins": ["search"] * n_moves})
    _add_probabilities_at(db2, game_a, "copy_b", choices)

    out = tmp_path / "experimental_copy_switch.npz"
    # db1 comes first, so loaded is copy_a while chosen is copy_b (more move_probs).
    assert _export([db1, db2], out, "--single-threaded", "--policy-targets", "search") == 0
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {"copy_b"}
        # Every position must have a target from copy_b's "search" marks (2 soft + rest 1-hot).
        assert all(len(p) >= 1 for p in data["policy_indices"])
        assert sum(len(p) == 2 for p in data["policy_indices"]) == 2


def test_mixed_empty_and_normal_targets_load_and_train_one_step(tmp_path, game_a, game_b) -> None:
    from app.training.datasets import RingRiftDataset
    from app.training.train_step import TrainStepConfig, compute_policy_loss

    n_a, n_b = len(game_a[1]), len(game_b[1])
    db = tmp_path / "train.db"
    _store(db, game_a, "g_train_a", extra_metadata={"move_origins": ["search" if i % 2 == 0 else "random" for i in range(n_a)]})
    _store(db, game_b, "g_train_b", extra_metadata={"move_origins": ["search" if i % 2 == 0 else "random" for i in range(n_b)]})
    out = tmp_path / "experimental_train.npz"
    assert _export([db], out, "--single-threaded", "--policy-targets", "search") == 0

    total = n_a + n_b
    # With filter_empty_policies=False (TrainConfig.allow_empty_policies default), ALL rows load.
    ds = RingRiftDataset(str(out), board_type=BoardType.HEX8, filter_empty_policies=False)
    assert len(ds) == total
    # With filter_empty_policies=True (loader default), empty-policy rows disappear.
    ds_filtered = RingRiftDataset(str(out), board_type=BoardType.HEX8, filter_empty_policies=True)
    assert 0 < len(ds_filtered) < total

    # Collect one mini-batch containing both empty and non-empty policy rows.
    features_b, globals_b, values_b, policies_b = [], [], [], []
    for i in range(min(8, len(ds))):
        feat, glob, val, pol = ds[i]
        features_b.append(feat)
        globals_b.append(glob)
        values_b.append(val)
        policies_b.append(pol)
    x = torch.stack(features_b)
    v_target = torch.stack(values_b)
    p_target = torch.stack(policies_b)
    assert (p_target.sum(dim=1) == 0).any()
    assert (p_target.sum(dim=1) > 0).any()

    # Tiny linear probe model: one real forward + masked policy loss + value loss + backward + step.
    in_dim = x.shape[1] * x.shape[2] * x.shape[3]
    policy_dim = p_target.shape[1]
    torch.manual_seed(0)
    policy_head = torch.nn.Linear(in_dim, policy_dim)
    value_head = torch.nn.Linear(in_dim, 1)
    optimizer = torch.optim.SGD(list(policy_head.parameters()) + list(value_head.parameters()), lr=1e-3)

    flat = x.reshape(x.shape[0], -1)
    policy_logits = policy_head(flat)
    value_pred = value_head(flat).squeeze(-1)

    policy_loss, _ = compute_policy_loss(
        policy_logits, p_target, TrainStepConfig(), v_target.reshape(-1), torch.device("cpu")
    )
    value_loss = torch.nn.functional.mse_loss(value_pred, v_target.reshape(-1))
    loss = policy_loss + value_loss
    assert torch.isfinite(policy_loss)
    assert torch.isfinite(value_loss)
    assert torch.isfinite(loss)

    optimizer.zero_grad()
    loss.backward()
    for param in list(policy_head.parameters()) + list(value_head.parameters()):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    optimizer.step()


def test_append_refuses_mismatched_policy_targets_and_allows_matching(tmp_path, game_a, game_b) -> None:
    db1 = _store(tmp_path / "db1.db", game_a, "g1", extra_metadata={"move_origins": ["search"] * len(game_a[1])})
    db2 = _store(tmp_path / "db2.db", game_b, "g2", extra_metadata={"move_origins": ["search"] * len(game_b[1])})

    # all -> append search: refused, file untouched
    out_all = tmp_path / "experimental_all.npz"
    assert _export([db1], out_all, "--single-threaded", "--policy-targets", "all") == 0
    before = out_all.read_bytes()
    with pytest.raises(ValueError, match="Cannot append"):
        _export([db2], out_all, "--single-threaded", "--append", "--policy-targets", "search")
    assert out_all.read_bytes() == before

    # search -> append all: refused, file untouched
    out_search = tmp_path / "experimental_search.npz"
    assert _export([db1], out_search, "--single-threaded", "--policy-targets", "search") == 0
    before_search = out_search.read_bytes()
    with pytest.raises(ValueError, match="Cannot append"):
        _export([db2], out_search, "--single-threaded", "--append", "--policy-targets", "all")
    assert out_search.read_bytes() == before_search

    # search -> append search: succeeds
    assert _export([db2], out_search, "--single-threaded", "--append", "--policy-targets", "search") == 0
    with safe_load_npz(out_search) as data:
        assert set(map(str, data["game_ids"])) == {"g1", "g2"}
        assert data["policy_target_rule"].item() == "search"


def test_cache_key_separates_all_and_search(tmp_path, game_a, monkeypatch, capsys) -> None:
    cache = ExportCache(cache_dir=tmp_path / "cache")
    monkeypatch.setattr("scripts.export_replay_dataset.get_export_cache", lambda: cache)

    n_moves = len(game_a[1])
    origins = ["search" if i % 2 == 0 else "random" for i in range(n_moves)]
    db = _store(tmp_path / "db.db", game_a, "g1", extra_metadata={"move_origins": origins})
    out = tmp_path / "experimental_cached.npz"

    assert _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "all") == 0
    capsys.readouterr()
    assert _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "all") == 0
    assert "[CACHE HIT]" in capsys.readouterr().out

    # Switching to --policy-targets search MUST miss the cache and rewrite with empty targets.
    assert _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "search") == 0
    assert "[CACHE MISS]" in capsys.readouterr().out
    with safe_load_npz(out) as data:
        assert data["policy_target_rule"].item() == "search"
        assert any(len(p) == 0 for p in data["policy_indices"])

    # Repeating search hits the cache.
    assert _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "search") == 0
    assert "[CACHE HIT]" in capsys.readouterr().out

    # Switching back to all misses the cache.
    assert _export([db], out, "--single-threaded", "--use-cache", "--policy-targets", "all") == 0
    assert "[CACHE MISS]" in capsys.readouterr().out
    with safe_load_npz(out) as data:
        assert "policy_target_rule" not in data.files


def test_zero_move_targets_stops_with_clear_message_and_preserves_existing(tmp_path, game_a, capsys) -> None:
    db = _store(tmp_path / "random_only.db", game_a, "g1", extra_metadata={"move_selection": "center-random"})
    out = tmp_path / "experimental_existing.npz"
    out.write_bytes(b"keep-existing-file")

    rc = _export([db], out, "--single-threaded", "--policy-targets", "search")
    assert rc == 1
    assert out.read_bytes() == b"keep-existing-file"
    stdout = capsys.readouterr().out
    assert "No move targets left" in stdout
    assert "unmarked_other" in stdout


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
    )
    assert not needs_serial_options(args)
    args.policy_targets = "search"
    assert needs_serial_options(args)

    from scripts.export_replay_dataset import _parse_args

    # Verify help text warns about --filter-empty-policies (join argparse hyphen wraps).
    with pytest.raises(SystemExit):
        _parse_args(["--help"])
    help_text = capsys.readouterr().out
    compact = " ".join(help_text.split()).replace("- ", "-")
    assert "--policy-targets" in compact
    assert "--filter-empty-policies" in compact
