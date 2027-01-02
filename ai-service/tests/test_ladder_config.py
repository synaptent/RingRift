import os
import sys

import pytest

# Ensure app package is importable when running tests directly.
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from app.ai.heuristic_ai import HeuristicAI
from app.config import ladder_config as ladder_config_mod
from app.config.ladder_config import (
    LadderTierConfig,
    get_effective_ladder_config,
    get_ladder_tier_config,
    list_ladder_tiers,
)
from app.models import AIType, BoardType
from app.training import tier_eval_runner as runner
from app.training.tier_eval_config import get_tier_config


def test_square8_two_player_ladder_entries_exist() -> None:
    """Ladder configs exist for square8 2p D2/D4/D6/D8 with expected types."""
    expected = {
        2: AIType.HEURISTIC,
        4: AIType.MINIMAX,
        6: AIType.DESCENT,
        # Levels 8-10 are level 7 with more time; square8 2p level 7 is
        # descent with the network.
        8: AIType.DESCENT,
    }

    for difficulty, expected_ai_type in expected.items():
        cfg = get_ladder_tier_config(difficulty, BoardType.SQUARE8, 2)
        assert isinstance(cfg, LadderTierConfig)
        assert cfg.difficulty == difficulty
        assert cfg.board_type == BoardType.SQUARE8
        assert cfg.num_players == 2
        assert cfg.ai_type == expected_ai_type
        assert cfg.think_time_ms >= 0
        assert 0.0 <= cfg.randomness <= 1.0


def test_square8_two_player_level_7_uses_the_network() -> None:
    """Level 7 is level 6's descent and network with more time. MCTS without
    a network was no stronger there than levels 4 and 6 (17 Dec 2026)."""
    l6 = get_ladder_tier_config(6, BoardType.SQUARE8, 2)
    l7 = get_ladder_tier_config(7, BoardType.SQUARE8, 2)
    assert l7.ai_type == AIType.DESCENT
    assert l7.use_neural_net is True
    assert l7.model_id == l6.model_id
    assert l7.think_time_ms > l6.think_time_ms


def test_levels_8_to_10_are_level_7_with_more_time() -> None:
    """Levels 8-10 play level 7's search with 1.5x, 2x and 3x its time
    (user decision, 15 Dec 2026), on every board and player count. Hex8 2p
    levels 9-10 keep that time and network but search with Gumbel."""
    factors = {8: 1.5, 9: 2.0, 10: 3.0}
    checked = 0
    for base in [c for c in list_ladder_tiers() if c.difficulty == 7]:
        for difficulty, factor in factors.items():
            cfg = get_ladder_tier_config(difficulty, base.board_type, base.num_players)
            where = (cfg.board_type, cfg.num_players, difficulty)
            assert cfg.difficulty == difficulty, where
            gumbel = where in {(BoardType.HEX8, 2, 9), (BoardType.HEX8, 2, 10)}
            assert cfg.ai_type == (AIType.GUMBEL_MCTS if gumbel else base.ai_type), where
            assert cfg.gumbel_network_tree is gumbel, where
            assert cfg.model_id == base.model_id, where
            assert cfg.use_neural_net == base.use_neural_net, where
            assert cfg.heuristic_profile_id == base.heuristic_profile_id, where
            assert cfg.turn_tactics == base.turn_tactics, where
            assert cfg.think_time_ms == round(base.think_time_ms * factor), where
            assert cfg.randomness <= base.randomness, where
            checked += 1
    # square8, hex8, square19 and hexagonal at 2-4 players.
    assert checked == 12 * 3


def test_hex8_two_player_top_levels_survive_a_model_override(monkeypatch) -> None:
    """A promoted model must not turn the level 9-10 search back into plain Gumbel."""
    from app.config import ladder_config

    key = (9, BoardType.HEX8, 2)
    monkeypatch.setattr(ladder_config, "_RUNTIME_OVERRIDES", {key: {"model_id": "other"}})
    cfg = ladder_config.get_effective_ladder_config(*key)
    assert cfg.model_id == "other"
    assert cfg.ai_type == AIType.GUMBEL_MCTS
    assert cfg.gumbel_network_tree is True


def test_ladder_configs_align_with_tier_eval_configs() -> None:
    """Ladder board/players match tier eval configs for D2/D4/D6/D8."""
    for tier_name in ("D2", "D4", "D6", "D8"):
        tier_cfg = get_tier_config(tier_name)
        ladder_cfg = get_ladder_tier_config(
            tier_cfg.candidate_difficulty,
            tier_cfg.board_type,
            tier_cfg.num_players,
        )
        assert ladder_cfg.board_type == tier_cfg.board_type
        assert ladder_cfg.num_players == tier_cfg.num_players
        assert ladder_cfg.difficulty == tier_cfg.candidate_difficulty


def test_tier_eval_runner_uses_ladder_tier_config(monkeypatch) -> None:
    """Tier eval uses LadderTierConfig for candidate behaviour."""
    tier_cfg = get_tier_config("D2")

    sentinel_randomness = 0.123
    sentinel_think_time = 987
    sentinel_profile = "heuristic_v1_2p_sentinel"

    ladder_cfg = LadderTierConfig(
        difficulty=tier_cfg.candidate_difficulty,
        board_type=tier_cfg.board_type,
        num_players=tier_cfg.num_players,
        ai_type=AIType.HEURISTIC,
        model_id=None,
        heuristic_profile_id=sentinel_profile,
        randomness=sentinel_randomness,
        think_time_ms=sentinel_think_time,
        notes="test override",
    )

    def _fake_get_ladder_tier_config(difficulty, board_type, num_players):
        assert difficulty == tier_cfg.candidate_difficulty
        assert board_type == tier_cfg.board_type
        assert num_players == tier_cfg.num_players
        return ladder_cfg

    monkeypatch.setattr(
        runner,
        "get_ladder_tier_config",
        _fake_get_ladder_tier_config,
    )

    ai = runner._create_ladder_ai_instance(  # type: ignore[attr-defined]
        tier_config=tier_cfg,
        difficulty=tier_cfg.candidate_difficulty,
        player_number=1,
        time_budget_ms=None,
        ai_type_override=None,
        rng_seed=42,
    )

    assert isinstance(ai, HeuristicAI)
    cfg = getattr(ai, "config", None)
    assert cfg is not None
    assert cfg.difficulty == tier_cfg.candidate_difficulty
    assert cfg.randomness == pytest.approx(sentinel_randomness)
    assert cfg.think_time == sentinel_think_time
    assert cfg.heuristic_profile_id == sentinel_profile
    assert cfg.rng_seed == 42


def test_tier_eval_runner_threads_ladder_model_id_into_ai_config(monkeypatch) -> None:
    """Tier eval should propagate LadderTierConfig.model_id into AIConfig.nn_model_id."""
    tier_cfg = get_tier_config("D6")

    sentinel_model_id = "ringrift_model_sentinel"
    ladder_cfg = LadderTierConfig(
        difficulty=tier_cfg.candidate_difficulty,
        board_type=tier_cfg.board_type,
        num_players=tier_cfg.num_players,
        ai_type=AIType.MCTS,
        model_id=sentinel_model_id,
        heuristic_profile_id=None,
        randomness=0.0,
        think_time_ms=1234,
        use_neural_net=True,
        notes="test override",
    )

    def _fake_get_ladder_tier_config(difficulty, board_type, num_players):
        assert difficulty == tier_cfg.candidate_difficulty
        assert board_type == tier_cfg.board_type
        assert num_players == tier_cfg.num_players
        return ladder_cfg

    captured = {}

    def _fake_create_ai_instance(ai_type, player_number, config):
        captured["ai_type"] = ai_type
        captured["player_number"] = player_number
        captured["config"] = config
        return object()

    monkeypatch.setattr(runner, "get_ladder_tier_config", _fake_get_ladder_tier_config)
    monkeypatch.setattr(runner, "_create_ai_instance", _fake_create_ai_instance)

    runner._create_ladder_ai_instance(  # type: ignore[attr-defined]
        tier_config=tier_cfg,
        difficulty=tier_cfg.candidate_difficulty,
        player_number=1,
        time_budget_ms=None,
        ai_type_override=None,
        rng_seed=7,
    )

    cfg = captured["config"]
    assert cfg.nn_model_id == sentinel_model_id
    assert cfg.use_neural_net is True


def test_tier_eval_runner_candidate_override_sets_nn_model_id(monkeypatch) -> None:
    """Candidate overrides should replace the model id when enabled."""
    tier_cfg = get_tier_config("D6")

    ladder_cfg = LadderTierConfig(
        difficulty=tier_cfg.candidate_difficulty,
        board_type=tier_cfg.board_type,
        num_players=tier_cfg.num_players,
        ai_type=AIType.MCTS,
        model_id="prod_model",
        heuristic_profile_id=None,
        randomness=0.0,
        think_time_ms=1234,
        use_neural_net=True,
        notes="test override",
    )

    def _fake_get_ladder_tier_config(difficulty, board_type, num_players):
        return ladder_cfg

    captured = {}

    def _fake_create_ai_instance(ai_type, player_number, config):
        captured["config"] = config
        return object()

    monkeypatch.setattr(runner, "get_ladder_tier_config", _fake_get_ladder_tier_config)
    monkeypatch.setattr(runner, "_create_ai_instance", _fake_create_ai_instance)

    runner._create_ladder_ai_instance(  # type: ignore[attr-defined]
        tier_config=tier_cfg,
        difficulty=tier_cfg.candidate_difficulty,
        player_number=1,
        time_budget_ms=None,
        ai_type_override=None,
        candidate_override_id="candidate_model",
        rng_seed=7,
    )

    assert captured["config"].nn_model_id == "candidate_model"


def test_multiboard_and_multiplayer_tier_eval_configs_exist() -> None:
    """Tier evaluation configs exist for multiboard and multiplayer tiers."""
    cases = [
        ("D2_SQ19_2P", BoardType.SQUARE19, 2, 2),
        ("D4_SQ19_2P", BoardType.SQUARE19, 2, 4),
        ("D2_HEX_2P", BoardType.HEXAGONAL, 2, 2),
        ("D4_HEX_2P", BoardType.HEXAGONAL, 2, 4),
        ("D2_SQ8_3P", BoardType.SQUARE8, 3, 2),
        ("D2_SQ8_4P", BoardType.SQUARE8, 4, 2),
    ]

    for tier_name, board_type, num_players, difficulty in cases:
        tier_cfg = get_tier_config(tier_name)
        assert tier_cfg.board_type == board_type
        assert tier_cfg.num_players == num_players
        assert tier_cfg.candidate_difficulty == difficulty
        assert tier_cfg.opponents, (
            f"{tier_name} should have at least one opponent"
        )
        # Thresholds are either unset or sensible probabilities.
        if tier_cfg.min_win_rate_vs_baseline is not None:
            assert 0.0 <= tier_cfg.min_win_rate_vs_baseline <= 1.0


def test_multiboard_and_multiplayer_ladder_entries_exist() -> None:
    """Ladder configs exist for multiboard and multiplayer tiers."""
    entries = [
        (2, BoardType.SQUARE19, 2),
        (4, BoardType.SQUARE19, 2),
        (2, BoardType.HEXAGONAL, 2),
        (4, BoardType.HEXAGONAL, 2),
        (2, BoardType.SQUARE8, 3),
        (2, BoardType.SQUARE8, 4),
    ]

    for difficulty, board_type, num_players in entries:
        cfg = get_ladder_tier_config(difficulty, board_type, num_players)
        assert isinstance(cfg, LadderTierConfig)
        assert cfg.difficulty == difficulty
        assert cfg.board_type == board_type
        assert cfg.num_players == num_players
        assert cfg.think_time_ms >= 0
        assert 0.0 <= cfg.randomness <= 1.0


def test_multiboard_ladder_aligns_with_tier_eval_configs() -> None:
    """Ensure ladder entries align with tier configs for multiboard tiers."""
    for tier_name in ("D2_SQ19_2P", "D2_HEX_2P"):
        tier_cfg = get_tier_config(tier_name)
        ladder_cfg = get_ladder_tier_config(
            tier_cfg.candidate_difficulty,
            tier_cfg.board_type,
            tier_cfg.num_players,
        )
        assert ladder_cfg.board_type == tier_cfg.board_type
        assert ladder_cfg.num_players == tier_cfg.num_players
        assert ladder_cfg.difficulty == tier_cfg.candidate_difficulty


def test_turn_win_search_runs_on_exactly_the_approved_tiers() -> None:
    """The whole-turn win search is on for square8 2p levels 6-10, hex8 2p
    level 6 and square19 2-3p levels 3-6 (user approved) and nowhere else."""
    approved = {(d, BoardType.SQUARE8, 2) for d in (6, 7, 8, 9, 10)}
    approved |= {(6, BoardType.HEX8, 2)}
    approved |= {(d, BoardType.SQUARE19, n) for d in (3, 4, 5, 6) for n in (2, 3)}

    on = [c for c in list_ladder_tiers() if c.turn_tactics]

    assert {(c.difficulty, c.board_type, c.num_players) for c in on} == approved
    assert all(c.ai_type == AIType.DESCENT for c in on)


def test_turn_win_search_refuses_a_tier_that_is_not_descent() -> None:
    """If a listed tier stops being Descent, the ladder fails at import."""
    configs = {
        key: get_ladder_tier_config(*key)
        for key in ladder_config_mod._TURN_WIN_SEARCH_TIERS
    }
    configs[(6, BoardType.SQUARE8, 2)] = get_ladder_tier_config(5, BoardType.SQUARE8, 2)
    with pytest.raises(ValueError, match="not a Descent tier"):
        ladder_config_mod._with_turn_win_search(configs)


def test_runtime_model_override_keeps_the_turn_win_search(monkeypatch) -> None:
    """Promoting a model for level 6 must not switch its win search off."""
    monkeypatch.setattr(
        ladder_config_mod,
        "_RUNTIME_OVERRIDES",
        {(6, BoardType.SQUARE8, 2): {"model_id": "promoted_sq8_2p"}},
    )
    cfg = get_effective_ladder_config(6, BoardType.SQUARE8, 2)
    assert cfg.model_id == "promoted_sq8_2p"
    assert cfg.turn_tactics is True


def test_turn_guard_runs_on_exactly_the_approved_tiers() -> None:
    """Two-player square8 and hex8: level 2 takes wins only, levels 3-10 also
    avoid turns that lose at once (user approved, 23 Dec 2026). Nowhere else."""
    approved = {(2, board, 2): "win" for board in (BoardType.SQUARE8, BoardType.HEX8)}
    approved |= {(d, board, 2): "full" for board in (BoardType.SQUARE8, BoardType.HEX8) for d in range(3, 11)}

    on = {(c.difficulty, c.board_type, c.num_players): c.turn_guard for c in list_ladder_tiers() if c.turn_guard}

    assert on == approved


def test_no_tier_asks_for_race_scoring_where_it_does_not_apply() -> None:
    """It covers two players on square8 and hex8. Elsewhere it would only drop the network."""
    covered = {(board, 2) for board in (BoardType.SQUARE8, BoardType.HEX8)}
    on = {(c.board_type, c.num_players) for c in list_ladder_tiers() if getattr(c, "race_scoring", False)}
    assert on <= covered


def test_runtime_model_override_keeps_the_turn_guard(monkeypatch) -> None:
    """Promoting a model must not switch a level's checks off."""
    monkeypatch.setattr(
        ladder_config_mod,
        "_RUNTIME_OVERRIDES",
        {(7, BoardType.HEX8, 2): {"model_id": "promoted_hex8_2p"}},
    )
    cfg = get_effective_ladder_config(7, BoardType.HEX8, 2)
    assert cfg.model_id == "promoted_hex8_2p"
    assert cfg.turn_guard == "full"


def test_runtime_overrides_round_trip_all_board_types_including_hex8(
    tmp_path, monkeypatch
) -> None:
    """Saved runtime overrides for all 4 board types (including hex8) reload intact."""
    overrides_path = tmp_path / "ladder_runtime_overrides.json"
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})

    assert ladder_config_mod.update_tier_model(6, BoardType.HEX8, 2, "promoted_hex8_2p")
    assert ladder_config_mod.update_tier_heuristic_profile(
        6, BoardType.HEX8, 2, "heuristic_v1_balanced"
    )
    assert ladder_config_mod.update_tier_model(6, BoardType.SQUARE8, 2, "promoted_sq8_2p")
    assert ladder_config_mod.update_tier_model(4, BoardType.SQUARE19, 2, "promoted_sq19_2p")
    assert ladder_config_mod.update_tier_model(4, BoardType.HEXAGONAL, 2, "promoted_hex_2p")

    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})
    ladder_config_mod.load_runtime_overrides()

    hex8_cfg = get_effective_ladder_config(6, BoardType.HEX8, 2)
    assert hex8_cfg.model_id == "promoted_hex8_2p"
    assert hex8_cfg.heuristic_profile_id == "heuristic_v1_balanced"
    assert get_effective_ladder_config(6, BoardType.SQUARE8, 2).model_id == "promoted_sq8_2p"
    assert get_effective_ladder_config(4, BoardType.SQUARE19, 2).model_id == "promoted_sq19_2p"
    assert get_effective_ladder_config(4, BoardType.HEXAGONAL, 2).model_id == "promoted_hex_2p"


def test_load_runtime_overrides_isolates_malformed_entries_and_prevents_lookup_crash(
    tmp_path, monkeypatch, caplog
) -> None:
    """Malformed keys or non-dict entries are skipped without wiping valid overrides or crashing lookup."""
    import json
    import logging

    overrides_path = tmp_path / "ladder_runtime_overrides.json"
    overrides_path.write_text(
        json.dumps(
            {
                "6_square8_2": {"model_id": "good_sq8"},
                "7_hex8_2": {
                    "model_id": "good_hex8",
                    "heuristic_profile_id": "heuristic_v1_balanced",
                },
                "_comment": "human note",
                "bad_square8_2": {"model_id": "ignored_bad_diff"},
                "6_square8_2_extra": {"model_id": "ignored_extra"},
                "99_square8_2": {"model_id": "ignored_unknown_tier"},
                "5_square8_2": "not-a-dict",
                "4_square8_2": {"model_id": 12345},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})

    with caplog.at_level(logging.WARNING, logger=ladder_config_mod.__name__):
        ladder_config_mod.load_runtime_overrides()

    assert get_effective_ladder_config(6, BoardType.SQUARE8, 2).model_id == "good_sq8"
    assert get_effective_ladder_config(7, BoardType.HEX8, 2).model_id == "good_hex8"
    # Malformed entries must be ignored so live requests never hit AttributeError or bad types.
    assert get_effective_ladder_config(5, BoardType.SQUARE8, 2) == get_ladder_tier_config(
        5, BoardType.SQUARE8, 2
    )
    assert get_effective_ladder_config(4, BoardType.SQUARE8, 2) == get_ladder_tier_config(
        4, BoardType.SQUARE8, 2
    )
    assert caplog.records


@pytest.mark.parametrize("kind", ["non_dict_root", "broken_symlink"])
def test_load_runtime_overrides_handles_non_dict_root_and_broken_symlink(
    tmp_path, monkeypatch, caplog, kind: str
) -> None:
    import logging

    overrides_path = tmp_path / "ladder_runtime_overrides.json"
    if kind == "non_dict_root":
        overrides_path.write_text('["not", "an", "object"]', encoding="utf-8")
    else:
        overrides_path.symlink_to(tmp_path / "missing_overrides.json")

    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(
        ladder_config_mod,
        "_RUNTIME_OVERRIDES",
        {(6, BoardType.SQUARE8, 2): {"model_id": "stale"}},
    )

    with caplog.at_level(logging.WARNING, logger=ladder_config_mod.__name__):
        ladder_config_mod.load_runtime_overrides()

    assert ladder_config_mod._RUNTIME_OVERRIDES == {}
    assert caplog.records


def test_update_tier_rolls_back_in_memory_override_when_save_fails(monkeypatch) -> None:
    """A failed disk write must not leave divergent overrides in live memory."""
    key = (6, BoardType.SQUARE8, 2)
    monkeypatch.setattr(
        ladder_config_mod,
        "_RUNTIME_OVERRIDES",
        {key: {"model_id": "original_model"}},
    )

    def _fail_save() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ladder_config_mod, "save_runtime_overrides", _fail_save)

    with pytest.raises(OSError, match="disk full"):
        ladder_config_mod.update_tier_model(6, BoardType.SQUARE8, 2, "failed_model")
    assert dict(ladder_config_mod._RUNTIME_OVERRIDES) == {key: {"model_id": "original_model"}}

    with pytest.raises(OSError, match="disk full"):
        ladder_config_mod.update_tier_heuristic_profile(
            6, BoardType.SQUARE8, 2, "failed_profile"
        )
    assert dict(ladder_config_mod._RUNTIME_OVERRIDES) == {key: {"model_id": "original_model"}}

    # Also verify rollback when no override existed before
    new_key = (7, BoardType.HEX8, 2)
    with pytest.raises(OSError, match="disk full"):
        ladder_config_mod.update_tier_model(7, BoardType.HEX8, 2, "failed_new")
    assert new_key not in ladder_config_mod._RUNTIME_OVERRIDES


def test_get_all_runtime_overrides_returns_defensive_copies(monkeypatch) -> None:
    key = (6, BoardType.SQUARE8, 2)
    monkeypatch.setattr(
        ladder_config_mod,
        "_RUNTIME_OVERRIDES",
        {key: {"model_id": "original_model"}},
    )
    snapshot = ladder_config_mod.get_all_runtime_overrides()
    snapshot["D6_square8_2p"]["model_id"] = "mutated_by_caller"
    assert get_effective_ladder_config(6, BoardType.SQUARE8, 2).model_id == "original_model"


def test_update_tier_model_without_profile_drops_prior_heuristic_override(
    tmp_path, monkeypatch
) -> None:
    """Promoting a model without heuristic_profile_id keeps today's behavior of dropping the prior heuristic override."""
    overrides_path = tmp_path / "ladder_runtime_overrides.json"
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})

    base_profile = get_ladder_tier_config(6, BoardType.HEX8, 2).heuristic_profile_id

    assert ladder_config_mod.update_tier_heuristic_profile(
        6, BoardType.HEX8, 2, "heuristic_v2_hex8"
    )
    assert get_effective_ladder_config(6, BoardType.HEX8, 2).heuristic_profile_id == "heuristic_v2_hex8"

    assert ladder_config_mod.update_tier_model(
        6, BoardType.HEX8, 2, "promoted_hex8_v2"
    )

    cfg = get_effective_ladder_config(6, BoardType.HEX8, 2)
    assert cfg.model_id == "promoted_hex8_v2"
    assert cfg.heuristic_profile_id == base_profile

    # Reload from disk to confirm persistence matches in-memory state.
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})
    ladder_config_mod.load_runtime_overrides()
    reloaded = get_effective_ladder_config(6, BoardType.HEX8, 2)
    assert reloaded.model_id == "promoted_hex8_v2"
    assert reloaded.heuristic_profile_id == base_profile


def test_concurrent_runtime_override_updates_are_serialized(
    tmp_path, monkeypatch
) -> None:
    """Concurrent runtime override updates serialize under _RUNTIME_OVERRIDES_LOCK without losing writes."""
    import threading

    overrides_path = tmp_path / "ladder_runtime_overrides.json"
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES_PATH", overrides_path)
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})

    first_save_entered = threading.Event()
    allow_first_save_finish = threading.Event()
    second_thread_done = threading.Event()
    orig_save = ladder_config_mod.save_runtime_overrides
    save_calls = 0

    def slow_first_save() -> None:
        nonlocal save_calls
        save_calls += 1
        if save_calls == 1:
            first_save_entered.set()
            assert allow_first_save_finish.wait(timeout=5.0)
        orig_save()

    monkeypatch.setattr(ladder_config_mod, "save_runtime_overrides", slow_first_save)

    errors: list[BaseException] = []

    def promote_first_tier() -> None:
        try:
            ladder_config_mod.update_tier_model(6, BoardType.SQUARE8, 2, "concurrent_sq8_model")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def promote_second_tier() -> None:
        try:
            assert first_save_entered.wait(timeout=5.0)
            ladder_config_mod.update_tier_model(7, BoardType.HEX8, 2, "concurrent_hex8_model")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            second_thread_done.set()

    t1 = threading.Thread(target=promote_first_tier)
    t2 = threading.Thread(target=promote_second_tier)
    t1.start()
    t2.start()
    assert first_save_entered.wait(timeout=5.0)
    finished_while_locked = second_thread_done.wait(timeout=0.15)
    allow_first_save_finish.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors, f"Concurrent runtime override updates raised: {errors!r}"
    assert finished_while_locked is False
    assert get_effective_ladder_config(6, BoardType.SQUARE8, 2).model_id == "concurrent_sq8_model"
    assert get_effective_ladder_config(7, BoardType.HEX8, 2).model_id == "concurrent_hex8_model"

    # Reload from disk to confirm serialized saves kept both tiers.
    monkeypatch.setattr(ladder_config_mod, "_RUNTIME_OVERRIDES", {})
    ladder_config_mod.load_runtime_overrides()
    assert get_effective_ladder_config(6, BoardType.SQUARE8, 2).model_id == "concurrent_sq8_model"
    assert get_effective_ladder_config(7, BoardType.HEX8, 2).model_id == "concurrent_hex8_model"
