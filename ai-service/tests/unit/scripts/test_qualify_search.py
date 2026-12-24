"""Exercise full two-leg bookkeeping without launching neural matches."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.ai.serving_checkpoint import checkpoint_digest
from app.config.ladder_config import get_ladder_tier_config
from app.evaluation.search_pairs import legal, play_leg, summarize
from app.models import AIType, BoardType
from scripts.qualify_search import Controller, resolve

SPEC = {"mode": "legacy", "engine": "mcts", "eval": "heuristic", "sha256": None}
PLAN = {"board": "square8", "turn_ms": 9600, "candidate": SPEC, "incumbent": SPEC, "swap": False}
OPENING = {"seed": 29, "moves": []}


class Fixture:
    def __init__(self, arm, seat, seed):
        self.config = SimpleNamespace(think_time=9600)
        self.seat = seat
        assert seed == 29

    def choose(self, state):
        assert state.current_player == self.seat
        choices = legal(state)
        return choices[0], {
            "search_mode": "legacy",
            "engine": "mcts",
            "eval": "heuristic",
            "sha256": None,
            "fallback": None,
            "depth_counts": {1: 1},
            "opponent_turn_counts": {0: 1},
            "nodes_expanded": 1,
            "total_simulations": 1,
            "candidates_visited": 1,
            "inference_calls": 0,
            "inference_positions": 0,
        }


@pytest.fixture(scope="module")
def legs():
    rows = [play_leg(PLAN, OPENING, seat, Fixture, now=lambda: 0) for seat in (1, 2)]
    assert [r["error"] for r in rows] == [None, None]
    return rows


def score(rows):
    return summarize(PLAN, [OPENING], {0: rows})


def test_paired_seats_and_single_turn_clock(legs):
    result = score(legs)
    assert result["valid_pairs"] == 1 and result["score"] == 0.5
    assert result["paired_bootstrap_95"] is None
    assert legs[0]["hash"] == legs[1]["hash"]
    first, second = [s for s in legs[0]["steps"] if "work" in s][:2]
    assert first["seat"] == second["seat"]
    assert [first["allowance_ms"], second["allowance_ms"]] == [4320, 7200]


def test_timeout_and_failed_setup_are_not_draws(legs):
    ticks = iter([0, 0, 0, 0, 0, 0, 0, 10])
    expired = play_leg(PLAN, OPENING, 1, Fixture, now=lambda: next(ticks, 10))
    assert "TimeoutError" in expired["error"]

    def broken(*args):
        raise RuntimeError("could not load")

    failed = play_leg(PLAN, OPENING, 1, broken)
    for invalid in [expired, failed]:
        result = score([invalid, legs[1]])
        assert result["excluded_pairs"] and result["score"] is None
        assert result["valid_pairs"] == 0


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "same_seats",
        "deadline",
        "fallback",
        "replay",
        "illegal",
        "model",
        "simulations",
        "winner",
        "seed",
        "mode",
    ],
)
def test_malformed_pair_excluded(legs, defect):
    rows = deepcopy(legs)
    step = rows[1]["steps"][0]
    if defect == "missing":
        rows.pop()
    elif defect == "same_seats":
        rows[1] = rows[0]
    elif defect == "deadline":
        step["turn_ms"] = PLAN["turn_ms"]
    elif defect == "fallback":
        step["work"]["fallback"] = "heuristic"
    elif defect == "replay":
        step["hash"] = "x"
    elif defect == "illegal":
        step["move"]["player"] = 2
    elif defect == "model":
        step["work"]["sha256"] = "bad"
    elif defect == "simulations":
        step["work"]["total_simulations"] = 20
    elif defect == "winner":
        rows[1]["winner"] = 3
    elif defect == "mode":
        step["work"]["search_mode"] = "tree"
    else:
        rows[1]["seed"] = 31
    assert score(rows)["score"] is None


@pytest.fixture
def experimental(tmp_path):
    path = tmp_path / "experimental.pth"
    path.write_bytes(b"fixture only")
    return path, checkpoint_digest(path)


def test_model_pinning_and_board_specific_candidate_names(experimental):
    path, sha = experimental
    for board in ["square8", "hex8"]:
        with pytest.raises(ValueError, match="wrong or quarantined"):
            resolve(board, "neural-tree", path, "unrelated")
        for mode in ["reply", "tree"]:
            for label, evaluator in [("neural", "nn"), ("hybrid", "hybrid")]:
                arm = resolve(board, label + "-" + mode, path, sha)
                assert (arm["engine"], arm["mode"], arm["eval"]) == ("gumbel_mcts", mode, evaluator)
                assert arm["sha256"] == sha


@pytest.mark.parametrize("board", ["square8", "hex8"])
def test_level7_arm_is_todays_level_7_or_refused(experimental, board):
    """Reads the level table, so a change to the levels cannot break this test."""
    tier = get_ladder_tier_config(7, BoardType(board), 2)
    if tier.ai_type != AIType.MCTS:
        with pytest.raises(ValueError, match=f"{board} level 7 plays {tier.ai_type.value}, which"):
            resolve(board, "level7", *experimental)
        return
    arm = resolve(board, "level7", *experimental)
    assert arm["engine"] == tier.ai_type.value
    assert (arm["sha256"] is not None) == tier.use_neural_net


@pytest.mark.parametrize("engine, neural", [
    (AIType.MCTS, False), (AIType.MCTS, True), (AIType.DESCENT, True), (AIType.GUMBEL_MCTS, True),
    (AIType.MINIMAX, True), (AIType.HEURISTIC, False),
])
def test_arms_follow_a_changed_level_table(experimental, monkeypatch, engine, neural):
    """Only level7 follows the table. The private arms work whatever the levels play."""
    from scripts import qualify_search as driver

    def table(level, board, players):
        return replace(get_ladder_tier_config(level, board, players), ai_type=engine, use_neural_net=neural)

    monkeypatch.setattr(driver, "get_ladder_tier_config", table)
    path, sha = experimental
    for name in ["hybrid-reply", "hybrid-tree", "neural-reply", "neural-tree"]:
        arm = resolve("square8", name, path, sha)
        assert (arm["engine"], arm["sha256"]) == ("gumbel_mcts", sha)
    if engine == AIType.MCTS:
        arm = resolve("square8", "level7", path, sha)
        assert (arm["engine"], arm["sha256"]) == ("mcts", sha if neural else None)
        assert arm["eval"] == ("nn" if neural else "heuristic")
    else:
        with pytest.raises(ValueError, match="cannot measure"):
            resolve("square8", "level7", path, sha)
    if (engine, neural) == (AIType.MCTS, True):
        with pytest.raises(ValueError, match="already neural"):
            resolve("square8", "neural-mcts", path, sha)
    else:
        assert resolve("square8", "neural-mcts", path, sha)["engine"] == "mcts"


@pytest.mark.parametrize("defect", [
    "inference", "empty_inference", "boolean", "histogram", "impossible_depth",
    "inflated_allowance", "underfunded", "clock_regression", "no_setup",
    "fake_search", "fake_forced_clock",
])
def test_invalid_measurement_excludes_both_seats(legs, defect):
    rows = deepcopy(legs)
    step = rows[0]["steps"][0]
    work = step["work"]
    if defect == "inference":
        work["inference_calls"] = work["inference_positions"] = 2
    elif defect == "empty_inference":
        work["inference_positions"] = -1
    elif defect == "boolean":
        work["nodes_expanded"] = True
    elif defect == "histogram":
        work["depth_counts"] = {"01": 1}
    elif defect == "impossible_depth":
        work["opponent_turn_counts"] = {"10": 1}
    elif defect == "inflated_allowance":
        step["allowance_ms"] = PLAN["turn_ms"]
    elif defect == "underfunded":
        step["allowance_ms"] = 1
    elif defect == "clock_regression":
        step["remaining_ms"] = 1
    elif defect == "no_setup":
        rows[0]["setup_ms"] = float("nan")
    elif defect == "fake_search":
        step["search_ms"] = False
    elif defect == "fake_forced_clock":
        forced = next(s for s in rows[0]["steps"] if "work" not in s)
        forced["search_ms"] = 1000
    summary = score(rows)
    assert summary["score"] is None and summary["valid_pairs"] == 0
    assert len(summary["excluded_pairs"]) == 1


def test_opening_cannot_be_repeated_with_different_move_metadata(legs):
    move = legs[0]["steps"][0]["move"]
    openings = [
        {"seed": 29, "moves": [move]},
        {"seed": 30, "moves": [dict(move, id="other", thinkTime=27)]},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(PLAN, openings, {})


@pytest.mark.parametrize("seed", [False, 1.5, "29"])
def test_frozen_openings_need_integer_seeds(seed):
    with pytest.raises(ValueError, match="seed"):
        summarize(PLAN, [dict(OPENING, seed=seed)], {})


def test_measured_work_counts_valid_pairs_only(legs):
    report = score(legs)
    assert report["expected_pairs"] == 1
    assert report["attempted_legs"] == 2
    assert report["complete"] and report["valid_pairs"] == 1
    assert report["promotion"] is False
    by_arm = report["work_by_arm"]
    for arm in ("incumbent", "candidate"):
        actual = sum(s["arm"] == arm and "work" in s for l in legs for s in l["steps"])
        assert by_arm[arm]["decisions"] == by_arm[arm]["simulations"] == actual
        assert by_arm[arm]["inference_calls"] == by_arm[arm]["inference_positions"] == 0
    damaged = score(legs[:1])
    assert not damaged["complete"]
    assert not damaged["work_by_arm"]


@pytest.mark.parametrize("name", ["hex8-156", "square8-79", "square8-96", "square8-79-v3", "hex8-empty", "square8-empty"])
def test_saved_clock_files_retain_the_same_verdict(name, monkeypatch):
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[4] / "tests/fixtures/search-qualification/pairs"
    pair = json.loads((folder / f"{name}-pair.json").read_text())
    openings = json.loads((folder / f"{name}-opening.json").read_text())
    previous = json.loads((folder / f"{name}-score.json").read_text())
    assert pair["plan"]["format"] == (3 if name.endswith(("-v3", "-empty")) else 2)
    # These six frozen experiments predate ordered fingerprints. First prove
    # the live scorer refuses them, even for a previously successful pair.
    from app.rules.core import legacy_game_fingerprint

    strict = summarize(pair["plan"], openings, {pair["index"]: pair["legs"]})
    assert not strict["complete"] and strict["valid_pairs"] == 0
    assert any(error["reason"] == "replay mismatch"
               for item in strict["excluded_pairs"] for error in item["errors"])
    # Reproduce the historical scoring in this test only. No incoming manifest
    # can opt a live or newly scored pair into legacy verification.
    monkeypatch.setattr("app.evaluation.search_pairs.hash_game_state", legacy_game_fingerprint)
    # Serialization converts by-seat keys from integers to strings.
    actual = summarize(pair["plan"], openings, {pair["index"]: pair["legs"]})
    assert json.loads(json.dumps(actual)) == previous


def test_private_pair_refuses_stale_or_unverified_weights(tmp_path):
    path = tmp_path / "test-only.pth"
    path.write_bytes(b"current")
    controller = Controller.__new__(Controller)
    controller.requested = controller.path = path
    controller.spec = {"sha256": checkpoint_digest(path)}
    net = SimpleNamespace(loaded_checkpoint_path=str(path))
    controller.ai = SimpleNamespace(neural_net=net)
    with pytest.raises(ValueError, match="identity"):
        controller.verify()
    net.loaded_checkpoint_sha256 = "a" * 64
    with pytest.raises(ValueError, match="identity"):
        controller.verify()
    net.loaded_checkpoint_sha256 = checkpoint_digest(path)
    controller.verify()


def test_private_pin_honors_declared_hash_on_alias_and_target(tmp_path):
    path = tmp_path / "fixture.pth"
    path.write_bytes(b"fixture only")
    alias = tmp_path / "alias.pth"
    alias.symlink_to(path)
    sha = checkpoint_digest(path)
    for name in (path, alias):
        sidecar = name.with_suffix(".pth.sha256")
        sidecar.write_text("a" * 64)
        with pytest.raises(ValueError, match="checksum"):
            resolve("hex8", "neural-tree", alias, sha)
        sidecar.write_text(sha)
        assert resolve("hex8", "neural-tree", alias, sha)["sha256"] == sha


@pytest.mark.parametrize("option", [
    "GUMBEL_ROOT_MIN_SIMS", "GUMBEL_TREE_CPUCT", "GUMBEL_TREE_WAVE", "GUMBEL_HEURISTIC",
    "GUMBEL_TREE_PRIOR", "MIN_LEGAL_POLICY_MASS", "NN_EVAL_QUEUE", "MCTS_LEAF_BATCH_SIZE", "MCTS_HEURISTIC_VALUE_SCALE",
    "EARLY_TERM_THRESHOLD", "USE_MAKE_UNMAKE", "USE_FAST_TERRITORY", "VECTOR_VALUE_HEAD",
])
def test_search_manifest_binds_runtime_tuning_only(option, monkeypatch):
    from scripts import qualify_search as driver

    args = SimpleNamespace(board="square8", arm="neural-tree", model=None, sha256=None, swap=False, turn_ms=100)
    monkeypatch.setattr(driver, "source_hash", lambda: "test")
    monkeypatch.setattr(driver, "resolve", lambda *args: SPEC)
    key = "RINGRIFT_" + option
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RINGRIFT_PRIVATE_TOKEN", "never-serialize")
    baseline = driver.manifest(args, [OPENING])
    monkeypatch.setenv(key, "1")
    changed = driver.manifest(args, [OPENING])
    assert "never-serialize" not in repr(changed)
    assert baseline != changed
    assert changed["search_env"][key] == "1"


@pytest.mark.parametrize("module", ["_game_engine_legacy.py", "_neural_net_legacy.py"])
def test_manifest_tracks_executable_archive_modules(tmp_path, monkeypatch, module):
    from scripts import qualify_search as driver

    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "__file__", str(tmp_path / "runner.py"))
    (tmp_path / "runner.py").write_text("# fixture")
    (tmp_path / "RULES_CANONICAL_SPEC.md").write_text("fixture")
    active = tmp_path / "ai-service" / "archive" / "deprecated_ai" / module
    active.parent.mkdir(parents=True)
    active.write_text("original")
    before = driver.source_hash()
    active.write_text("changed")
    assert driver.source_hash() != before


def test_manifest_binds_actual_heuristic_registry(monkeypatch):
    from app.ai.heuristic_weights import HEURISTIC_WEIGHT_PROFILES
    from scripts import qualify_search as driver

    monkeypatch.setattr(driver, "source_hash", lambda: "test")
    monkeypatch.setattr(driver, "resolve", lambda *args: SPEC)
    args = SimpleNamespace(board="hex8", arm="neural-tree", model=None, sha256=None, swap=False, turn_ms=100)
    before = driver.manifest(args, [OPENING])
    monkeypatch.setitem(HEURISTIC_WEIGHT_PROFILES, "fixture", {"WEIGHT_TEST": 0.41})
    assert driver.manifest(args, [OPENING]) != before


def test_private_run_does_not_seal_pair_under_changed_code(monkeypatch):
    from scripts import qualify_search as driver

    monkeypatch.setattr(driver, "reset", lambda seed: None)
    monkeypatch.setattr(driver, "play_leg", lambda *args: {})
    monkeypatch.setattr(driver, "source_hash", lambda: "after")
    with pytest.raises(ValueError, match="changed"):
        driver.run_pair(dict(PLAN, source="before"), None, [OPENING], 0)


def test_versioned_position_seals_every_opening_action_and_turn():
    import hashlib

    from app.ai.turn_budget import EXPLICIT_FRACTIONS
    from app.evaluation.search_pairs import position, validate_openings
    from app.game_engine import GameEngine
    from app.rules.core import hash_game_state

    plan = dict(PLAN, format=4, turn_protocol="explicit-v2", fractions=EXPLICIT_FRACTIONS)
    state = position(plan, dict(OPENING, fingerprints=[]))
    assert state.rules_options["turnProtocol"] == "explicit-v2"
    prefix = dict(OPENING, moves=[], fingerprints=[])
    for _ in range(2):
        move = legal(state)[0]
        prefix["moves"].append(move.model_dump(by_alias=True, mode="json", exclude_none=True))
        state = GameEngine.apply_move(state, move)
        prefix["fingerprints"].append(hashlib.sha256(hash_game_state(state).encode()).hexdigest()[:16])
    assert hash_game_state(position(plan, prefix)) == hash_game_state(state)
    second = deepcopy(prefix)
    second["seed"] += 1
    second["moves"][0]["to"] = {"x": 7, "y": 7}
    with pytest.raises(ValueError, match="duplicate opening"):
        validate_openings([prefix, second])
    with pytest.raises(ValueError, match="fingerprint"):
        position(plan, dict(prefix, fingerprints=["0" * 16, prefix["fingerprints"][1]]))
    with pytest.raises(ValueError, match="fingerprint"):
        position(plan, dict(prefix, fingerprints=[]))
    for bad in (dict(plan, format=3), dict(plan, turn_protocol="unknown"), PLAN):
        with pytest.raises(ValueError, match="protocol"):
            position(bad, prefix)
    prefix["moves"][0]["moveNumber"] += 1
    with pytest.raises(ValueError, match="sequence"):
        position(plan, prefix)


def test_versioned_pairs_replay_with_strict_clock_and_cannot_be_downgraded():
    from app.ai.turn_budget import EXPLICIT_FRACTIONS

    plan = dict(PLAN, format=4, turn_protocol="explicit-v2", fractions=EXPLICIT_FRACTIONS)
    opening = dict(OPENING, fingerprints=[])
    rows = [play_leg(plan, opening, seat, Fixture, now=lambda: 0) for seat in (1, 2)]
    assert [row["error"] for row in rows] == [None, None]
    assert summarize(plan, [opening], {0: rows})["valid_pairs"] == 1
    assert all(":v2:" in step["hash"] for row in rows for step in row["steps"])
    invalid = summarize(dict(plan, fractions={}), [opening], {0: rows})
    assert invalid["valid_pairs"] == 0
    assert "unknown clock policy" in str(invalid["excluded_pairs"])
