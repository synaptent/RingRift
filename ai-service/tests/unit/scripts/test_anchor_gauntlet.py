"""Unit tests for the fixed-checkpoint anchor gauntlet helpers."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from scripts import run_anchor_gauntlet as gauntlet


def test_elo_diff_from_score_is_symmetric() -> None:
    assert gauntlet._elo_diff_from_score(0.5) == pytest.approx(0.0)
    assert gauntlet._elo_diff_from_score(0.75) == pytest.approx(190.8485, rel=1e-4)
    assert gauntlet._elo_diff_from_score(0.25) == pytest.approx(-190.8485, rel=1e-4)


def test_elo_diff_from_score_clamps_extreme_results() -> None:
    assert math.isfinite(gauntlet._elo_diff_from_score(1.0))
    assert gauntlet._elo_diff_from_score(1.0) == pytest.approx(
        -gauntlet._elo_diff_from_score(0.0)
    )


def test_wilson_interval_bounds_score() -> None:
    low, high = gauntlet._wilson_interval(33, 50)
    assert 0.5 < low < 0.66
    assert 0.66 < high < 0.8


def test_build_pairs_defaults_to_all_unique_combinations() -> None:
    participants = {
        "a": gauntlet.Participant("a", "model", "a.pth"),
        "b": gauntlet.Participant("b", "model", "b.pth"),
        "heuristic": gauntlet.Participant("heuristic", "heuristic"),
    }

    pairs = gauntlet._build_pairs(participants, [])

    assert [pair.key for pair in pairs] == [
        "a__vs__b",
        "a__vs__heuristic",
        "b__vs__heuristic",
    ]


def test_build_pairs_rejects_unknown_participant() -> None:
    participants = {"a": gauntlet.Participant("a", "model", "a.pth")}

    with pytest.raises(ValueError, match="unknown participant"):
        gauntlet._build_pairs(participants, [gauntlet.PairSpec("a", "missing")])


def test_solve_anchored_ratings_from_pair_deltas() -> None:
    pair_results = [
        {
            "a": "frontier",
            "b": "anchor",
            "elo_diff_a_minus_b": 200.0,
            "games_played": 400,
        },
        {
            "a": "replica",
            "b": "anchor",
            "elo_diff_a_minus_b": 100.0,
            "games_played": 400,
        },
    ]

    ratings = gauntlet._solve_anchored_ratings(
        ["frontier", "replica", "anchor"],
        pair_results,
        {"anchor": 1500.0},
    )

    assert ratings["anchor"] == pytest.approx(1500.0, abs=0.2)
    assert ratings["frontier"] == pytest.approx(1700.0, abs=0.5)
    assert ratings["replica"] == pytest.approx(1600.0, abs=0.5)


def test_dry_run_writes_plan_without_games(tmp_path) -> None:
    output = tmp_path / "plan.json"

    rc = gauntlet.main(
        [
            "--model",
            "frontier=/tmp/frontier.pth",
            "--baseline",
            "heuristic=heuristic",
            "--pair",
            "frontier:heuristic",
            "--fixed-rating",
            "heuristic=1500",
            "--games",
            "2",
            "--budget",
            "1",
            "--output",
            str(output),
            "--dry-run",
        ]
    )

    assert rc == 0
    payload = output.read_text()
    assert "frontier__vs__heuristic" in payload
    assert '"pair_results_by_key": {}' in payload
    assert '"pair_results":' not in payload


def test_swapped_seats_share_the_same_seed():
    assert gauntlet._seat_seed(8, 0, 2) == gauntlet._seat_seed(8, 1, 2)
    assert gauntlet._seat_seed(8, 0, 2) != gauntlet._seat_seed(8, 2, 2)
    with pytest.raises(ValueError, match="complete seat rotations"):
        gauntlet._block_interval([1.0, 0.0, 1.0], 2, 0)
    assert gauntlet._block_interval([1.0, 1.0], 2, 0) == (0.0, 1.0)
    assert gauntlet._block_interval([1.0, 0.0]*200, 2, 0)[0] < 0.5
    assert gauntlet._block_interval([1.0, 1.0]*200, 2, 0)[0] > 0.5


@pytest.mark.parametrize("sidecar_on", ["target", "alias"])
def test_declared_checksum_must_match_before_play(tmp_path, sidecar_on):
    target = tmp_path / "net.pth"
    target.write_bytes(b"synthetic")
    alias = tmp_path / "alias.pth"
    alias.symlink_to(target)
    model = gauntlet.Participant("candidate", "model", str(alias))
    digest = gauntlet.checkpoint_digest(target)
    assert gauntlet._checkpoint_identities([model]) == {"candidate": digest}
    sidecar = (alias if sidecar_on == "alias" else target).with_suffix(".pth.sha256")
    sidecar.write_text("0" * 64)
    with pytest.raises(SystemExit, match="checksum"):
        gauntlet._checkpoint_identities([model])
    sidecar.write_text(digest)
    assert gauntlet._checkpoint_identities([model]) == {"candidate": digest}
    with pytest.raises(RuntimeError, match="changed before"):
        gauntlet.run_pair(
            model, gauntlet.Participant("anchor", "heuristic"),
            games=2, budget=1, seed_base=42, identities={"candidate": "0" * 64},
        )


@pytest.mark.parametrize("case", ["missing", "stale", "replacement", "valid"])
def test_only_score_the_network_recorded_in_the_report(tmp_path, monkeypatch, case):
    path = tmp_path / "candidate.pth"
    path.write_bytes(b"original")
    digest = gauntlet.checkpoint_digest(path)
    net = SimpleNamespace(loaded_checkpoint_path=str(path), loaded_checkpoint_sha256=digest)
    if case == "missing":
        del net.loaded_checkpoint_sha256
    elif case == "stale":
        net.loaded_checkpoint_sha256 = "0" * 64

    move = SimpleNamespace(model_dump=lambda **kwargs: {})
    ai = SimpleNamespace(neural_net=net, select_move=lambda state: move)
    monkeypatch.setattr(gauntlet, "_make_ai", lambda *args, **kwargs: ai)

    def step(selected):
        if case == "replacement":
            path.write_bytes(b"replacement")
        terminal = SimpleNamespace(game_status=gauntlet.GameStatus.COMPLETED, winner=1)
        return terminal, 0, True, {}

    env = SimpleNamespace(
        num_players=2,
        reset=lambda seed: SimpleNamespace(game_status=gauntlet.GameStatus.ACTIVE, current_player=1),
        legal_moves=lambda: [move],
        step=step,
    )
    monkeypatch.setattr(gauntlet.loop, "_make_env", lambda: env)
    output = tmp_path / "report.json"
    args = [
        "--model", f"candidate={path}", "--baseline", "anchor=heuristic",
        "--games", "2", "--output", str(output),
    ]
    if case != "valid":
        message = "changed during" if case == "replacement" else "Unexpected model"
        with pytest.raises(RuntimeError, match=message):
            gauntlet.main(args)
        assert not output.exists()
        return

    assert gauntlet.main(args) == 0
    report = json.loads(output.read_text())
    assert report["checkpoint_sha256"] == {"candidate": digest}
    assert report["pair_results"][0]["games_played"] == 2
    assert gauntlet.main([*args, "--resume"]) == 0
    report["schema_version"] = 2
    original = json.dumps(report)
    output.write_text(original)
    with pytest.raises(SystemExit, match="path-only"):
        gauntlet.main([*args, "--resume"])
    assert output.read_text() == original


def test_legal_choice_ignores_ids_but_never_substitutes_a_random_move():
    from app.models import Move, MoveType, Position
    candidate = Move(id="a", type=MoveType.PLACE_RING, player=1, to=Position(x=1,y=2))
    assert gauntlet._matched_action(candidate.model_copy(update={"id":"other"}), [candidate]) is candidate
    with pytest.raises(ValueError, match="matching legal action"):
        gauntlet._matched_action(candidate.model_copy(update={"player":2}), [candidate])


def test_elo_diff_from_score_multiplayer_baseline_and_monotonicity() -> None:
    # Equal strength in N-player 1-vs-(N-1) play wins 1/N of games -> 0 Elo.
    assert gauntlet._elo_diff_from_score(1.0 / 3.0, num_players=3) == pytest.approx(0.0, abs=1e-6)
    assert gauntlet._elo_diff_from_score(0.25, num_players=4) == pytest.approx(0.0, abs=1e-6)

    # Generalized Bradley-Terry: s_A / (s_A + (N - 1) * s_B) = p
    # For N=4 and +400 Elo (s_A = 10 * s_B): p = 10 / 13.
    assert gauntlet._elo_diff_from_score(10.0 / 13.0, num_players=4) == pytest.approx(400.0, abs=1e-4)
    # For N=4 and p=0.5: (4 - 1) * (0.5 / 0.5) = 3 -> 400 * log10(3).
    assert gauntlet._elo_diff_from_score(0.5, num_players=4) == pytest.approx(
        400.0 * math.log10(3.0), rel=1e-6
    )
    # Monotonic around 1/N.
    assert gauntlet._elo_diff_from_score(0.15, num_players=4) < 0.0
    assert gauntlet._elo_diff_from_score(0.35, num_players=4) > 0.0
    assert gauntlet._elo_diff_from_score(0.2, num_players=3) < 0.0
    assert gauntlet._elo_diff_from_score(0.5, num_players=3) > 0.0

    with pytest.raises(ValueError, match="num_players"):
        gauntlet._elo_diff_from_score(0.5, num_players=1)


def test_score_from_counts_multiplayer_draw_credit() -> None:
    assert gauntlet._score_from_counts(0, 0, 0, num_players=4) == pytest.approx(0.25)
    assert gauntlet._score_from_counts(0, 0, 4, num_players=4) == pytest.approx(0.25)
    assert gauntlet._score_from_counts(1, 2, 1, num_players=4) == pytest.approx(1.25 / 4.0)
    # 2-player default unchanged.
    assert gauntlet._score_from_counts(0, 0, 0) == pytest.approx(0.5)
    assert gauntlet._score_from_counts(1, 0, 1) == pytest.approx(0.75)


def test_run_pair_uses_multiplayer_elo_baseline(monkeypatch) -> None:
    class FakeEnv:
        num_players = 4

    outcomes = iter([(1, 1), (1, 2), (1, 3), (1, 4)])  # a wins 1 of 4 games (equal strength)
    monkeypatch.setattr(gauntlet.loop, "_make_env", lambda: FakeEnv())
    monkeypatch.setattr(gauntlet, "_play_pair_game", lambda *args, **kwargs: next(outcomes))

    result = gauntlet.run_pair(
        gauntlet.Participant("a", "heuristic"),
        gauntlet.Participant("b", "heuristic"),
        games=4,
        budget=1,
        seed_base=100,
    )

    assert result["score"] == pytest.approx(0.25)
    assert result["elo_diff_a_minus_b"] == pytest.approx(0.0, abs=1e-6)


def test_make_ai_forwards_seed_and_num_players(monkeypatch) -> None:
    captured: dict = {}

    class FakeGumbelMCTSAI:
        def __init__(self, player, cfg, board_type):
            captured["player"] = player
            captured["cfg"] = cfg
            captured["board_type"] = board_type

    monkeypatch.setattr(gauntlet.loop, "GumbelMCTSAI", FakeGumbelMCTSAI)
    monkeypatch.setattr(gauntlet.loop, "NUM_PLAYERS", 3)

    gauntlet._make_ai(
        gauntlet.Participant("m", "model", "models/m.pth"),
        2,
        budget=32,
        seed=12345,
        num_players=4,
    )
    assert captured["player"] == 2
    assert captured["cfg"].rng_seed == 12345
    assert captured["cfg"].num_players == 4
    assert captured["cfg"].gumbel_simulation_budget == 32

    # Existing 3-arg minimal_alphazero_loop._make_ai caller also gets loop.NUM_PLAYERS.
    captured.clear()
    gauntlet.loop._make_ai(1, "models/m.pth", 16)
    assert captured["cfg"].num_players == 3
    assert captured["cfg"].rng_seed is None

    rand_ai = gauntlet._make_ai(
        gauntlet.Participant("r", "random"),
        1,
        budget=1,
        seed=777,
        num_players=4,
    )
    assert rand_ai.config.rng_seed == 777
    assert rand_ai.config.num_players == 4

    heur_ai = gauntlet._make_ai(
        gauntlet.Participant("h", "heuristic"),
        1,
        budget=1,
        seed=888,
        num_players=3,
    )
    assert heur_ai.config.rng_seed == 888
    assert heur_ai.config.num_players == 3


def test_build_pairs_rejects_self_pair() -> None:
    participants = {
        "a": gauntlet.Participant("a", "model", "a.pth"),
        "b": gauntlet.Participant("b", "heuristic"),
    }
    with pytest.raises(ValueError, match="self-pair"):
        gauntlet._build_pairs(participants, [gauntlet.PairSpec("a", "a")])


def test_dry_run_rejects_unknown_fixed_rating_early(tmp_path) -> None:
    output = tmp_path / "plan.json"
    with pytest.raises(ValueError, match="unknown participant"):
        gauntlet.main(
            [
                "--model",
                "frontier=/tmp/frontier.pth",
                "--baseline",
                "heuristic=heuristic",
                "--pair",
                "frontier:heuristic",
                "--fixed-rating",
                "typo=1500",
                "--games",
                "2",
                "--budget",
                "1",
                "--output",
                str(output),
                "--dry-run",
            ]
        )
    assert not output.exists()

