"""Use synthetic weights and scripted outcomes. No training or tournaments."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from app.models import AI_BOARDS, BoardType, GameStatus
from scripts import (
    evaluate_nn_models as evaluation,
    gmo_post_training_eval as post,
)


@pytest.mark.parametrize(
    ("count", "wins", "rate1", "rate2"),
    [(1, 1, 1.0, 0.0), (3, 2, 0.5, 1.0), (4, 2, 0.5, 0.5)],
)
def test_evaluation_counts_only_games_actually_played(monkeypatch, count, wins, rate1, rate2):
    seeds = []
    games = []

    def create(name, player_number, **kwargs):
        assert kwargs["board_type"] == BoardType.HEX8

        def reset(*, rng_seed):
            seeds.append((player_number, rng_seed))

        return SimpleNamespace(name=name, reset_for_new_game=reset)

    def play(first, second, game_id, board_type):
        games.append((first.name, second.name, game_id, board_type))
        return [1, 2, 2, 1][len(games) - 1], 10 * len(games)

    monkeypatch.setattr(evaluation, "create_ai", create)
    monkeypatch.setattr(evaluation, "play_game", play)
    result = evaluation.evaluate_model("gmo", None, "random", count, "cpu", BoardType.HEX8)
    assert len(games) == result.games_played == count
    assert len({g[2] for g in games}) == count
    assert all(g[3] == BoardType.HEX8 for g in games)
    assert sum(g[0] == "gmo" for g in games) == (count + 1) // 2
    assert seeds == [(p, i * 1000 + p) for i in range(count) for p in (1, 2)]
    assert result.total_wins == wins
    assert result.win_rate == pytest.approx(wins / count)
    assert result.win_rate_as_p1 == rate1
    assert result.win_rate_as_p2 == rate2
    assert result.avg_game_length == 5 * (count + 1)


@pytest.mark.parametrize("count", [0, -1, False])
def test_no_report_for_invalid_counts(monkeypatch, count):
    create = Mock()
    monkeypatch.setattr(evaluation, "create_ai", create)
    with pytest.raises(ValueError, match="positive"):
        evaluation.evaluate_model("gmo", None, "random", count)
    create.assert_not_called()


@pytest.mark.parametrize("board", AI_BOARDS)
def test_cli_uses_the_requested_board(monkeypatch, board):
    monkeypatch.setattr(sys, "argv", ["eval", "--model", "random", "--board-type", board.value])
    run = Mock(return_value=[object()])
    monkeypatch.setattr(evaluation, "run_tournament", run)
    monkeypatch.setattr(evaluation, "print_summary", Mock())
    monkeypatch.setattr(evaluation, "save_results", Mock())
    evaluation.main()
    assert run.call_args.kwargs["board_type"] == board


@pytest.mark.parametrize("extra", [["--board-type", "unknown"], ["--board-type", "square10"], ["--games", "0"], []])
def test_failed_cli_never_replaces_a_good_report(monkeypatch, tmp_path, extra):
    output = tmp_path / "last-good.json"
    output.write_text("prior")
    monkeypatch.setattr(sys, "argv", ["eval", "--model", "unknown", "--output", str(output), *extra])
    run = Mock(return_value=[])
    monkeypatch.setattr(evaluation, "run_tournament", run)
    with pytest.raises(SystemExit) as exited:
        evaluation.main()
    assert exited.value.code != 0
    assert output.read_text() == "prior"
    assert run.call_count == (0 if extra else 1)


@pytest.mark.parametrize("name", ["ig_gmo", "ebmo", "gmo_v2"])
def test_missing_or_incomplete_weights_do_not_score_a_fresh_model(name, tmp_path):
    path = tmp_path / "absent.pt"
    with pytest.raises(FileNotFoundError):
        evaluation.create_ai(name, 1, str(path), device="cpu")
    torch.save({"model_state_dict": {}}, path)
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        evaluation.create_ai(name, 1, str(path), device="cpu")


@pytest.mark.parametrize("name", ["ig_gmo", "ebmo", "gmo_v2"])
def test_synthetic_checkpoint_round_trip(monkeypatch, tmp_path, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RINGRIFT_EBMO_MODEL_PATH", raising=False)
    path = tmp_path / "model.pt"
    original = evaluation.create_ai(name, 1, device="cpu")
    if name == "ebmo":
        from app.ai.ebmo_network import save_ebmo_model

        save_ebmo_model(original.network, str(path))
        expected = original.network
    else:
        original.save_checkpoint(path)
        expected = original.value_net
    restored = evaluation.create_ai(name, 2, str(path), device="cpu")
    assert restored.player_number == 2 and restored.device.type == "cpu"
    actual = restored.network if name == "ebmo" else restored.value_net
    actual_state = actual.state_dict()
    assert all(torch.equal(v, actual_state[k]) for k, v in expected.state_dict().items())


def test_post_training_uses_importable_evaluator(monkeypatch, tmp_path):
    # Loading a detached dataclass module used to fail before the first pairing.
    mocked = Mock(return_value=object())
    saved = Mock()
    monkeypatch.setattr(evaluation, "evaluate_model", mocked)
    monkeypatch.setattr(evaluation, "print_summary", Mock())
    monkeypatch.setattr(evaluation, "save_results", saved)
    monkeypatch.setattr(post, "generate_summary", Mock(return_value="ok"))
    output = str(tmp_path / "results.json")
    results = post.run_evaluation(str(tmp_path / "absent.pt"), output, "cpu")
    assert len(results) == mocked.call_count == 6
    assert {call.kwargs["model_type"] for call in mocked.call_args_list} == {"gmo", "gmo_gumbel"}
    saved.assert_called_once_with(results, output)


@pytest.mark.parametrize("name", ["gmo", "gmo_v2", "gmo_gumbel", "ig_gmo", "ebmo"])
def test_fixed_size_encoder_cannot_silently_score_another_board(name):
    with pytest.raises(ValueError, match="square8"):
        evaluation.create_ai(name, 1, device="cpu", board_type=BoardType.HEX8)


def test_partial_tournament_keeps_prior_report(monkeypatch, tmp_path):
    output = tmp_path / "results.json"
    output.write_text("prior")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--model",
            "random",
            "--baselines",
            "random,missing",
            "--output",
            str(output),
        ],
    )
    monkeypatch.setattr(evaluation, "evaluate_model", Mock(side_effect=[object(), ValueError()]))
    monkeypatch.setattr(evaluation, "print_summary", Mock())
    with pytest.raises(SystemExit) as exited:
        evaluation.main()
    assert exited.value.code != 0
    assert output.read_text() == "prior"


@pytest.mark.parametrize("limit", [0, 2])
def test_unfinished_game_is_not_scored_as_a_draw(monkeypatch, limit):
    state = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
    monkeypatch.setattr(evaluation, "create_initial_state", Mock(return_value=state))
    monkeypatch.setattr(evaluation.GameEngine, "get_valid_moves", Mock(return_value=[]))
    monkeypatch.setattr(evaluation.GameEngine, "get_phase_requirement", Mock(return_value=None))
    with pytest.raises(RuntimeError, match="Unfinished game"):
        evaluation.play_game(None, None, "stuck", max_moves=limit)


def test_terminal_bookkeeping_winner_counts_at_limit(monkeypatch):
    state = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
    terminal = SimpleNamespace(game_status=GameStatus.COMPLETED, winner=2)
    engine = Mock()
    engine.get_valid_moves.return_value = []
    engine.apply_move.return_value = terminal
    monkeypatch.setattr(evaluation, "create_initial_state", Mock(return_value=state))
    monkeypatch.setattr(evaluation, "GameEngine", engine)
    assert evaluation.play_game(None, None, "terminal", max_moves=1) == (2, 1)
    engine.apply_move.assert_called_once_with(state, engine.synthesize_bookkeeping_move.return_value)


def test_legacy_ebmo_does_not_need_a_value_head(tmp_path):
    from app.ai.ebmo_network import EBMOConfig, EBMONetwork

    config = EBMOConfig(residual_filters=32, num_residual_blocks=1)
    model = EBMONetwork(config)
    weights = {k: v for k, v in model.state_dict().items() if not k.startswith("value_head.")}
    path = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": weights, "config": vars(config)}, path)
    restored = evaluation.create_ai("ebmo", 1, str(path), device="cpu")
    assert restored.ebmo_config.residual_filters == 32
    assert all(torch.equal(v, restored.network.state_dict()[k]) for k, v in weights.items())


def test_ig_gmo_uses_only_trained_legality_weights(tmp_path):
    model = evaluation.create_ai("ig_gmo", 1, device="cpu")
    path = tmp_path / "optional.pt"
    model.legality_net = None
    model.save_checkpoint(path)
    with pytest.raises(ValueError, match="legality"):
        evaluation.create_ai("ig_gmo", 1, str(path), device="cpu")
    model.ig_config.use_soft_legality = False
    model.save_checkpoint(path)
    restored = evaluation.create_ai("ig_gmo", 1, str(path), device="cpu")
    assert restored.legality_net is None


@pytest.mark.parametrize("winner", [None, 3, True])
def test_completed_game_requires_one_of_the_two_players(monkeypatch, winner):
    state = SimpleNamespace(game_status=GameStatus.COMPLETED, winner=winner)
    monkeypatch.setattr(evaluation, "create_initial_state", Mock(return_value=state))
    with pytest.raises(RuntimeError, match="winner"):
        evaluation.play_game(None, None, "invalid")


def test_default_limit_allows_large_board_game_beyond_600(monkeypatch):
    state = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1)
    terminal = SimpleNamespace(game_status=GameStatus.COMPLETED, winner=1)
    engine = Mock()
    engine.get_valid_moves.return_value = [object()]
    engine.apply_move.side_effect = [state] * 600 + [terminal]
    monkeypatch.setattr(evaluation, "create_initial_state", Mock(return_value=state))
    monkeypatch.setattr(evaluation, "GameEngine", engine)
    assert evaluation.play_game(Mock(), None, "long", BoardType.SQUARE19) == (1, 601)


@pytest.mark.parametrize(("name", "difficulty", "ms"), [("mcts", 5, 3000), ("mcts_d5", 5, 5000), ("mcts_d7", 7, 10000)])
def test_mcts_factory_uses_board_and_preserves_budgets(name, difficulty, ms):
    ai = evaluation.create_ai(name, 1, device="cpu", board_type=BoardType.HEX8)
    assert ai.config.board_type == "hex8"
    assert ai.config.difficulty == difficulty
    assert ai.config.think_time == ms
    assert not ai.config.use_neural_net
