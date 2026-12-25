"""RED->GREEN regression tests for gumbel_mcts_gpu, gpu_canonical_export, and gpu_persona_mixin."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_canonical_export import (
    convert_gpu_history_to_canonical,
    export_game_to_canonical_dict,
    validate_canonical_move_sequence,
)
from app.ai.gpu_game_types import GamePhase, GameStatus, MoveType
from app.ai.gpu_persona_mixin import GPUPersonaMixin
from app.ai.gumbel_common import GumbelAction
from app.ai.gumbel_mcts_gpu import (
    GPUSimulationEngine,
    GPUSimulationRequest,
    GumbelMCTSGPU,
    create_gumbel_mcts_gpu,
)
from app.models import (
    AIConfig,
    BoardType,
    Move,
    MoveType as CanonicalMoveType,
    Position,
)
from app.training.initial_state import create_initial_state


class TestGumbelMctsGpuParity:
    def test_init_forwards_supplied_neural_net_to_super_without_disk_load(self):
        fake_nn = MagicMock()
        config = AIConfig(difficulty=7, allow_fresh_weights=False)
        # If neural_net is not forwarded to GumbelMCTSAI.__init__, super() tries to
        # load a missing checkpoint from disk and raises RuntimeError.
        ai = GumbelMCTSGPU(
            player_number=1,
            config=config,
            board_type=BoardType.SQUARE8,
            neural_net=fake_nn,
            gpu_simulation=False,
            device=torch.device("cpu"),
        )
        assert ai.neural_net is fake_nn

    def test_cpu_fallback_run_simulations_does_not_crash_with_attribute_error(self):
        fake_nn = MagicMock()
        config = AIConfig(difficulty=7)
        ai = GumbelMCTSGPU(
            player_number=1,
            config=config,
            board_type=BoardType.SQUARE8,
            neural_net=fake_nn,
            gpu_simulation=False,
            device=torch.device("cpu"),
        )
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        move = Move(
            id="m0",
            type=CanonicalMoveType.PLACE_RING,
            player=1,
            to=Position(x=3, y=3),
        )
        action = GumbelAction(
            move=move, policy_logit=0.0, gumbel_noise=0.0, perturbed_value=0.0
        )

        values = ai._run_simulations_for_action(action, state, num_simulations=2)
        assert len(values) == 2
        assert all(-1.0 <= v <= 1.0 for v in values)

    def test_simulation_engine_uses_batch_num_players_and_validates_inputs(self):
        engine = GPUSimulationEngine(
            board_type=BoardType.SQUARE8,
            num_players=2,
            device=torch.device("cpu"),
            max_simulation_depth=0,
        )
        # 3-player batch state where P1 has 2 territory, P2 has 0, P3 has 8.
        # True territory ratio for P1 is 2*(2/10) - 1 = -0.6 (NOT 2*(2/2) - 1 = +1.0!).
        batch_state = BatchGameState.create_batch(
            batch_size=1,
            board_size=8,
            num_players=3,
            device=torch.device("cpu"),
        )
        batch_state.territory_count[0, 1] = 2
        batch_state.territory_count[0, 2] = 0
        batch_state.territory_count[0, 3] = 8

        vals = engine._run_gpu_simulations(batch_state, player_to_evaluate=1)
        assert vals[0] == pytest.approx(-0.6, abs=1e-5)

        with pytest.raises(ValueError, match="player_to_evaluate"):
            engine._run_gpu_simulations(batch_state, player_to_evaluate=0)
        with pytest.raises(ValueError, match="player_to_evaluate"):
            engine._run_gpu_simulations(batch_state, player_to_evaluate=4)

        st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        with pytest.raises(ValueError, match="num_simulations"):
            engine.run_simulations_batch(
                [GPUSimulationRequest(action_idx=0, game_state=st, num_simulations=-1)],
                player_to_evaluate=1,
            )

    def test_create_gumbel_mcts_gpu_rejects_unknown_board_type(self):
        with pytest.raises(ValueError, match="Unknown board_type"):
            create_gumbel_mcts_gpu(
                board_type="sqaure8",
                neural_net=MagicMock(),
                gpu_simulation=False,
                device=torch.device("cpu"),
            )


class TestGpuCanonicalExportParity:
    def test_export_game_marks_draw_and_max_moves_as_completed_with_consistent_timestamps(self):
        batch = BatchGameState.create_batch(
            batch_size=2,
            board_size=8,
            num_players=2,
            device=torch.device("cpu"),
        )
        batch.game_status[0] = GameStatus.DRAW
        batch.winner[0] = 0
        batch.game_status[1] = GameStatus.MAX_MOVES
        batch.winner[1] = 0

        draw_export = export_game_to_canonical_dict(batch, game_idx=0, board_type="square8")
        assert draw_export["winner"] is None
        assert draw_export["status"] == "completed"
        assert draw_export["game_status"] == "completed"
        assert draw_export["completed"] is True
        assert draw_export["timestamp"] == draw_export["created_at"]

        max_export = export_game_to_canonical_dict(batch, game_idx=1, board_type="square8")
        assert max_export["completed"] is True
        assert max_export["status"] == "completed"

    def test_game_number_and_second_do_not_make_two_games_one(self):
        """The importer and the training export keep only one of two games with the same id."""
        ids = {
            export_game_to_canonical_dict(
                BatchGameState.create_batch(batch_size=1, board_size=8, num_players=2, device=torch.device("cpu")),
                game_idx=0,
                board_type="square8",
            )["game_id"]
            for _ in range(2)
        }
        assert len(ids) == 2

    def test_convert_gpu_history_bounds_by_tensor_length(self):
        history = torch.full((1, 2, 9), -1, dtype=torch.int16)
        history[0, 0] = torch.tensor(
            [MoveType.PLACEMENT, 1, -1, -1, 3, 3, GamePhase.RING_PLACEMENT, -1, -1],
            dtype=torch.int16,
        )
        history[0, 1] = torch.tensor(
            [MoveType.MOVEMENT, 1, 3, 3, 3, 4, GamePhase.MOVEMENT, -1, -1],
            dtype=torch.int16,
        )
        fake_state = SimpleNamespace(move_history=history, max_history_moves=50)

        moves = convert_gpu_history_to_canonical(fake_state, game_idx=0, board_type="square8")
        assert len(moves) == 2

    def test_validate_canonical_move_sequence_handles_non_int_and_bool_player(self):
        is_valid, errors = validate_canonical_move_sequence(
            [
                {"type": "place_ring", "player": None, "phase": "ring_placement"},
                {"type": "place_ring", "player": True, "phase": "ring_placement"},
            ],
            num_players=2,
        )
        assert is_valid is False
        assert len(errors) == 2


class _DummyPersonaRunner(GPUPersonaMixin):
    def __init__(
        self,
        batch_size: int = 2,
        num_players: int = 2,
        board_type: str | None = None,
        board_size: int = 8,
        per_player_personas: list[str] | None = None,
    ):
        self.batch_size = batch_size
        self.num_players = num_players
        self.board_type = board_type
        self.board_size = board_size
        self.per_player_personas = per_player_personas
        self.persona_pool = None
        self.weight_noise = 0.0
        self.state = SimpleNamespace(
            current_player=torch.tensor([0, 3], dtype=torch.int32)
        )


class TestGpuPersonaMixinParity:
    def test_get_weights_for_current_players_does_not_wrap_on_zero_or_crash_on_oob(self):
        runner = _DummyPersonaRunner(batch_size=2, num_players=2)
        w1 = {"id": 1.0}
        w2 = {"id": 2.0}
        weights_list = [[w1, w2], [w1, w2]]

        selected = runner.get_weights_for_current_players(weights_list)
        assert selected is not None
        # current_player == 0 must clamp to index 0 (w1), NOT wrap around to -1 (w2)!
        assert selected[0] is w1
        # current_player == 3 (OOB for 2p) must clamp cleanly to index 1 (w2), not raise IndexError
        assert selected[1] is w2

    def test_matchup_and_persona_profile_getters_return_defensive_copies(self):
        m = GPUPersonaMixin.get_training_matchup("3p_mixed")
        orig_len = len(m)
        m.append("mutated_persona")
        assert len(GPUPersonaMixin.get_training_matchup("3p_mixed")) == orig_len

        profiles = GPUPersonaMixin.get_all_persona_profiles()
        if profiles:
            first_key = next(iter(profiles))
            profiles[first_key]["__sentinel__"] = 999.0
            fresh = GPUPersonaMixin.get_all_persona_profiles()
            assert "__sentinel__" not in fresh[first_key]

    def test_generate_weights_list_validates_per_player_personas_length(self):
        runner = _DummyPersonaRunner(
            batch_size=1,
            num_players=3,
            per_player_personas=["aggressive", "defensive"],
        )
        with pytest.raises(ValueError, match="per_player_personas length"):
            runner._generate_weights_list()

    def test_default_weights_infers_hex8_and_hexagonal_from_board_size(self, monkeypatch):
        calls: list[str] = []

        def _fake_get_weights_for_board(board_type: str, num_players: int):
            calls.append(board_type)
            return {"stack_count": 1.0}

        import app.ai.heuristic_weights as hw

        monkeypatch.setattr(hw, "get_weights_for_board", _fake_get_weights_for_board)
        monkeypatch.setattr(
            "app.training.cmaes_registry_integration.load_heuristic_weights_from_registry",
            lambda **kwargs: None,
        )

        hex8_runner = _DummyPersonaRunner(board_type=None, board_size=9)
        hex8_runner._default_weights()
        hex_runner = _DummyPersonaRunner(board_type=None, board_size=25)
        hex_runner._default_weights()

        assert calls == ["hex8", "hexagonal"]
