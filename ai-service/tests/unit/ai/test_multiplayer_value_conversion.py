"""Side-to-move network values -> the searching player's value in 3-4 player games.

The production networks give one trained value (column 0) for the player to
move. Search negated it whenever an opponent was to move. That is right for
two players only: in 3-4 player games the side-to-move value has a large
offset (column-0 mean ~+0.7 on square8 3p, ~-0.7 on hexagonal 4p and ~-0.99
late in hexagonal 4p games), so negating it gave every turn-passing move a
bonus of about twice the offset. Hexagonal 4p searches skipped free territory
claims (claiming keeps the turn, skipping passes it).

The fixture holds the two hexagonal 4p positions where that was seen: the
player to move can claim a region (+4 territory, keeps the turn) or skip.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.inference_evidence import observe_search
from app.ai.multiplayer_value import root_value_from_mover_value
from app.models import AIConfig, GameState, MoveType

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "hexagonal_4p_territory_claim.json"


def _positions() -> dict[str, GameState]:
    with FIXTURE.open(encoding="utf-8") as fh:
        data = json.loads(fh.read())
    return {k: GameState.model_validate(v) for k, v in data.items()}


class _TerritoryNet:
    """Stand-in network: side-to-move value = flat -0.95 + a small territory lead.

    The real hexagonal 4p network sits near -0.99 for every player to move
    late in the game; the small informative part here is the mover's
    territory lead over the average opponent.
    """

    def __init__(self) -> None:
        self.calls = 0

    def evaluate_batch(self, states, value_head=None):
        self.calls += 1
        vals = []
        for s in states:
            terr = {p.player_number: p.territory_spaces for p in s.players}
            mine = terr[s.current_player]
            others = [v for k, v in terr.items() if k != s.current_player]
            vals.append(-0.95 + 0.01 * (mine - sum(others) / len(others)))
        # A single zero is an invalid policy and would disable neural search,
        # testing a heuristic fallback instead of the mover's value conversion.
        from app.ai.canonical_move_encoding import get_encoder_for_board

        size = get_encoder_for_board(states[0].board.type).policy_size
        return vals, np.full((len(states), size), 1.0 / size, dtype=np.float32)

    def encode_move(self, move, board):
        return -1


class _FixedNet:
    def __init__(self, value: float) -> None:
        self.value = value

    def evaluate_batch(self, states, value_head=None):
        return [self.value] * len(states), np.zeros((len(states), 1), dtype=np.float32)

    def encode_move(self, move, board):
        return -1


# --- the conversion itself -------------------------------------------------


@pytest.mark.parametrize("v", [0.73, -0.41, 0.0, -0.99])
def test_two_player_conversion_is_plain_negation(v):
    for ref in (0.0, 0.5, -0.9):
        assert root_value_from_mover_value(v, True, 2, ref) == v
        assert root_value_from_mover_value(v, False, 2, ref) == -v


def test_flat_network_gives_no_turn_passing_bonus():
    # Every player to move rated -0.99, as the hexagonal 4p net does late on.
    for n in (3, 4):
        keep = root_value_from_mover_value(-0.99, True, n, reference=-0.99)
        passed = root_value_from_mover_value(-0.99, False, n, reference=-0.99)
        assert keep == passed == 0.0


def test_opponent_doing_better_than_root_is_bad_for_root():
    # Centred values are halved for 3-4 players (onto the +/-1 scale of wins).
    assert root_value_from_mover_value(0.8, False, 3, reference=0.6) == pytest.approx(-0.1)
    assert root_value_from_mover_value(0.4, False, 4, reference=0.7) == pytest.approx(0.15)
    assert root_value_from_mover_value(0.8, True, 4, reference=0.6) == pytest.approx(0.1)


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("ref", [0.7, 0.0, -0.99])
def test_no_ordinary_position_outranks_a_win_or_falls_below_a_loss(n, ref):
    # A finished game is +1 / -1 for the root player in every search.
    for v in np.linspace(-1.0, 1.0, 41):
        for mover_is_root in (True, False):
            x = root_value_from_mover_value(float(v), mover_is_root, n, ref)
            assert -1.0 <= x <= 1.0


def test_square8_3p_survey_case_win_is_on_top():
    # Reference +0.7 (square8 3p). An opponent to move rating itself -0.5
    # was worth 1.2 to the root player, above a win (1.0 here, 0.3 in MCTS).
    assert root_value_from_mover_value(-0.5, False, 3, reference=0.7) == pytest.approx(0.6)


# --- Descent ---------------------------------------------------------------


def _descent(player, n_players, net, think_ms=1000):
    from app.ai.descent_ai import DescentAI

    cfg = AIConfig(
        difficulty=5, think_time=think_ms, randomness=0.0, rngSeed=1,
        use_neural_net=False, num_players=n_players,
    )
    ai = DescentAI(player, cfg)
    ai.neural_net = net
    ai.nn_batcher = None
    ai.hex_encoder = None
    return ai


def test_descent_two_player_values_unchanged():
    ai = _descent(1, 2, _FixedNet(0.37))
    own = SimpleNamespace(current_player=1, players=[1, 2])
    opp = SimpleNamespace(current_player=2, players=[1, 2])
    ai._mp_value_ref = 0.25  # must be ignored for two players
    ai._mp_search_active = True
    ai._mp_num_players = 2
    assert ai._batch_evaluate_positions([own, opp]) == [0.37, -0.37]
    assert ai.evaluate_position(own) == 0.37
    assert ai.evaluate_position(opp) == -0.37


def test_descent_reported_evaluation_outside_search_is_the_raw_value():
    ai = _descent(2, 4, _FixedNet(-0.6))
    state = SimpleNamespace(current_player=2, players=[1, 2, 3, 4])
    assert ai.evaluate_position(state) == pytest.approx(-0.6)


def _root_children(ai, state):
    _, children, _, _, _ = ai._unpack_tt_entry(ai.transposition_table.get(ai._get_state_key(state)))
    return {data[0].type: data[1] for data in children.values()}


@pytest.mark.parametrize("key", ["hexagonal_4p_seed14_ply303", "hexagonal_4p_seed16_ply276"])
def test_descent_claims_free_territory_in_four_player_game(key):
    # A fixed number of Descent iterations (no clock) keeps this deterministic.
    state = _positions()[key]
    ai = _descent(state.current_player, 4, _TerritoryNet())
    ai._begin_mp_search(state)
    for _ in range(12):
        ai._descent_iteration(state, depth=0, deadline=None)
    vals = _root_children(ai, state)
    # old code: claim about -0.9, skip about +0.9
    assert vals[MoveType.CHOOSE_TERRITORY_OPTION] > vals[MoveType.SKIP_TERRITORY_PROCESSING]


# --- MCTS ------------------------------------------------------------------


def _mcts(player, n_players, net, think_ms=1500):
    from app.ai.mcts_ai import MCTSAI

    cfg = AIConfig(
        difficulty=8, think_time=think_ms, randomness=0.0, rngSeed=1,
        use_neural_net=False, num_players=n_players, board_type="hexagonal",
    )
    ai = MCTSAI(player, cfg)
    ai.neural_net = net
    ai.nn_batcher = None
    ai.hex_model = None
    ai.hex_encoder = None
    return ai


def test_mcts_two_player_leaf_values_unchanged():
    ai = _mcts(1, 2, _FixedNet(0.3))
    ai._mp_num_players = 2
    ai._mp_value_ref = 0.4  # must be ignored for two players
    for mover in (1, 2):
        st = SimpleNamespace(current_player=mover, players=[1, 2])
        for raw in (0.62, -0.18):
            assert ai._nn_leaf_side_value(raw, st) == raw


@pytest.mark.parametrize("key", ["hexagonal_4p_seed14_ply303", "hexagonal_4p_seed16_ply276"])
def test_mcts_values_the_territory_claim_above_the_skip(key):
    # MCTS at this budget (~100 visits, leaf batches of 16) splits visits
    # between two root moves almost evenly whatever their values, so the
    # check is on the backed-up values, read from the root player's view.
    state = _positions()[key]
    from app.ai.inference_evidence import observe_search

    net = _TerritoryNet()
    ai = _mcts(state.current_player, 4, net)
    with observe_search() as evidence:
        ai.select_move(state)
    assert ai.neural_net is net and evidence.failure is None and net.calls > 0
    q = {}
    for child in ai._training_root.children:
        mean = child.wins / max(1, child.visits)
        q[child.move.type] = mean if child.to_move_is_root else -mean
    # old code: claim about -0.9, skip about +0.9
    assert q[MoveType.CHOOSE_TERRITORY_OPTION] > q[MoveType.SKIP_TERRITORY_PROCESSING]


# --- Gumbel (CPU buffer and tensor tree) -----------------------------------


def test_gumbel_buffer_two_player_unchanged_and_multiplayer_centered():
    from app.ai.gumbel_common import LeafEvalRequest
    from app.ai.gumbel_mcts_ai import LeafEvaluationBuffer

    def run(n, ref):
        buf = LeafEvaluationBuffer(_FixedNet(-0.9))
        buf.add(LeafEvalRequest(game_state=None, is_opponent_perspective=False, action_idx=0, simulation_idx=0))
        buf.add(LeafEvalRequest(game_state=None, is_opponent_perspective=True, action_idx=1, simulation_idx=0))
        return [v for _, _, v in buf.flush(None, num_players=n, reference=ref)]

    assert run(2, 0.0) == [-0.9, 0.9]
    assert run(2, -0.9) == [-0.9, 0.9]
    assert run(4, -0.9) == [0.0, 0.0]


def test_tensor_tree_multiplayer_values_compare_like_with_like():
    from app.ai.tensor_gumbel_tree import GPUGumbelMCTS, GPUGumbelMCTSConfig
    from app.models import GameStatus

    s = GPUGumbelMCTS(GPUGumbelMCTSConfig(eval_mode="nn", device="cpu"))
    root = SimpleNamespace(current_player=1, players=[0, 0, 0, 0], game_status=GameStatus.ACTIVE)
    net = _FixedNet(-0.99)
    s._begin_mp_search(root, net)
    kids = [
        SimpleNamespace(current_player=1, players=[0] * 4, game_status=GameStatus.ACTIVE, winner=None),
        SimpleNamespace(current_player=2, players=[0] * 4, game_status=GameStatus.ACTIVE, winner=None),
    ]
    vals, _ = s._values_root_view(kids, net, root_player=1)
    assert vals == [0.0, 0.0]  # old code: [-0.99, +0.99]


# --- the real hexagonal 4p network (skipped when the checkpoint is absent) --


def _real_net_available() -> bool:
    try:
        from app.ai.neural_net import NeuralNetAI
    except ImportError:
        return False
    models = Path(__file__).resolve().parents[3] / "models"
    roots = [models, Path(os.environ.get("RINGRIFT_MODELS_DIR", "/nonexistent"))]
    try:
        import app

        roots.append(Path(app.__file__).resolve().parent.parent / "models")
        roots.append(Path(app.__file__).parent.parent / "models")
    except (ImportError, AttributeError, TypeError):
        pass
    return any((r / "ringrift_best_hexagonal_4p.pth").exists() for r in roots)


@pytest.mark.slow
@pytest.mark.skipif(not _real_net_available(), reason="hexagonal 4p checkpoint not available")
@pytest.mark.parametrize("key", ["hexagonal_4p_seed14_ply303", "hexagonal_4p_seed16_ply276"])
def test_real_network_descent_values_claim_above_skip(key):
    # The real network rates every player to move here at -0.99 +- 0.01, so
    # its own preference is tiny (claim ahead by 0.001-0.01 after 20
    # iterations); before the fix the turn-passing bonus (about +1.9 for the
    # skip) decided. A clocked search can land on a near-tie, so the check
    # uses a fixed number of iterations.
    from app.ai.descent_ai import DescentAI

    state = _positions()[key]
    cfg = AIConfig(
        difficulty=5, think_time=2000, randomness=0.0,
        rngSeed=1, nn_model_id="ringrift_best_hexagonal_4p", use_neural_net=True,
        num_players=4, board_type="hexagonal",
    )
    ai = DescentAI(state.current_player, cfg)
    if ai.neural_net is None:
        pytest.skip("network did not load")
    ai._begin_mp_search(state)
    for _ in range(20):
        ai._descent_iteration(state, depth=0, deadline=None)
    vals = _root_children(ai, state)
    assert vals[MoveType.CHOOSE_TERRITORY_OPTION] > vals[MoveType.SKIP_TERRITORY_PROCESSING]
    assert abs(vals[MoveType.SKIP_TERRITORY_PROCESSING]) < 0.1  # no turn-passing bonus


# --- MCTS finished games ---------------------------------------------------


@pytest.mark.parametrize("winner,expected", [(1, 1.0), (2, -1.0), (None, 0.0)])
def test_mcts_finished_game_is_plus_or_minus_one_in_3p(winner, expected):
    # It used to be centred like a network value: a win was 1 - 0.7 = 0.3
    # on square8 3p, below ordinary positions.
    from app.ai.mcts_ai import MCTSAI

    ai = MCTSAI(1, AIConfig(difficulty=6, think_time=10, randomness=0.0, use_neural_net=False))
    ai._mp_num_players, ai._mp_value_ref = 3, 0.7
    state = SimpleNamespace(game_status="completed", winner=winner, current_player=1, players=[1, 2, 3])
    assert ai._terminal_leaf_side_value(state, use_vector_head=False) == pytest.approx(expected)


@pytest.mark.parametrize("num_players", [2, 3, 4])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_unusable_network_value_is_neutral_and_recorded(num_players, bad):
    with observe_search() as evidence:
        assert root_value_from_mover_value(bad, True, num_players) == 0.0
    assert evidence.failure == "neural_inference_failed"
