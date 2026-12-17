"""Choices can have the same source and destination but different effects."""

import pytest

from app.ai.mcts_tree import _move_key, _moves_match
from app.ai.tensor_gumbel_tree import (
    GPUGumbelMCTS, GPUGumbelMCTSConfig, MultiTreeMCTS, MultiTreeMCTSConfig,
)
from app.evaluation.search_pairs import canonical
from app.models import MoveType
from app.rules.default_engine import DefaultRulesEngine
from app.training.gpu_mcts_selfplay import GPUMCTSSelfplayRunner
from tests.contracts.test_contract_vectors import load_all_vectors


@pytest.fixture(scope="module")
def positions():
    rules = DefaultRulesEngine()
    result = {}
    for vector in load_all_vectors():
        s = vector.input_state
        result[vector.id] = (s, rules.get_valid_moves(s, s.current_player))
    return result


@pytest.mark.parametrize("name", [
    "multi_phase.full_sequence_with_territory.06_choose_territory_option",
    "territory_line.single_point_swing.square19",
])
def test_match_runner_does_not_replace_a_region_by_the_first_at_its_anchor(positions, name):
    _, moves = positions[name]
    choices = [m for m in moves if m.type == MoveType.CHOOSE_TERRITORY_OPTION]
    assert len(choices) > len({str(m.to) for m in choices})
    for i, selected in enumerate(choices):
        copy = selected.model_copy(update={"id": "replayed", "timestamp": None})
        assert canonical(moves, copy) is selected
        assert _moves_match(copy, selected)
        assert not any(_moves_match(copy, other) for other in choices[i + 1:])
        region = selected.disconnected_regions[0]
        same = region.model_copy(update={"spaces": list(reversed(region.spaces))})
        assert canonical(moves, copy.model_copy(update={"disconnected_regions": (same,)})) is selected


@pytest.mark.parametrize("name", [
    "multi_phase.full_sequence_with_territory.06_choose_territory_option",
    "territory_line.single_point_swing.square19",
    "territory_line.overlong_line.step1.square8",
    "recovery.overlength_option2_free",
])
def test_policies_conserve_mass_and_do_not_lose_a_choice(positions, name):
    state, moves = positions[name]
    batch = MultiTreeMCTS(MultiTreeMCTSConfig(device="cpu", simulation_budget=1))
    single = GPUGumbelMCTS(GPUGumbelMCTSConfig(device="cpu"))
    exporter = GPUMCTSSelfplayRunner.__new__(GPUMCTSSelfplayRunner)
    _, policies = batch.search_batch([state], None)
    assert sum(policies[0].values()) == pytest.approx(1.)
    assert len(policies[0]) == len(moves)
    for m in moves:
        key = single._move_to_key(m)
        assert key == batch._move_to_key(m) == exporter._move_to_key(m)
        assert policies[0][key] == pytest.approx(1. / len(moves))


def test_unique_search_identities_across_current_contracts(positions):
    tree = GPUGumbelMCTS(GPUGumbelMCTSConfig(device="cpu"))
    assert len(positions) >= 160
    for name, (_, moves) in positions.items():
        assert len(set(map(_move_key, moves))) == len(moves), name
        assert len(set(map(tree._move_to_key, moves))) == len(moves), name
