"""Old AI module names must still resolve constructors in saved experiments."""

import importlib
import pickle

import pytest

from app.models import BoardType, GameStatus
from app.training.initial_state import create_initial_state

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.mark.parametrize(
    ("module", "symbol"),
    [
        ("ebmo_ai", "EBMO_AI"),
        ("ebmo_ai", "EBMOAI"),
        ("ebmo_network", "EBMOConfig"),
        ("ebmo_network", "ValueHead"),  # Used by old models, absent from __all__.
        ("gmo_ai", "GMOConfig"),
        ("gmo_ai", "GMOAI"),
        ("gmo_ai", "OnlineLearner"),
        ("gmo_v2", "GMOv2AI"),
        ("ig_gmo", "IGGMO"),
    ],
)
def test_legacy_pickle_global_resolves_to_the_shipped_class(module, symbol):
    # A protocol-0 GLOBAL containing just a known module and class name.
    reference = f"carchive.deprecated_ai.{module}\n{symbol}\n.".encode("ascii")
    shipped = importlib.import_module(f"app.ai._deprecated_{module}")
    assert pickle.loads(reference) is getattr(shipped, symbol)


@pytest.mark.parametrize("module", ["ebmo_network", "ebmo_ai", "gmo_ai", "gmo_v2", "ig_gmo"])
def test_archive_keeps_the_implementation_exports(module):
    legacy = importlib.import_module(f"archive.deprecated_ai.{module}")
    shipped = importlib.import_module(f"app.ai._deprecated_{module}")
    names = getattr(shipped, "__all__", [n for n in vars(shipped) if not n.startswith("_")])
    assert set(getattr(legacy, "__all__", names)) == set(names)
    for name in names:
        assert name in dir(legacy)
        assert getattr(legacy, name) is getattr(shipped, name)


@pytest.mark.parametrize("module", ["ig_gmo", "gmo_v2"])
def test_archived_move_selection_reaches_game_engine(module):
    legacy = importlib.import_module(f"archive.deprecated_ai.{module}")
    factory = getattr(legacy, f"create_{module}")
    ai = factory(player_number=1, device="cpu")
    state = create_initial_state(BoardType.SQUARE8)
    state.game_status = GameStatus.COMPLETED
    assert ai.select_move(state) is None
    if module == "ig_gmo":
        assert ai.evaluate_position(state) == 0.0
