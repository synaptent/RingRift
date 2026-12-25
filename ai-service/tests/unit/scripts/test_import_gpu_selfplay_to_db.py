"""The GPU game importer must apply each recorded decision exactly once.

Covers recorded ring payments for lines, territory regions named by any of their
cells, explicit no-placement turns, and replays that end with another winner.
Also covers which positions it stores, and that the training export needs no others.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest

import scripts.import_gpu_selfplay_to_db as importer
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GamePhase,
    GameState,
    MarkerInfo,
    Move,
    MoveType,
    Position,
    RingStack,
)
from app.training.initial_state import create_initial_state
from app.training.replay_filter import stored_game_problem
from app.utils.numpy_utils import safe_load_npz

NOW = datetime(2026, 1, 1)
RECORDED_GAMES = Path(__file__).resolve().parents[4] / "tests/fixtures/py-differential/games.json"


def _state(phase: GamePhase) -> GameState:
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    state.current_phase = phase
    state.current_player = 1
    return state


def _stack(state: GameState, x: int, y: int, owner: int) -> None:
    pos = Position(x=x, y=y)
    state.board.stacks[pos.to_key()] = RingStack(
        position=pos, rings=[owner], stackHeight=1, capHeight=1, controllingPlayer=owner
    )


def _marker(state: GameState, x: int, y: int, owner: int) -> None:
    pos = Position(x=x, y=y)
    state.board.markers[pos.to_key()] = MarkerInfo(player=owner, position=pos, type="regular")


def _move(kind: MoveType, to: tuple[int, int] | None = None, frm: tuple[int, int] | None = None) -> Move:
    return Move(
        id="gpu",
        type=kind,
        player=1,
        from_pos=Position(x=frm[0], y=frm[1]) if frm else None,
        to=Position(x=to[0], y=to[1]) if to else None,
        timestamp=NOW,
        think_time=0,
        move_number=1,
    )


@pytest.mark.parametrize("recorded", [MoveType.PROCESS_LINE, MoveType.CHOOSE_LINE_OPTION])
def test_line_uses_the_recorded_ring_payment(recorded):
    """Older files call an exact-length line choose_line_option; it is stored as process_line."""
    state = _state(GamePhase.LINE_PROCESSING)
    for x in range(4):
        _marker(state, x, 2, owner=1)
    _stack(state, 1, 5, owner=1)
    _stack(state, 6, 6, owner=1)
    _stack(state, 5, 0, owner=2)

    moves, _ = importer.expand_gpu_jsonl_moves_to_canonical(
        [_move(recorded, to=(0, 2)), _move(MoveType.ELIMINATE_RINGS_FROM_STACK, to=(6, 6))], state
    )

    payments = [m.to.to_key() for m in moves if m.type == MoveType.ELIMINATE_RINGS_FROM_STACK]
    assert moves[0].type == MoveType.PROCESS_LINE
    assert payments == ["6,6"]


@pytest.mark.parametrize(
    ("line_end", "collapsed"),
    [
        ({"x": 5, "y": 2}, {"2,2", "3,2", "4,2", "5,2"}),
        ({"x": 2, "y": 5}, {"2,2", "2,3", "2,4", "2,5"}),
        (None, None),
        ({"x": 7, "y": 2}, "stops"),
    ],
)
def test_line_end_tells_two_lines_from_one_cell_apart(line_end, collapsed):
    """Files from before 24 Dec 2026 name no end and get the engine's first line, as they did."""
    state = _state(GamePhase.LINE_PROCESSING)
    for x, y in [(2, 2), (3, 2), (4, 2), (5, 2), (2, 3), (2, 4), (2, 5)]:
        _marker(state, x, y, owner=1)
    _stack(state, 6, 6, owner=2)
    record = {"type": "process_line", "player": 1, "to": {"x": 2, "y": 2}, "lineEnd": line_end}
    line = importer.parse_move(record, 1, NOW.isoformat(), BoardType.SQUARE8)
    if collapsed == "stops":
        with pytest.raises(RuntimeError):
            importer.expand_gpu_jsonl_moves_to_canonical([line], state)
        return
    if collapsed is None:
        first = GameEngine.get_valid_moves(state, 1)[0]
        collapsed = {cell.to_key() for cell in first.formed_lines[0].positions}

    _, final = importer.expand_gpu_jsonl_moves_to_canonical([line], state)

    assert set(final.board.collapsed_spaces) == collapsed


def test_no_placement_turn_is_applied_once():
    state = _state(GamePhase.RING_PLACEMENT)
    for player in state.players:
        player.rings_in_hand = 0
    _stack(state, 2, 2, owner=1)
    _stack(state, 6, 6, owner=2)

    moves, _ = importer.expand_gpu_jsonl_moves_to_canonical(
        [_move(MoveType.NO_PLACEMENT_ACTION), _move(MoveType.MOVE_STACK, to=(2, 4), frm=(2, 2))], state
    )

    assert [m.type for m in moves[:2]] == [MoveType.NO_PLACEMENT_ACTION, MoveType.MOVE_STACK]


@pytest.mark.parametrize(("recorded", "paid"), [(("6,6",), "6,6"), (("1,5",), "1,5"), (None, "1,5")])
def test_recovery_is_paid_from_the_recorded_stack(recorded, paid):
    """Files from before 23 Dec 2026 do not name the stack and get the engine's first choice."""
    state = _state(GamePhase.MOVEMENT)
    _marker(state, 3, 3, owner=1)
    for x, y in [(1, 5), (6, 6)]:
        _stack(state, x, y, owner=2)
        state.board.stacks[f"{x},{y}"].rings = [1, 2]
        state.board.stacks[f"{x},{y}"].stack_height = 2
    slide = _move(MoveType.RECOVERY_SLIDE, to=(3, 4), frm=(3, 3)).model_copy(update={"extraction_stacks": recorded})

    moves, final = importer.expand_gpu_jsonl_moves_to_canonical([slide], state)

    assert moves[0].extraction_stacks == (paid,)
    assert final.board.stacks[paid].rings == [2]


def test_no_territory_record_before_forced_elimination_is_skipped():
    """The simulator records an empty territory phase that the engine passes over."""
    state = _state(GamePhase.FORCED_ELIMINATION)
    for player in state.players:
        player.rings_in_hand = 0
    for x, y in [(1, 0), (0, 1), (1, 1)]:
        state.board.collapsed_spaces[f"{x},{y}"] = 2
    _stack(state, 0, 0, owner=1)
    _stack(state, 5, 5, owner=2)

    moves, _ = importer.expand_gpu_jsonl_moves_to_canonical(
        [_move(MoveType.NO_TERRITORY_ACTION), _move(MoveType.FORCED_ELIMINATION, to=(0, 0))], state
    )

    assert moves[0].type == MoveType.FORCED_ELIMINATION


@pytest.mark.parametrize("cell", [(0, 0), (1, 0), (0, 1)])
def test_region_matches_by_any_of_its_cells(cell):
    """The corner region is (0,0), (1,0), (0,1), closed off by player 2's markers."""
    state = _state(GamePhase.TERRITORY_PROCESSING)
    for x, y in [(2, 0), (1, 1), (0, 2)]:
        _marker(state, x, y, owner=2)
    _stack(state, 5, 5, owner=1)
    _stack(state, 6, 3, owner=2)
    offered = GameEngine.get_valid_moves(state, 1)
    assert MoveType.CHOOSE_TERRITORY_OPTION in {m.type for m in offered}

    def match(to: tuple[int, int]) -> Move | None:
        return importer._find_matching_candidate_move(
            offered, desired_type=MoveType.CHOOSE_TERRITORY_OPTION, from_pos=None, to_pos=Position(x=to[0], y=to[1])
        )

    assert match(cell) is not None
    assert match((4, 7)) is None


@pytest.mark.parametrize(("replayed", "imported"), [(1, True), (2, False), (None, True)])
def test_game_with_another_winner_is_rejected(monkeypatch, capsys, replayed, imported):
    final = _state(GamePhase.GAME_OVER).model_copy(update={"winner": replayed})
    monkeypatch.setattr(importer, "expand_gpu_jsonl_moves_to_canonical", lambda *a, **k: ([], final))
    stored = []

    class FakeDB:
        def store_game(self, **kwargs):
            stored.append(kwargs["final_state"].winner)

    record = {"game_id": "g", "board_type": "square8", "num_players": 2, "winner": 1, "moves": []}

    assert importer.import_game(FakeDB(), record, "test") is imported
    assert stored == ([1] if imported else [])
    assert ("Rejected g" in capsys.readouterr().out) is not imported


@pytest.mark.parametrize(
    ("recorded", "stored"),
    [
        ({}, "ring_elimination"),
        ({"termination_reason": "status:completed:territory"}, "status:completed:ring_elimination"),
    ],
)
def test_reason_comes_from_the_finished_turn(monkeypatch, recorded, stored):
    """The simulator stopped at a territory win; the last payment also reached the ring threshold."""
    final = _state(GamePhase.GAME_OVER).model_copy(update={"winner": 1})
    final.players[0].eliminated_rings = final.victory_threshold
    monkeypatch.setattr(importer, "expand_gpu_jsonl_moves_to_canonical", lambda *a, **k: ([], final))
    saved = {}

    class FakeDB:
        def store_game(self, **kwargs):
            saved.update(kwargs["metadata"])

    record = {"board_type": "square8", "num_players": 2, "winner": 1, "moves": [], "victory_type": "territory"}

    assert importer.import_game(FakeDB(), {**record, **recorded}, "test")
    assert (saved["victory_type"], saved["termination_reason"]) == ("ring_elimination", stored)


@pytest.fixture
def imported(tmp_path, monkeypatch):
    """A recorded whole game with 126 moves, stored by the importer in a new database."""
    recorded = json.loads(RECORDED_GAMES.read_text())[0]
    assert (recorded["board"], recorded["players"], len(recorded["moves"])) == ("square8", 2, 126)
    final, moves = create_initial_state(board_type=BoardType.SQUARE8, num_players=2), []
    for number, row in enumerate(recorded["moves"], 1):
        # Without the phase, so that it has to be worked out while storing
        details = {key: value for key, value in row.items() if key != "phase"}
        moves.append(Move.model_validate({**details, "id": str(number), "timestamp": NOW, "thinkTime": 0}))
        final = GameEngine.apply_move(final, moves[-1], trace_mode=True, recorded_replay=True)
    monkeypatch.setattr(importer, "expand_gpu_jsonl_moves_to_canonical", lambda *a, **k: (moves, final))
    path = tmp_path / "imported.db"
    db = GameReplayDB(str(path))
    record = {"game_id": "g", "board_type": "square8", "num_players": 2, "winner": 1, "moves": []}
    assert importer.import_game(db, record, "test")
    db.close()
    return path, recorded


def test_only_every_20th_and_the_last_position_are_stored(imported):
    path, recorded = imported
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM game_history_entries").fetchone() == (0,)
        stored = [row[0] for row in conn.execute("SELECT move_number FROM game_state_snapshots ORDER BY move_number")]
    assert stored == [19, 39, 59, 79, 99, 119, 125]

    db = GameReplayDB(str(path))
    game = "gpu_square8_g"
    # Without a replay while storing, the phase of some moves would be a guess
    assert [move["phase"] for move in db.get_move_records(game)] == [move["phase"] for move in recorded["moves"]]
    assert stored_game_problem(path, game, db.get_initial_state(game), db.get_moves(game)) is None
    for number, (player, phase, status, *_) in enumerate(recorded["states"]):
        state = db.get_state_at_move(game, number)
        assert (state.current_player, state.current_phase.value, state.game_status.value) == (player, phase, status)
    db.close()


def test_the_training_export_needs_no_other_positions(imported, tmp_path, monkeypatch):
    """The same game stored with the position before and after every move gives the same training data."""
    from scripts.export_replay_dataset import main as export

    def no_manifest():
        raise RuntimeError("tests must not touch the real cluster manifest")

    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", no_manifest)
    small, _ = imported
    db, game = GameReplayDB(str(small)), "gpu_square8_g"
    full = tmp_path / "full.db"
    moves, meta = db.get_moves(game), db.get_game_metadata(game)
    GameReplayDB(str(full)).store_game(
        game_id=game, initial_state=db.get_initial_state(game), final_state=db.get_state_at_move(game, 125),
        moves=moves, metadata=json.loads(meta["metadata_json"]), store_history_entries=True,
    )
    db.close()

    files = []
    for path in (small, full):
        out = tmp_path / f"experimental_{path.stem}.npz"
        assert export([
            "--db", str(path), "--board-type", "square8", "--num-players", "2", "--output", str(out),
            "--board-aware-encoding", "--allow-noncanonical", "--no-strict", "--min-moves", "2", "--single-threaded",
        ]) == 0
        with safe_load_npz(out) as data:
            files.append({name: data[name].tolist() for name in data.files})
    first, second = files
    assert first.keys() == second.keys()
    # These two hold the time of the export
    assert {name for name in first if first[name] != second[name]} <= {"metadata", "data_checksums"}
    assert len(first["values"]) == 126
