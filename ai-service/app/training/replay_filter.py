"""Decide whether a stored game may be used for training.

A game is used only if it replays completely under today's rules and ends as
recorded. Otherwise the whole game is left out: its positions, moves or winner may
come from older rules, or from a record that lost some of its moves.

The check only reads. It never changes or deletes a game.
"""

from __future__ import annotations

import json
import sqlite3
import zlib
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from app.db.game_replay import GameReplayDB
    from app.models import GameState, Move
    from app.training.equal_games import Copy, Tally

# Written into every training file. Raise it when a change of the check, or of the
# rules, could make it decide differently, so that cached exports are made again.
# Since 2, a file has each game only once (equal_games.py).
# Since 3, a game also fails if a move number is there twice while another is missing.
REPLAY_FILTER_VERSION = 3

# Reasons for leaving a game out, counted under these names
INCOMPLETE = "incomplete"  # Fewer or more moves than total_moves says, or a gap in the numbers
UNREADABLE_MOVES = "unreadable_moves"
PLAYER_LEFT = "player_left"  # Games in which a player resigned or ran out of time
OTHER_PLAYER = "other_player"  # A move by a player whose turn it isn't
ILLEGAL_MOVE = "illegal_move"
OTHER_POSITION = "other_position"  # A saved position has other rings, markers or territory
UNREADABLE_POSITION = "unreadable_position"
OVER_EARLIER = "over_earlier"  # Moves follow after the game is over
NOT_OVER = "not_over"
OTHER_WINNER = "other_winner"

# Names for one kind of decision. A record may use either, if it leads to the same position.
_SAME_DECISION = {
    "choose_line_option": "process_line",
    "choose_line_reward": "process_line",
    "choose_territory_option": "process_territory_region",
    # Older records of a turn without a possible placement or slide (RR-CANON-R075)
    "skip_placement": "no_placement_action",
    "skip_recovery": "no_movement_action",
}


def _pieces(state: GameState) -> tuple:
    """Board and rings. Leaves out the territory count, which older versions often saved wrong."""
    board = state.board
    return (
        {key: tuple(stack.rings) for key, stack in board.stacks.items()},
        {key: marker.player for key, marker in board.markers.items()},
        dict(board.collapsed_spaces),
        [(player.rings_in_hand, player.eliminated_rings) for player in state.players],
    )


def _same_position(one: GameState, other: GameState) -> bool:
    return (one.game_status, one.winner, one.current_player, one.current_phase, _pieces(one)) == (
        other.game_status, other.winner, other.current_player, other.current_phase, _pieces(other)
    )


def _play(state: GameState, move: Move) -> GameState:
    from app.game_engine import GameEngine

    return GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)


def _is_legal(state: GameState, move: Move, after: GameState) -> bool:
    """Whether the rules offer this move, or one of another name that does exactly the same."""
    from app.ai.mcts_tree import policy_move_key
    from app.training.search_policy import policy_moves

    legal = policy_moves(state)
    key = policy_move_key(move)
    if any(policy_move_key(candidate) == key for candidate in legal):
        return True

    # Records differ in details that change nothing: another name, a from on a placement,
    # or a square on a move that only passes. The position afterwards decides.
    def kind(candidate: Move) -> str:
        name = candidate.type.value
        return _SAME_DECISION.get(name, name)

    alike = [candidate for candidate in legal if kind(candidate) == kind(move)]
    alike.sort(key=lambda candidate: candidate.to != move.to)  # The likely ones first, as playing takes time
    return any(_same_position(_play(state, candidate), after) for candidate in alike)


def replay_problem(
    initial_state: GameState,
    moves: list[Move],
    winner: int | None,
    saved_positions: Mapping[int, GameState] | None = None,
) -> str | None:
    """Replay a game under today's rules. Return the first problem, or None.

    saved_positions maps the index of a move to the position saved after it.
    """
    final = replay_to_end(initial_state, moves, saved_positions)
    if isinstance(final, str):
        return final
    return None if (final.winner or 0) == (winner or 0) else OTHER_WINNER


def replay_to_end(
    initial_state: GameState,
    moves: list[Move],
    saved_positions: Mapping[int, GameState] | None = None,
) -> GameState | str:
    """Return the checked terminal position or the first replay problem, before comparing winners."""
    from app.models import GameStatus
    from app.rules.recorded_departure import TYPES as DEPARTURES

    state = initial_state
    for index, move in enumerate(moves):
        if state.game_status != GameStatus.ACTIVE:
            return OVER_EARLIER
        if move.type in DEPARTURES:
            return PLAYER_LEFT
        if move.player != state.current_player:
            return OTHER_PLAYER
        try:
            after = _play(state, move)
            legal = _is_legal(state, move, after)
        except (ValueError, RuntimeError, TypeError, KeyError, AttributeError, IndexError):
            return ILLEGAL_MOVE
        if not legal:
            return ILLEGAL_MOVE
        state = after
        saved = saved_positions.get(index) if saved_positions else None
        if saved is not None and _pieces(saved) != _pieces(state):
            return OTHER_POSITION
    if state.game_status != GameStatus.COMPLETED:
        return NOT_OVER
    return state


def with_right_board_size(state: GameState) -> GameState:
    """Correct a wrong board.size, common in older records. Hex boards have the bounding box size, not the radius.

    Do this before the check, as a game with a wrong size doesn't replay.
    """
    size = {"hex8": 9, "hexagonal": 25, "square8": 8, "square19": 19}[state.board.type.value]
    if state.board.size == size:
        return state
    return state.model_copy(update={"board": state.board.model_copy(update={"size": size})})


def stored_game_problem(
    db_path: str | Path, game_id: str, initial_state: GameState, moves: list[Move]
) -> str | None:
    """Check a game that was read from a GameReplayDB. Return the first problem, or None.

    Reads the rest of the record (count, move numbers, winner and saved positions) from
    the database itself. A database that can't be read raises sqlite3.Error.
    """
    # as_uri() quotes the path. mode=ro neither creates nor changes a file.
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    try:
        return game_problem(conn, game_id, initial_state, moves)
    finally:
        conn.close()


def game_problem(
    conn: sqlite3.Connection, game_id: str, initial_state: GameState, moves: list[Move]
) -> str | None:
    """Do the same as stored_game_problem over an open connection, which is only read."""
    from app.db.replay_serialization import _decompress_json, _deserialize_state

    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    tables = {row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    def rows(table: str) -> list[sqlite3.Row]:
        if table not in tables:
            return []
        return cursor.execute(f"SELECT * FROM {table} WHERE game_id = ? ORDER BY move_number", (game_id,)).fetchall()

    game = cursor.execute("SELECT total_moves, winner FROM games WHERE game_id = ?", (game_id,)).fetchone()
    # Games whose moves are in games.moves have no numbers
    numbers = [row["move_number"] for row in rows("game_moves")] or list(range(len(moves)))
    if not game or not moves or not game["total_moves"] == len(moves) == len(numbers):
        return INCOMPLETE
    if any(type(number) is not int for number in numbers) or numbers != list(
        range(numbers[0], numbers[0] + len(numbers))
    ):
        return INCOMPLETE

    saved_positions = {}
    for row in rows("game_state_snapshots"):
        move_number = row["move_number"]
        if type(move_number) is not int:
            return UNREADABLE_POSITION
        index = move_number - numbers[0]
        try:
            # Databases of earlier versions don't have the column compressed
            compressed = "compressed" in row.keys() and row["compressed"]  # noqa: SIM118
            saved_positions[index] = _deserialize_state(
                _decompress_json(row["state_json"]) if compressed else row["state_json"]
            )
        except (ValueError, OSError, EOFError, zlib.error, TypeError):
            return UNREADABLE_POSITION
    return replay_problem(initial_state, moves, game["winner"], saved_positions)


def first_good_copy(
    copies: list[Copy], loaded: Copy, initial_state: GameState, moves: list[Move],
    *, readers: Mapping[str, GameReplayDB] | None = None,
) -> tuple[str | None, Copy, GameState, list[Move]]:
    """Find the first of the copies that passes. The position and moves of one, loaded, are already read.

    Returns None, the copy, its position and its moves. If none passes, returns the problem of the first.
    """
    from app.db.game_replay import GameReplayDB

    first_problem = None
    for copy in copies:
        start, copy_moves = initial_state, moves
        if copy != loaded:
            reader = nullcontext(readers[copy.db_path]) if readers is not None else GameReplayDB(copy.db_path)
            with reader as db:
                try:
                    start = db.get_initial_state(copy.game_id)
                except (ValueError, TypeError, KeyError, OSError, EOFError, zlib.error):
                    first_problem = first_problem or UNREADABLE_POSITION
                    continue
                if start is None:
                    first_problem = first_problem or UNREADABLE_POSITION
                    continue
                try:
                    copy_moves = db.get_moves(copy.game_id)
                except (ValueError, TypeError, KeyError, OSError, EOFError, zlib.error):
                    first_problem = first_problem or UNREADABLE_MOVES
                    continue
            start = with_right_board_size(start)
        problem = stored_game_problem(copy.db_path, copy.game_id, start, copy_moves)
        if problem is None:
            return None, copy, start, copy_moves
        first_problem = first_problem or problem
    return first_problem, copies[0], initial_state, moves


def filter_marks(left_out: Mapping[str, int], copies: Mapping[str, int]) -> dict[str, Any]:
    """The arrays that tell in a training file which check its games passed, and what it left out."""
    import numpy as np

    return {
        "replay_filter_version": np.asarray(REPLAY_FILTER_VERSION),
        "games_left_out": np.asarray(json.dumps(dict(sorted(left_out.items())))),
        "copies_left_out": np.asarray(json.dumps(dict(sorted(copies.items())))),
    }


def add_left_out(first: str, second: str) -> str:
    """Add up two games_left_out or copies_left_out texts, for a file that gets more rows."""
    return json.dumps(dict(sorted((Counter(json.loads(first)) + Counter(json.loads(second))).items())))


def unreadable_report(db_path: str | Path, unreadable: Mapping[str, str], tally: Tally | None = None) -> str:
    """Report one reason per omitted game, before the replay filter sees it."""
    from app.db.replay_batch_queries import UnreadableOpeningReason

    openings, moves = [], []
    for game_id, reason in unreadable.items():
        if isinstance(reason, UnreadableOpeningReason):
            openings.append(game_id)
        else:
            moves.append(game_id)

    messages = []
    for ids, problem in ((openings, UNREADABLE_POSITION), (moves, UNREADABLE_MOVES)):
        if not ids:
            continue
        if tally is not None:
            # Copy.game_id is text even in an archive with integer IDs.
            tally.failed(map(str, ids), problem)
        if problem == UNREADABLE_MOVES:
            summary = f"{len(ids)} games have moves that can't be read"
        elif len(ids) == 1:
            summary = "1 game has an initial state that can't be read"
        else:
            summary = f"{len(ids)} games have initial states that can't be read"
        messages.append(f"{summary}, such as {ids[0]}: {unreadable[ids[0]]}")
    return f"{db_path}: " + ". ".join(messages)


def left_out_report(left_out: Mapping[str, int], checked: int, copies: Mapping[str, int]) -> str:
    """One line for the log."""

    def reasons(counts: Mapping[str, int]) -> str:
        text = ", ".join(f"{reason} {count}" for reason, count in Counter(counts).most_common())
        return f" ({text})" if text else ""

    return (
        f"Replay filter: left out {sum(left_out.values())} of {checked} games{reasons(left_out)}. "
        f"Each game once: left out {sum(copies.values())} copies{reasons(copies)}"
    )
