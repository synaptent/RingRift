"""Use each game only once for training, even if its copies have different ids.

Two records are the same game if the starting position, the rule options and all moves are
equal. Ids, times, seeds, names, sources and search data are not compared. Of several
copies that pass the replay filter, the one with stored search probabilities for the most
moves is used. The choice doesn't depend on the order of the databases.

Everything here only reads. No game is changed or deleted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zlib
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from app.db.game_replay import GameReplayDB
    from app.models import BoardType, GameState, Move

logger = logging.getLogger(__name__)

# Reasons for leaving a record out although its game may be used, counted under these names
SAME_ID = "same_id"  # Another copy with this id is used
OTHER_ID = "other_id"  # The game is used under another id
DAMAGED = "damaged"  # Fails the replay filter, but its game is used from another record
EQUALS_EVALUATION = "equals_evaluation"  # The same game as one that is kept out of training
IN_FILE = "in_file"  # The file that gets more rows already has the game

# Two names for one decision. Line moves are not here: process_line and choose_line_option
# can collapse different markers.
_SAME_NAME = {
    "choose_line_reward": "choose_line_option",
    "process_territory_region": "choose_territory_option",
    "skip_placement": "no_placement_action",
    "skip_recovery": "no_movement_action",
}


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def _move_text(move: Move, *, explicit_marker: bool = False, shifted_fields: bool = False) -> str:
    """The decision without details that change nothing, such as a square on a move that only passes."""
    from app.ai.mcts_tree import policy_move_key

    recorded = move.type.value
    name = _SAME_NAME.get(recorded, recorded)
    if name.startswith(("no_", "skip_")):
        return f"{move.player}:{name}"
    if name == "place_ring":
        target = move.to.to_key() if move.to else None
        return f"{move.player}:{name}:{target}:{move.placement_count or 1}"
    key = policy_move_key(move, shifted_fields=shifted_fields)
    # When checking an existing file a new marker must not look like the
    # old ambiguous name shared by all three choices.
    if explicit_marker and getattr(move, "leaves", None) is None and name in (
        "move_stack", "overtaking_capture", "continue_capture_segment"
    ):
        key += ":marker"
    return f"{move.player}:{name}{key[len(recorded):]}"


def game_key(initial_state: GameState, moves: list[Move], keys_in_file: set[str] | None = None) -> str:
    """The same text for two records of the same game, and only for them.

    Left out of the start are fields that a new game doesn't use yet, such as the count of
    last-player-standing rounds, and the territory thresholds, which older records lack.
    """
    from app.training.replay_filter import _pieces

    options = {name: value for name, value in (initial_state.rules_options or {}).items() if value not in (None, False)}
    start = [
        initial_state.board.type.value,
        _pieces(initial_state),
        [player.territory_spaces for player in initial_state.players],
        initial_state.current_player,
        initial_state.current_phase.value,
        initial_state.victory_threshold,
        initial_state.lps_rounds_required,
        options,
    ]
    either = options.get("leaveRing") == "either"
    key = _digest([*start, [_move_text(move, explicit_marker=either) for move in moves]])
    if keys_in_file and key not in keys_in_file:
        # Only append needs to recognize files written with shifted policy
        # fields. Never write that layout or use it to group new records.
        shifted = _digest([*start, [_move_text(move, shifted_fields=True) for move in moves]])
        if shifted in keys_in_file:
            return shifted
    return key


@dataclass(frozen=True)
class Copy:
    """One record of a game."""

    db_path: str
    game_id: str
    probabilities: int = 0  # Moves with stored search probabilities
    content: str = ""  # Decides between equally full copies with the same id

    @property
    def rank(self) -> tuple:
        """The best copy comes first."""
        return -self.probabilities, self.game_id, self.content, self.db_path


def make_copy(db_path: str | Path, meta: Mapping[str, Any], probabilities: Mapping[int, Any] | None = None) -> Copy:
    probabilities = probabilities or {}
    return Copy(
        str(db_path),
        str(meta["game_id"]),
        sum(1 for policy in probabilities.values() if policy),
        _digest([dict(meta), sorted(probabilities.items())]),
    )


class Tally:
    """Counts what an export leaves out: games under games, and more records of a used game under copies."""

    def __init__(self) -> None:
        self.games_used = 0  # Games that passed, each once
        self._failed: list[tuple[str, str]] = []
        self._used: set[str] = set()
        self._copies: Counter[str] = Counter()

    def failed(self, game_ids: Iterable[str], problem: str) -> None:
        self._failed.extend((game_id, problem) for game_id in game_ids)

    def used(self, copies: list[Copy], chosen: Copy) -> None:
        self.games_used += 1
        self._used.update(copy.game_id for copy in copies)
        others = list(copies)
        others.remove(chosen)
        self._copies.update(SAME_ID if copy.game_id == chosen.game_id else OTHER_ID for copy in others)

    def left_out(self, copies: list[Copy], reason: str) -> None:
        self._copies[reason] += len(copies)

    @property
    def games(self) -> Counter[str]:
        """Games without a copy that is used, by id. Several problems: the first in the alphabet counts."""
        problems: dict[str, str] = {}
        for game_id, problem in self._failed:
            if game_id not in self._used:
                problems[game_id] = min(problem, problems.get(game_id, problem))
        return Counter(problems.values())

    @property
    def copies(self) -> Counter[str]:
        damaged = Counter(DAMAGED for game_id, _ in self._failed if game_id in self._used)
        return self._copies + damaged


def evaluation_keys(
    db_paths: Iterable[str | Path],
    reserved: set[str],
    board_type: BoardType,
    num_players: int,
    keys_in_file: set[str] | None = None,
    *,
    readers: Mapping[str, GameReplayDB] | None = None,
) -> set[str]:
    """The keys of all games in these databases whose ids are kept out of training.

    An evaluation game that is in none of the databases can't be compared. Neither can one
    whose record isn't complete: the log says how many of those there are.
    """
    from app.db import GameReplayDB
    from app.training.replay_filter import with_right_board_size
    from app.training.training_exclusions import is_sqlite
    from app.utils.sqlite_utils import open_readonly_sqlite

    keys: set[str] = set()
    incomplete = 0
    for db_path in dict.fromkeys(map(str, db_paths)) if reserved else ():
        if not is_sqlite(db_path):
            continue  # The reader decides how other inputs are handled
        with closing(open_readonly_sqlite(db_path)) as conn:
            rows = conn.execute(
                "SELECT game_id FROM games WHERE board_type = ? AND num_players = ?", (board_type.value, num_players)
            )
            game_ids = [row[0] for row in rows if str(row[0]) in reserved]
        if not game_ids:
            continue
        reader = nullcontext(readers[db_path]) if readers is not None else GameReplayDB(db_path)
        with reader as db:
            for game_id in game_ids:
                try:
                    start, moves = db.get_initial_state(game_id), db.get_moves(game_id)
                    if (
                        start is None
                        or not moves
                        or len(moves) != (db.get_game_metadata(game_id) or {}).get("total_moves", len(moves))
                    ):
                        incomplete += 1
                    if start is not None and moves:
                        keys.add(game_key(with_right_board_size(start), moves, keys_in_file))
                except (ValueError, TypeError, KeyError, OSError, EOFError, zlib.error):
                    incomplete += 1
    if incomplete:
        logger.warning(
            "%d evaluation games can't be read completely. A training game equal to one of them isn't noticed.", incomplete
        )
    return keys
