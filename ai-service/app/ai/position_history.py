"""Earlier positions for the network's input during play.

The training export gives a network the position now plus the three before it,
newest first (``export_core.encode_state_with_history``). In play every search
gave it the position now and three blank frames, or on hex boards in MCTS three
copies of the position now, so most networks played on input they had not been
trained on.

``AIConfig.network_history`` chooses what fills those frames:

- ``None``: what each player did before (the default; nothing changes);
- ``"blank"`` / ``"copies"``: that filling in every player;
- ``"real"``: the positions before this one, as in training. For a position
  inside a search these are the game's last positions, then the ones on the
  search path that leads to it.

``NETWORK_HISTORY`` sets the choice per network, for example
``{"square8_3p": "real"}``. It is empty: no network has been switched.

With ``"real"`` the same board reached by two paths can have two different
inputs, so ``search_key`` adds the earlier frames to a search table's key.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from .turn_budget import check_search_cancelled

logger = logging.getLogger(__name__)

NETWORK_HISTORY: dict[str, str] = {}

# Frames kept for one player's search. Past this they are dropped and made
# again when needed.
MAX_FRAME_BYTES = 96 * 1024 * 1024


def history_mode(config: Any, board_type: Any, num_players: int) -> str | None:
    """The filling for this network: the player's own setting, else the table."""
    chosen = getattr(config, "network_history", None)
    if chosen is None:
        board = getattr(board_type, "value", board_type)
        chosen = NETWORK_HISTORY.get(f"{board}_{num_players}p")
    return chosen


def fill(frame: np.ndarray, length: int, mode: str) -> list[np.ndarray]:
    """``length`` earlier frames that need no history."""
    return [frame if mode == "copies" else np.zeros_like(frame)] * length


# A move still gets this much of its time when rebuilding took nearly all of it.
MIN_SEARCH_SECONDS = 0.05


def begin_search(network: Any, state: Any) -> float:
    """Tell a network that can use it where this search starts.

    Returns the seconds spent on finding the positions before it: 0.0 unless
    the network is given real earlier positions.
    """
    begin = getattr(network, "begin_search", None)
    spent = begin(state) if callable(begin) else None
    return spent if isinstance(spent, float) else 0.0


def time_left(limit: float, spent: float) -> float:
    """A search's seconds after ``spent`` of them went on the earlier positions."""
    return max(min(limit, MIN_SEARCH_SECONDS), limit - spent) if spent else limit


def earlier_frames(network: Any, state: Any, frame: np.ndarray) -> list[np.ndarray] | None:
    """The network's choice of earlier frames, newest first; None keeps the caller's own."""
    choose = getattr(network, "earlier_frames", None)
    return choose(state, frame) if callable(choose) else None


def search_key(network: Any, state: Any, key: int) -> int:
    """``key``, told apart by the earlier frames when the network is given them."""
    signature = getattr(network, "history_signature", None)
    mark = signature(state) if callable(signature) else None
    return key if mark is None else hash((key, mark))


def _move_key(move: Any) -> str:
    """Everything that makes a move do what it does, without id and clock."""
    data = move.model_dump()
    for name in ("id", "timestamp", "think_time", "move_number"):
        data.pop(name, None)
    return repr(sorted(data.items()))


class _Node:
    """One position on a path from the search root."""

    __slots__ = ("children", "frame", "mark", "state")

    def __init__(self, state: Any = None) -> None:
        self.children: dict[Any, _Node] = {}
        self.frame: np.ndarray | None = None
        self.mark: int | None = None
        self.state = state


class PositionHistory:
    """Frames of the positions before any position in the current search.

    A state carries the game's move list, so its earlier positions are the ones
    after each shorter list. Those on a search path were nearly always given to
    the network already and only have to be looked up; the rest are replayed.
    """

    def __init__(self, encode: Callable[[Any], tuple[np.ndarray, np.ndarray]], length: int) -> None:
        self._encode = encode
        self.length = length
        self._lock = threading.RLock()
        self._game: str | None = None
        self._moves: list[Any] = []  # up to the search root
        self._before: list[tuple[np.ndarray, int]] = []  # before the root, oldest first
        self._root = _Node()
        self._bytes = 0
        self._keys: dict[int, tuple[Any, Any]] = {}
        self.stats = {"looked_up": 0, "replayed": 0, "roots": 0, "failed_replays": 0}

    # -- the search root -------------------------------------------------

    def begin(self, state: Any) -> None:
        """Make ``state`` the search root and find the positions before it."""
        with self._lock:
            moves = state.move_history
            if self._is_root(state, moves):
                return
            earlier = self._replay(state) if moves else []
            self._game, self._moves = state.id, list(moves)
            self._before = [(f, hash(f.tobytes())) for f in earlier]
            self._clear(state)
            self.stats["roots"] += 1

    def _is_root(self, state: Any, moves: list[Any]) -> bool:
        root = self._root.state
        # The position is compared too: games from set-up positions can share an id and an empty move list.
        return root is not None and (
            state is root
            or (
                state.id == self._game
                and moves == self._moves
                and state.zobrist_hash is not None
                and state.zobrist_hash == root.zobrist_hash
            )
        )

    def _clear(self, root_state: Any) -> None:
        self._root = _Node(root_state)
        self._bytes = 0
        self._keys.clear()

    def _replay(self, state: Any) -> list[np.ndarray]:
        """Frames of the last ``length`` positions before ``state``, oldest first.

        Empty when replaying the move list does not lead to ``state``, for
        example in a game that began from a set-up position. The network then
        gets blanks, as at the start of a game.
        """
        from ..game_engine import GameEngine

        moves = state.move_history
        first = max(0, len(moves) - self.length)
        target = self._encode(state)
        for trace_mode in (True, False):
            check_search_cancelled()
            try:
                current = self._start(state)
                frames = []
                for i, move in enumerate(moves):
                    check_search_cancelled()
                    if i >= first:
                        frames.append(self._encode(current)[0])
                    current = GameEngine.apply_move(current, move, trace_mode=trace_mode)
                got = self._encode(current)
                if all(np.array_equal(a, b) for a, b in zip(got, target, strict=True)):
                    return frames
            except TimeoutError:
                raise
            except Exception:  # noqa: BLE001 - a move that cannot be replayed
                logger.debug("replay for earlier positions failed", exc_info=True)
        self.stats["failed_replays"] += 1
        logger.warning("Earlier positions of game %s cannot be replayed; the network gets blanks", state.id)
        return []

    @staticmethod
    def _start(state: Any) -> Any:
        from ..training.initial_state import create_initial_state

        start = create_initial_state(
            state.board_type,
            len(state.players),
            lps_rounds_required=state.lps_rounds_required,
            rings_per_player_override=(state.rules_options or {}).get("ringsPerPlayer"),
        )
        # Values that differ from a standard game; the final check catches the rest.
        return start.model_copy(update={
            "id": state.id,
            "rules_options": state.rules_options,
            "victory_threshold": state.victory_threshold,
            "territory_victory_threshold": state.territory_victory_threshold,
            "territory_victory_minimum": state.territory_victory_minimum,
            "total_rings_in_play": state.total_rings_in_play,
        })

    # -- positions in the search -----------------------------------------

    def _key(self, move: Any) -> Any:
        known = self._keys.get(id(move))
        if known is None:
            known = self._keys[id(move)] = (move, _move_key(move))
        return known[1]

    def _path(self, state: Any) -> tuple[list[_Node], list[Any]]:
        """Nodes from the root to ``state`` and the moves between them."""
        moves = state._move_history if hasattr(state, "_move_history") else state.move_history
        n = len(self._moves)
        game = state._id if hasattr(state, "_move_history") else state.id
        if self._root.state is None or game != self._game or moves[:n] != self._moves:
            self.begin(state.to_immutable() if hasattr(state, "to_immutable") else state)
            n = len(self._moves)
        steps = moves[n:]
        nodes = [self._root]
        for move in steps:
            children = nodes[-1].children
            key = self._key(move)
            node = children.get(key)
            if node is None:
                node = children[key] = _Node()
            nodes.append(node)
        return nodes, steps

    def _set_frame(self, node: _Node, frame: np.ndarray) -> None:
        if node.frame is None:
            node.frame = frame
            node.mark = hash(frame.tobytes())
            self._bytes += frame.nbytes

    def _frame(self, nodes: list[_Node], steps: list[Any], i: int) -> _Node:
        """``nodes[i]`` with its frame, replaying from the nearest kept position."""
        node = nodes[i]
        if node.frame is not None:
            self.stats["looked_up"] += 1
            return node
        from ..game_engine import GameEngine

        j = i
        while nodes[j].state is None:
            j -= 1
        for k in range(j, i):
            check_search_cancelled()
            nodes[k + 1].state = GameEngine.apply_move(nodes[k].state, steps[k])
        self._set_frame(node, self._encode(node.state)[0])
        self.stats["replayed"] += i - j
        return node

    def _earlier(self, state: Any) -> tuple[list[_Node], list[tuple[np.ndarray, int]]]:
        """The path, and (frame, mark) of the earlier positions, newest first."""
        if self._bytes > MAX_FRAME_BYTES:
            self._clear(self._root.state)
        nodes, steps = self._path(state)
        found = []
        for i in range(len(nodes) - 2, -1, -1):
            if len(found) == self.length:
                break
            node = self._frame(nodes, steps, i)
            found.append((node.frame, node.mark))
        found += self._before[::-1][: self.length - len(found)]
        return nodes, found

    def frames(self, state: Any, frame: np.ndarray) -> list[np.ndarray]:
        """The earlier frames for ``state``, newest first; ``frame`` is its own."""
        with self._lock:
            nodes, found = self._earlier(state)
            self._set_frame(nodes[-1], frame)
            out = [f for f, _ in found]
            return out + [np.zeros_like(frame)] * (self.length - len(out))

    def signature(self, state: Any) -> tuple:
        with self._lock:
            return tuple(mark for _, mark in self._earlier(state)[1])
