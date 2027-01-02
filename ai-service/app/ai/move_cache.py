"""
Move generation caching for faster repeated lookups.

Caches valid moves using board contents and the current turn context.
Uses LRU eviction to bound memory usage, by the number of lists and by their size.
"""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

from app.ai.position_key import board_contents

if TYPE_CHECKING:
    from ..models import GameState, Move

# Maximum cache size (number of entries)
MOVE_CACHE_SIZE = int(os.getenv('RINGRIFT_MOVE_CACHE_SIZE', '1000'))

# Maximum estimated memory of all lists together. All games of a process share
# the cache. A list on a large board can take 2.5 MB, so 1000 of them took
# almost 1 GB. Searches nearly always reuse the list stored last.
MOVE_CACHE_BYTES = int(float(os.getenv('RINGRIFT_MOVE_CACHE_MB', '100')) * 2**20)

# Measured on all boards: a move with its positions, an occupied cell in the key, the rest.
MOVE_BYTES = 1900
CELL_BYTES = 200
LIST_BYTES = 10_000

# Enable/disable move caching
# Caches valid moves by board state hash to avoid redundant move generation.
# Low risk optimization - only caches move generation, not evaluation.
USE_MOVE_CACHE = os.getenv('RINGRIFT_USE_MOVE_CACHE', 'true').lower() == 'true'


def _move_type_str(move: object) -> str:
    raw = getattr(move, "type", None)
    if raw is None and isinstance(move, dict):
        raw = move.get("type")
    if raw is None:
        return ""
    if hasattr(raw, "value"):
        try:
            return str(raw.value)
        except (AttributeError, TypeError):
            pass
    return str(raw)


def _move_player_int(move: object) -> int | None:
    raw = getattr(move, "player", None)
    if raw is None and isinstance(move, dict):
        raw = move.get("player")
    if raw is None:
        return None
    try:
        return int(raw)
    except (ValueError, TypeError):
        return None


def _pos_key(pos: object) -> str:
    if pos is None:
        return ""
    if hasattr(pos, "to_key"):
        try:
            return str(pos.to_key())
        except (AttributeError, TypeError, ValueError):
            return ""
    if isinstance(pos, dict):
        try:
            x = pos.get("x", pos.get("col", 0))
            y = pos.get("y", pos.get("row", 0))
            z = pos.get("z")
            if z is None:
                return f"{int(x)},{int(y)}"
            return f"{int(x)},{int(y)},{int(z)}"
        except (KeyError, ValueError, TypeError):
            return ""
    try:
        return str(pos)
    except (TypeError, ValueError):
        return ""


def _estimated_bytes(key: tuple, moves: tuple[Move, ...]) -> int:
    cells = sum(len(part) for part in key[-1])  # board_contents()
    return LIST_BYTES + MOVE_BYTES * len(moves) + CELL_BYTES * cells


class MoveCache:
    """Bounded legal moves. Hash equality alone never establishes board equality."""

    def __init__(self, max_size: int = MOVE_CACHE_SIZE, max_bytes: int = MOVE_CACHE_BYTES):
        self.max_size = max_size
        self.max_bytes = max_bytes
        self._cache: OrderedDict[tuple, tuple[Move, ...]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _eligible(self, state: GameState, player: int) -> bool:
        # Decision phases and chain captures depend on transient obligations
        # in addition to the board. Recompute the (usually small) lists.
        return (
            USE_MOVE_CACHE
            and self.max_size > 0
            and self.max_bytes > 0
            and state.current_player == player
            and state.game_status == "active"
            and state.current_phase not in {"line_processing", "territory_processing", "chain_capture"}
            and state.chain_capture_state is None
        )

    def get(self, state: GameState, player: int) -> list[Move] | None:
        if not self._eligible(state, player):
            return None

        key = self._compute_key(state, player)
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                self._misses += 1
                return None
            self._cache.move_to_end(key)
            self._hits += 1
        # Callers may order or consume the returned choices during search.
        return list(cached)

    def put(self, state: GameState, player: int, moves: list[Move]):
        if not self._eligible(state, player) or not moves:
            return
        key = self._compute_key(state, player)
        with self._lock:
            replaced = self._cache.pop(key, None)
            if replaced is not None:
                self._bytes -= _estimated_bytes(key, replaced)
            stored = tuple(moves)
            self._cache[key] = stored
            self._bytes += _estimated_bytes(key, stored)
            while len(self._cache) > self.max_size or self._bytes > self.max_bytes:
                self._bytes -= _estimated_bytes(*self._cache.popitem(last=False))

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._bytes = 0
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._cache),
                "estimated_mb": self._bytes / 2**20,
                "hit_rate": self._hits / total if total else 0,
            }

    def _compute_key(self, state: GameState, player: int) -> tuple:
        """Include seat resources, rule switches, forced origin and action history."""
        history_len = len(state.move_history) if state.move_history else 0
        must_move_key = state.must_move_from_stack_key or ""

        board = state.board
        board_type = board.type.value if hasattr(board.type, "value") else str(board.type)
        board_size = getattr(board, "size", 0)

        # Player meta affects legal moves (e.g. rings_in_hand determines whether
        # PLACE_RING moves are legal). Encode a small, deterministic snapshot so
        # cached move lists cannot bleed between positions with identical board
        # structure but different per-player counters.
        players = state.players
        counts = tuple(
            (p.player_number, p.rings_in_hand, p.eliminated_rings, p.territory_spaces)
            for p in players
        )
        max_players = getattr(state, "max_players", None)
        if max_players is None:
            max_players = len(players) if players else 0

        phase_value = (
            state.current_phase.value
            if hasattr(state.current_phase, "value")
            else str(state.current_phase)
        )

        rules_options = state.rules_options or {}
        if rules_options:
            rules_str = json.dumps(
                rules_options,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
        else:
            rules_str = ""

        # Last-move signature: some phases derive their interactive move surface
        # from the immediately preceding move (e.g., territory follow-ups).
        last_move_sig = ""
        try:
            last_move = (state.move_history or [])[-1]
        except (IndexError, TypeError, AttributeError):
            last_move = None
        if last_move is not None:
            last_type = _move_type_str(last_move)
            last_player = _move_player_int(last_move) or 0
            last_from = getattr(last_move, "from_pos", None)
            if last_from is None and isinstance(last_move, dict):
                last_from = last_move.get("from") or last_move.get("from_pos")
            last_to = getattr(last_move, "to", None)
            if last_to is None and isinstance(last_move, dict):
                last_to = last_move.get("to")
            last_move_sig = (
                f"lm:{last_player}:{last_type}:{_pos_key(last_from)}->{_pos_key(last_to)}"
            )

        # swap_sides eligibility depends on move history composition (not just length).
        # Without encoding this, a cached move surface can leak swap_sides into a
        # position where Player 2 has already taken a non-swap move (or where swap
        # has already been applied), causing illegal move selection in self-play.
        swap_sig = ""
        try:
            swap_enabled = bool(rules_options.get("swapRuleEnabled", False))
        except (AttributeError, TypeError):
            swap_enabled = False

        if swap_enabled and player == 2 and len(players) == 2:
            has_p1_move = False
            has_p2_non_swap_move = False
            has_swap_move = False
            for mv in (state.move_history or []):
                mv_type = _move_type_str(mv)
                mv_player = _move_player_int(mv)
                if mv_type == "swap_sides":
                    has_swap_move = True
                if mv_player == 1:
                    has_p1_move = True
                elif mv_player == 2 and mv_type != "swap_sides":
                    has_p2_non_swap_move = True
                if has_swap_move and has_p2_non_swap_move and has_p1_move:
                    break
            swap_sig = (
                f"sw:{int(has_p1_move)}:{int(has_p2_non_swap_move)}:{int(has_swap_move)}"
            )

        return (
            board_type, board_size, max_players, counts, player, phase_value, history_len,
            must_move_key, rules_str, last_move_sig, swap_sig, state.turn_points, state.id, state.last_move_at,
            board_contents(board),
        )


_global_cache: MoveCache | None = None
_global_lock = threading.Lock()


def get_move_cache() -> MoveCache:
    """Get the global move cache."""
    global _global_cache
    cache = _global_cache
    if cache is None:
        with _global_lock:
            cache = _global_cache
            if cache is None:
                cache = MoveCache()
                _global_cache = cache
    return cache


def clear_move_cache():
    """Clear the global move cache."""
    with _global_lock:
        cache = _global_cache
    if cache is not None:
        cache.clear()


def get_cached_moves(state: GameState, player: int) -> list[Move] | None:
    """Get cached moves from global cache."""
    return get_move_cache().get(state, player)


def cache_moves(state: GameState, player: int, moves: list[Move]):
    """Store moves in global cache."""
    get_move_cache().put(state, player, moves)
