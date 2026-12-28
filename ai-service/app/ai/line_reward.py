"""Which reward the computer takes for a line that is longer than needed."""
from __future__ import annotations

from app.models import GameState
from app.rules.multiplier_scoring import points_now, points_target, uses_multiplier_scoring


def line_reward_prefers_elimination(
    game_state: GameState | None,
    player_number: int,
) -> bool:
    """Option 1 eliminates one of the player's rings, credited to the player
    toward ring victory. Take it when that elimination wins the game or the
    player already leads in eliminated rings (points with multiplier scoring);
    otherwise keep the rings (Option 2). Without a game state there is nothing to judge by."""
    if game_state is None:
        return False
    me = next(
        (p for p in game_state.players if p.player_number == player_number),
        None,
    )
    if me is None:
        return False
    if uses_multiplier_scoring(game_state):
        points = {p.player_number: points_now(game_state, p.player_number) for p in game_state.players}
        mine = points.pop(player_number)
        stacks = sum(s.controlling_player == player_number for s in game_state.board.stacks.values())
        return mine + stacks >= points_target(game_state) or mine > max(points.values(), default=mine)
    threshold = getattr(game_state, "victory_threshold", None)
    if threshold and me.eliminated_rings + 1 >= threshold:
        return True
    others = [
        p.eliminated_rings
        for p in game_state.players
        if p.player_number != player_number
    ]
    return bool(others) and me.eliminated_rings > max(others)
