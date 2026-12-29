import type { GameState } from '../../shared/types/game';

/** A finished or computer-only game has no human turn to interrupt. */
export function activeHumanGame(game: GameState | null | undefined): GameState | null {
  return game?.gameStatus === 'active' && game.players.some((p) => p.type === 'human')
    ? game
    : null;
}

/** Ignore ordinary computer replies, forced passes and clock ticks during a read. */
export function playedSince(before: GameState, now: GameState): boolean {
  // A live timeout can end the game without recording a move.
  if (before.gameStatus !== now.gameStatus) return true;
  const start = before.moveHistory.length;
  const last = before.moveHistory[start - 1];
  // Adding another ring edits the placement instead of appending a move.
  if (
    last?.type === 'place_ring' &&
    (last.placementCount ?? 1) !== (now.moveHistory[start - 1]?.placementCount ?? 1)
  )
    return true;

  let people = before.players.filter((p) => p.type === 'human').map((p) => p.playerNumber);
  for (const move of now.moveHistory.slice(start)) {
    if (people.includes(move.player) && !move.type.startsWith('no_')) return true;
    if (move.type === 'swap_sides') people = people.map((seat) => 3 - seat);
  }
  return false;
}
