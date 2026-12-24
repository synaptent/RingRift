import { isPlayerEliminated } from '../../shared/engine';
import type { GameState } from '../../shared/types/game';

/**
 * A seat with no rings left (hand, controlled or buried) in a game of three or
 * four stays on the roster to watch. Its owner leaving must not end the game
 * for the players who are still in it.
 */
export function isBeatenSeat(state: GameState, playerNumber: number): boolean {
  return state.players.length > 2 && isPlayerEliminated(state, playerNumber);
}
