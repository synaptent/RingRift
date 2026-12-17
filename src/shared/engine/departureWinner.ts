import type { GameState } from '../types/game';

/** Use the existing online timeout policy in both hosts. Multiplayer seat
 * priority is historical and is not the territory stalemate tiebreaker. */
export function winnerAfterDeparture(state: GameState, departing: number): number | undefined {
  return state.players.find((p) => p.playerNumber !== departing)?.playerNumber;
}
