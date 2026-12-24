import type { GameState } from '../types/game';
import { departedSeats } from './departures';

/** Use the existing online timeout policy in both hosts. Multiplayer seat
 * priority is historical and is not the territory stalemate tiebreaker. */
export function winnerAfterDeparture(state: GameState, departing: number): number | undefined {
  const left = departedSeats(state);
  return state.players.find((p) => p.playerNumber !== departing && !left.includes(p.playerNumber))
    ?.playerNumber;
}
