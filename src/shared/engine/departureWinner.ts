import type { GameState } from '../types/game';
import { recordedDeparture } from './recordedDeparture';

/** Use the existing online timeout policy in both hosts. Multiplayer seat
 * priority is historical and is not the territory stalemate tiebreaker. */
export function winnerAfterDeparture(state: GameState, departing: number): number | undefined {
  const departed =
    state.rulesOptions?.departureProtocol === 'r185-v1'
      ? new Set(
          (state.moveHistory ?? [])
            .filter((m) => recordedDeparture(state, m.type))
            .map((m) => m.player)
        )
      : undefined;
  return state.players.find((p) => p.playerNumber !== departing && !departed?.has(p.playerNumber))
    ?.playerNumber;
}
