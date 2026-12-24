/** Who has left a game (RR-CANON-R185). Python twin: ai-service/app/rules/recorded_departure.py. */
import type { GameState, Move, RulesOptions } from '../types/game';

type DepartureState = Pick<GameState, 'players' | 'rulesOptions'>;

/** Resigning, running out of time or being removed. */
export function isDeparture(type: Move['type']): boolean {
  return type === 'resign' || type === 'timeout';
}

/**
 * The others play on when a player leaves. Hosts store the protocol with every
 * new game of three or four, so older games keep the ending they were given.
 */
export function playsOnAfterDeparture(state: DepartureState): boolean {
  return state.rulesOptions?.departureProtocol === 'play-on-v1' && state.players.length > 2;
}

/** Stored with every new game, so that a game keeps the ending it was started with. */
export function departureRulesForNewGame(
  playerCount: number
): Pick<RulesOptions, 'departureProtocol'> {
  return playerCount > 2 ? { departureProtocol: 'play-on-v1' } : {};
}

/** Departures are applied as recorded moves in this game: play-on, or the private r185-v1 study. */
export function recordsDepartures(state: DepartureState): boolean {
  return state.rulesOptions?.departureProtocol === 'r185-v1' || playsOnAfterDeparture(state);
}

/** How this seat left the game, if it did and the others play on. */
export function departureOf(
  state: DepartureState & Pick<GameState, 'moveHistory'>,
  seat: number
): 'resign' | 'timeout' | undefined {
  if (!recordsDepartures(state)) return undefined;
  const move = (state.moveHistory ?? []).find((m) => m.player === seat && isDeparture(m.type));
  return move && (move.type === 'timeout' ? 'timeout' : 'resign');
}

/** Seats that left, in the order they left. Always empty in games that end at a departure. */
export function departedSeats(state: DepartureState & Pick<GameState, 'moveHistory'>): number[] {
  if (!recordsDepartures(state)) return [];
  return (state.moveHistory ?? []).filter((m) => isDeparture(m.type)).map((m) => m.player);
}
