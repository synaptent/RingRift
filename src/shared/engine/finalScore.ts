import type { GameResult, GameState } from '../types/game';
import { countRingsInPlayForPlayer } from './core';

/** Host decisions do not change the board. Score the last legal position. */
export function scorePosition(state: GameState): GameResult['finalScore'] {
  const score: GameResult['finalScore'] = {
    ringsEliminated: {},
    territorySpaces: {},
    ringsRemaining: {},
  };
  for (const player of state.players) {
    const n = player.playerNumber;
    score.ringsEliminated[n] = player.eliminatedRings;
    score.territorySpaces[n] = player.territorySpaces;
    score.ringsRemaining[n] = countRingsInPlayForPlayer(state, n);
  }
  return score;
}

/** Compare JSON data by counter and exact seat set, independent of object prototype. */
export function matchesFinalScore(value: unknown, expected: GameResult['finalScore']): boolean {
  const record = (v: unknown): v is Record<string, unknown> =>
    typeof v === 'object' && v !== null && !Array.isArray(v);
  if (!record(value)) return false;
  return (['ringsEliminated', 'territorySpaces', 'ringsRemaining'] as const).every((key) => {
    if (!Object.prototype.hasOwnProperty.call(value, key)) return false;
    const actual = value[key];
    return (
      record(actual) &&
      Object.keys(actual).length === Object.keys(expected[key]).length &&
      Object.entries(expected[key]).every(
        ([seat, count]) =>
          Object.prototype.hasOwnProperty.call(actual, seat) &&
          actual[seat] === count &&
          Number.isSafeInteger(count) &&
          count >= 0
      )
    );
  });
}

/** Read only the three public counters. Empty historical score maps mean
 * unknown, whereas a partially recorded score is inconsistent. */
export function readFinalScore(
  value: unknown,
  numPlayers: number
): GameResult['finalScore'] | undefined {
  if (value == null) return;
  const fields = ['ringsEliminated', 'territorySpaces', 'ringsRemaining'] as const;
  const score: GameResult['finalScore'] = {
    ringsEliminated: {},
    territorySpaces: {},
    ringsRemaining: {},
  };
  if (
    typeof value !== 'object' ||
    Array.isArray(value) ||
    !Number.isInteger(numPlayers) ||
    numPlayers < 2 ||
    numPlayers > 4
  )
    throw new Error('Invalid replay score.');
  const source = value as Record<string, unknown>;
  if (
    fields.every((key) => {
      if (!Object.prototype.hasOwnProperty.call(source, key)) return false;
      const v = source[key];
      return v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length === 0;
    })
  )
    return;
  for (const key of fields) {
    if (!Object.prototype.hasOwnProperty.call(source, key))
      throw new Error('Invalid replay score.');
    const counters = source[key];
    if (
      !counters ||
      typeof counters !== 'object' ||
      Array.isArray(counters) ||
      Object.keys(counters).length !== numPlayers
    )
      throw new Error('Invalid replay score.');
    for (let seat = 1; seat <= numPlayers; seat++) {
      if (!Object.prototype.hasOwnProperty.call(counters, String(seat)))
        throw new Error('Invalid replay score.');
      const count = (counters as Record<number, unknown>)[seat];
      if (typeof count !== 'number' || !Number.isSafeInteger(count) || count < 0)
        throw new Error('Invalid replay score.');
      score[key][seat] = count;
    }
  }
  return score;
}
