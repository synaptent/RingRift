import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import { isDeparture } from '../../shared/engine/departures';
import type { GameState } from '../../shared/types/game';

type ScoreState = Pick<GameState, 'players' | 'turnPoints'>;

export function recordedPoints(state: ScoreState) {
  const scores = state.turnPoints?.points;
  if (!Array.isArray(scores) || scores.length !== state.players.length) return undefined;
  for (const total of scores) {
    if (!Number.isSafeInteger(total) || total < 0) return undefined;
  }
  return scores;
}

// Departures before the first turn neither score nor initialize turnPoints.
// On an animation frame the roster can be newer than the score, so look
// up every total in the seat order of the board that recorded it.
export function boardPoints(state: GameState, players = state.players) {
  if (!usesMultiplierScoring(state)) return undefined;
  if (
    state.turnPoints === undefined &&
    state.moveHistory?.every((move) => isDeparture(move.type)) &&
    (!state.history?.length || state.history.every((entry) => isDeparture(entry.action.type))) &&
    !state.totalRingsEliminated &&
    state.players.every((p) => !p.eliminatedRings)
  ) {
    return players.map(() => 0);
  }
  const scores = recordedPoints(state);
  if (!scores || players === state.players) return scores;
  const ordered: number[] = [];
  for (const player of players) {
    const seat = state.players.findIndex((p) => p.playerNumber === player.playerNumber);
    if (seat < 0) return undefined;
    ordered.push(scores[seat]);
  }
  return ordered;
}
