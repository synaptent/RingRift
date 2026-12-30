import { isDeparture } from '../../../shared/engine/departures';
import { scoreOfTurn, usesMultiplierScoring } from '../../../shared/engine/multiplierScoring';
import type { GameState } from '../../../shared/types/game';
import { recordedPoints } from '../../utils/boardScores';

function total(state: GameState, seat: number) {
  const index = state.players.findIndex((p) => p.playerNumber === seat && p.type === 'human');
  return recordedPoints(state)?.[index];
}

/** Explain the human's last gain when play returns, before they start a new turn. */
export function lastTurnScore(state: GameState, at: (step: number) => GameState | null) {
  const { currentPlayer: seat, moveHistory: moves } = state;
  const current = total(state, seat);
  if (
    !current ||
    state.players.length !== 2 ||
    state.gameStatus !== 'active' ||
    state.currentPhase !== 'ring_placement' ||
    !usesMultiplierScoring(state)
  )
    return null;

  // The reply can take away stacks. Count them on the board that earned the points.
  let end = moves.length;
  while (end) {
    const move = moves[end - 1];
    if (!move || move.type === 'swap_sides' || isDeparture(move.type)) return null;
    if (move.player === seat) break;
    end--;
  }
  if (!end || end === moves.length || moves[end - 1].type === 'forced_elimination') return null;

  const before = at(end - 1);
  const after = at(end);
  if (
    !before?.turnPoints ||
    !after ||
    before.moveHistory.length !== end - 1 ||
    after.moveHistory.length !== end ||
    before.currentPlayer !== seat ||
    after.currentPlayer === seat ||
    !usesMultiplierScoring(before) ||
    !usesMultiplierScoring(after)
  )
    return null;

  // The final action can itself cost rings. The preceding snapshot still has
  // the mover's starting count; the next one has already reset it for the AI.
  const was = total(before, seat);
  if (was === undefined || current <= was || total(after, seat) !== current) return null;
  const { rings, stacks, points } = scoreOfTurn({ ...after, turnPoints: before.turnPoints }, seat);
  if (points !== current - was) return null;

  const count = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
  return `Your last turn: ${count(rings, 'ring')} out × ${count(stacks, 'stack')} = ${count(points, 'point')}.`;
}
