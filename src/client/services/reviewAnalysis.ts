import { z } from 'zod';
import type { Move } from '../../shared/types/game';
import { isStandardOpening, serializeMoveToken } from '../../shared/engine/gameNotation';
import { getValidMoves } from '../../shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../shared/engine/serviceMove';
import { readStoredMove } from '../../shared/replay/storedMove';
import type { GameReview } from './gameReview';

const value = z.number().min(-1).max(1);
const trace = z.object({
  board: z.enum(['square8', 'hex8']),
  rules: z.literal('classic-2p-no-swap'),
  moves: z.array(z.unknown()).min(1).max(512),
  values: z.array(z.tuple([value, value])).max(513),
  drops: z.array(
    z.object({
      step: z.number().int().positive(),
      player: z.union([z.literal(1), z.literal(2)]),
      drop: z.number().positive().max(2),
      preferred: z.unknown(),
    })
  ).max(3),
});

export function canReadAnalysis(review: GameReview) {
  const first = review.stateAt?.(0);
  const last = review.stateAt?.(review.moves.length);
  return !!(
    first && last && review.moves.length && review.moves.length <= 512 &&
    !review.clockEnding && !review.resignationWinner &&
    (last.gameStatus === 'completed' || last.gameStatus === 'finished') &&
    (last.winner === 1 || last.winner === 2) &&
    (first.boardType === 'square8' || first.boardType === 'hex8') &&
    first.players.length === 2 && first.boardType === last.boardType && isStandardOpening(first) &&
    (first.lpsRoundsRequired ?? 3) === 3 &&
    [first, last].every((s) =>
      Object.entries(s.rulesOptions ?? {}).every(([k, v]) => k === 'swapRuleEnabled' && v === false)
    ) &&
    !review.moves.some((m) => m.type === 'swap_sides')
  );
}

// Decode with the same schema as stored games. Only use the result for
// matching; never display a move object taken directly from a file.
function key(moveData: unknown, step: number) {
  const parsed = readStoredMove({ moveNumber: step, moveType: '', moveData }, step, 2);
  // Passes can have no destination despite Move.to being required.
  return moveMatchKey({ ...parsed, id: 'analysis', timestamp: new Date(0), thinkTime: 0 } as Move);
}

export function readAnalysis(review: GameReview, file: string) {
  const { board, moves, values, drops } = trace.parse(JSON.parse(file));
  const end = review.stateAt?.(review.moves.length);
  if (
    !canReadAnalysis(review) || !end?.winner || end.boardType !== board ||
    moves.length !== review.moves.length || values.length !== moves.length + 1 ||
    values.some(([a, b]) => a !== -b) || values[moves.length][end.winner - 1] !== 1 ||
    moves.some((move, i) => key(move, i + 1) !== moveMatchKey(review.moves[i]))
  ) {
    throw new Error('Recording mismatch');
  }

  const seen = new Set<number>();
  const choices = drops.map(({ step, player, drop, preferred }) => {
    const before = review.stateAt?.(step - 1);
    const played = review.moves[step - 1];
    if (
      !before || !played || seen.has(step) || before.currentPlayer !== player ||
      played.player !== player || before.gameStatus !== 'active' ||
      values[step - 1][player - 1] - values[step][player - 1] !== drop
    ) {
      throw new Error('Incorrect value change');
    }
    seen.add(step);
    const candidate = key(preferred, step);
    const legal = getValidMoves({ ...before, moveHistory: review.moves.slice(0, step - 1) });
    const matches = legal.filter((m) => moveMatchKey(m) === candidate);
    if (matches.length !== 1 || candidate === moveMatchKey(played)) {
      throw new Error('Invalid alternative');
    }
    return { step, player, drop, token: serializeMoveToken(matches[0], board) };
  });
  return { values, choices: choices.sort((a, b) => b.drop - a.drop) };
}
