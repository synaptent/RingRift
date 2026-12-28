import type { GameState } from '../../shared/types/game';
import type { PathStep } from '../components/board/geometry';

/** The path of the jump chain that is still going on: where it started and every landing. */
export function chainPathOf(state: GameState): PathStep[] | undefined {
  if (state.currentPhase !== 'chain_capture') return undefined;

  // Walk backwards from the end to find all chain capture moves by the current player
  const path: PathStep[] = [];
  const history = state.moveHistory ?? [];
  for (let i = history.length - 1; i >= 0; i--) {
    const move = history[i];
    if (!move) continue;

    // Stop if we hit a move by a different player or a non-capture move
    if (
      move.player !== state.currentPlayer ||
      (move.type !== 'overtaking_capture' && move.type !== 'continue_capture_segment')
    ) {
      break;
    }

    // Add the landing position to the front of the path
    if (move.to) path.unshift({ ...move.to, by: move.direction });

    // If this is the first capture in the chain, add the starting position
    if (move.type === 'overtaking_capture' && move.from) path.unshift(move.from);
  }

  // Need at least 2 positions to show a path
  return path.length >= 2 ? path : undefined;
}
