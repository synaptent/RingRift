import type { BoardState, Move } from '../../shared/types/game';
import { storedKey } from '../../shared/engine/positionKeys';
import {
  calculateCapHeight,
  getRingsToEliminate,
} from '../../shared/engine/aggregates/EliminationAggregate';

// The engine validates the recorded action. A room can describe the
// same action with its own amount or stack geometry, both optional.
export function matchesRoomStackPayment(
  board: BoardState,
  move: Move,
  recordedContext: Move['eliminationContext']
): boolean {
  const cost = move.eliminatedRings;
  const source = move.eliminationFromStack;
  // Match applyEliminateRingsFromStackDecision on legacy territory records.
  const context = recordedContext ?? 'territory';
  if (move.eliminationContext != null && move.eliminationContext !== context) return false;
  if (cost == null && source == null) return true;
  if (!move.to) return false;
  const key = storedKey(board.stacks, move.to, board.type);
  const stack = board.stacks.get(key);
  if (!stack) return false;
  if (
    source != null &&
    (!source.position ||
      storedKey(board.stacks, source.position, board.type) !== key ||
      source.totalHeight !== stack.stackHeight ||
      source.capHeight !== calculateCapHeight(stack.rings))
  )
    return false;
  // Lines and recovery can cost one ring even when the cap is taller.
  return (
    cost == null ||
    (Array.isArray(cost) &&
      cost.length === 1 &&
      cost[0]?.player === move.player &&
      cost[0].count === getRingsToEliminate(stack, context))
  );
}
