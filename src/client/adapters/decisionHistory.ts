import { formatPosition, type MoveNotationOptions } from '../../shared/engine/notation';
import { hasBoardCoordinates, isValidPosition } from '../../shared/engine/validators/utils';
import { BOARD_CONFIGS, positionToString, type Move, type Position } from '../../shared/types/game';

// Only a full-cap payment can use the old cap height when a history
// omits the cost. A line or recovery can cost one ring from a taller stack.
function ringCost(move: Move, fullCap: boolean): number | undefined {
  const cost = move.eliminatedRings;
  const source = move.eliminationFromStack;
  if (
    cost != null &&
    (!Array.isArray(cost) || cost.length !== 1 || cost[0]?.player !== move.player)
  ) {
    return undefined;
  }
  if (
    fullCap &&
    source &&
    (!move.to ||
      !source.position ||
      positionToString(source.position) !== positionToString(move.to) ||
      !Number.isSafeInteger(source.totalHeight) ||
      source.totalHeight < source.capHeight ||
      (cost && cost[0].count !== source.capHeight))
  ) {
    return undefined;
  }
  const count = cost ? cost[0].count : fullCap ? source?.capHeight : undefined;
  return count !== undefined && Number.isSafeInteger(count) && count > 0 ? count : undefined;
}

function historyCell(pos: Position | undefined, options?: MoveNotationOptions): string {
  const board = options?.boardType ?? 'square8';
  return hasBoardCoordinates(pos, board) && isValidPosition(pos, board, BOARD_CONFIGS[board].size)
    ? formatPosition(pos, options)
    : '';
}

// A verb phrase for the recorded action. Never give forced no-ops
// a destination or describe a mandatory payment as a voluntary pass.
export function describeRecordedDecision(
  move: Move,
  notationOptions?: MoveNotationOptions
): string | null {
  switch (move.type) {
    case 'eliminate_rings_from_stack':
    case 'forced_elimination': {
      const context = move.type === 'forced_elimination' ? 'forced' : move.eliminationContext;
      const count = ringCost(move, context === 'forced' || context === 'territory');
      const target = historyCell(move.to, notationOptions);
      const where = target ? ` from ${target}` : '';
      if (context === 'forced') {
        const cap = count ? `${count} ring${count === 1 ? '' : 's'}` : 'a cap';
        return `was blocked and had to remove ${cap}${where}`;
      }
      const reason =
        context === 'line'
          ? ' to score a line'
          : context === 'territory' || context === 'recovery'
            ? ' to claim territory'
            : '';
      const buried = context === 'recovery' ? 'buried ' : '';
      const payment = count ? `${count} ${buried}ring${count === 1 ? '' : 's'}` : `${buried}rings`;
      return `gave up ${payment}${where}${reason}`;
    }
    case 'no_placement_action':
      return 'had no legal placement';
    case 'no_movement_action':
      return 'could neither move nor capture';
    case 'no_line_action':
      return 'had no line to score';
    case 'no_territory_action':
      return 'had no region to claim';
    case 'skip_capture':
      return 'declined a capture';
    case 'skip_recovery':
      return 'declined recovery';
    case 'choose_line_option':
      return 'chose how to score a line';
    case 'choose_territory_option':
      return 'chose a region to claim';
    case 'recovery_slide': {
      const from = historyCell(move.from, notationOptions);
      const to = historyCell(move.to, notationOptions);
      if (!from || !to) return 'used recovery';
      return move.recoveryMode === 'stack_strike'
        ? `used the marker on ${from} to strike the stack on ${to}`
        : `slid a marker from ${from} to ${to} for recovery`;
    }
    default:
      return null;
  }
}
