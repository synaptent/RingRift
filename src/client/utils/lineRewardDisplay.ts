import { formatPosition } from '../../shared/engine/notation';
import type { BoardType, GameState, Position } from '../../shared/types/game';
import type { BoardDecisionHighlightsViewModel } from '../adapters/gameViewModels';

// R122 waives the full line payment when its owner controls no stack.
// A ring buried in someone else's stack is not available for this payment.
export function lineCostsRing(state: GameState, player = state.currentPlayer): boolean {
  return Array.from(state.board.stacks.values()).some(
    (stack) => stack.controllingPlayer === player && stack.stackHeight > 0
  );
}

export function lineRange(cells: Position[], boardType: BoardType) {
  if (!cells.length) return '';
  const name = (p: Position) => formatPosition(p, { boardType, squareRankFromBottom: true });
  // On a joined board, g6–b6 would suggest the longer route through the
  // middle. List the actual squares in the order the player was offered.
  if (
    boardType === 'square8' &&
    cells.some(
      (cell, i) =>
        i > 0 && (Math.abs(cell.x - cells[i - 1].x) > 1 || Math.abs(cell.y - cells[i - 1].y) > 1)
    )
  )
    return cells.map(name).join(', ');
  const first = name(cells[0]);
  return cells.length === 1 ? first : first + '–' + name(cells[cells.length - 1]);
}

// The adapter emits highlights in offer order. Number the segments once for
// the entire line. A cell at the far end can belong only to the last segment.
export function lineSegmentColors(marks?: BoardDecisionHighlightsViewModel) {
  const classes = new Map<string, string>();
  if (marks?.choiceKind !== 'line_reward') return classes;
  let free = 0;
  for (const { groupId } of marks.highlights) {
    if (!groupId || classes.has(groupId)) continue;
    if (groupId === 'collapse-all') classes.set(groupId, 'line-segment-collapse-all');
    else if (groupId === 'line-context') classes.set(groupId, 'line-segment-context');
    else if (groupId.startsWith('segment-')) {
      free++;
      classes.set(groupId, 'line-segment-min-' + Math.min(free, 3));
    }
  }
  return classes;
}
