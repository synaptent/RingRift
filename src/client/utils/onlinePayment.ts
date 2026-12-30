import type { BoardType, PlayerChoice, Position } from '../../shared/types/game';

// The server can offer an axial pair for a button keyed by a cube triple.
// Expand it only for rendering and hit testing. Replies need the original option.
export function paymentCell(pos: Position, board: BoardType): Position {
  if ((board === 'hex8' || board === 'hexagonal') && pos.z === undefined) {
    return { ...pos, z: -pos.x - pos.y };
  }
  return pos;
}

export function onlineChoiceForHighlights(
  choice: PlayerChoice | null | undefined,
  board: BoardType
): PlayerChoice | null | undefined {
  if (choice?.type !== 'ring_elimination' || (board !== 'hex8' && board !== 'hexagonal')) {
    return choice;
  }
  return {
    ...choice,
    options: choice.options.map((option) => ({
      ...option,
      stackPosition: paymentCell(option.stackPosition, board),
    })),
  };
}
