/**
 * Optional, off by default: a square8 board on which left joins right and top
 * joins bottom. See docs/rules/STANDARD_RULES.md.
 *
 * States and moves always name the squares 0..7. A move on such a board also
 * carries its `direction`, because two rays can lead to the same square. Rays
 * are followed on a flat plane around the moving stack, on which the board
 * repeats itself past every edge.
 */
import type { AdjacencyType, BoardState, BoardType, Position, RulesOptions } from '../types/game';
import { BOARD_CONFIGS, positionToString } from '../types/game';
import { hasBoardCoordinates } from './validators/utils';

/** Steps around the board. A ray stops one short of it, before its own start. */
const LAP = 8;

interface Edges {
  edges?: BoardState['edges'] | undefined;
  territoryJoins?: BoardState['territoryJoins'] | undefined;
  leftRings?: BoardState['leftRings'] | undefined;
}

/** What a new board gets from the rules of its game: nothing for normal rules. */
export function edgesForRules(boardType: BoardType, rules?: RulesOptions) {
  if (boardType !== 'square8' || rules?.boardEdges !== 'joined') return {};
  return {
    edges: 'joined' as const,
    ...(rules.territoryJoins && { territoryJoins: rules.territoryJoins }),
  };
}

/** For a copy of a board that lists its fields. */
export function edgesOf({ edges, territoryJoins, leftRings }: Edges) {
  return {
    ...(edges && { edges }),
    ...(territoryJoins && { territoryJoins }),
    ...(leftRings && { leftRings: [...leftRings] }),
  };
}

const wrap = (n: number): number => ((n % LAP) + LAP) % LAP;

/** The same for one coordinate, for loops over many squares. */
export function coordinateOn(board: Edges): (n: number) => number {
  return board.edges ? wrap : (n) => n;
}

/** The square a position stands for: itself, or on a joined board the one past the edge. */
export function squareOn(board: Edges, pos: Position): Position {
  return board.edges ? { x: wrap(pos.x), y: wrap(pos.y) } : pos;
}

/** `to` as a point of the plane: where the ray from `from` meets it, if it does. */
export function pointOnRay(
  from: Position,
  to: Position,
  direction: Position | undefined
): Position | undefined {
  // The direction is part of the move's identity. Check it before doing
  // arithmetic that could coerce a string or discard a third coordinate.
  if (!hasBoardCoordinates(direction, 'square8')) return undefined;
  const { x, y } = direction;
  if (Math.max(Math.abs(x), Math.abs(y)) !== 1) return undefined;
  for (let step = 1; step < LAP; step++) {
    const point = { x: from.x + x * step, y: from.y + y * step };
    if (wrap(point.x) === to.x && wrap(point.y) === to.y) return point;
  }
  return undefined;
}

/** A point of the plane around `from` as a move names it: a square and the way to it. */
export function squareAndDirection(from: Position, point: Position) {
  return {
    to: { x: wrap(point.x), y: wrap(point.y) },
    direction: { x: Math.sign(point.x - from.x), y: Math.sign(point.y - from.y) },
  };
}

/** Keeps the ids of two ways to the same square apart. */
export function directionId({ direction }: { direction?: Position | undefined }): string {
  return direction ? `-by-${direction.x},${direction.y}` : '';
}

interface RayView<Stack> {
  isValidPosition(pos: Position): boolean;
  isCollapsedSpace(pos: Position): boolean;
  getStackAt(pos: Position): Stack | undefined;
  getMarkerOwner?(pos: Position): number | undefined;
}

/** The plane around `from`, as far as a ray goes. */
export function planeAround<Stack>(view: RayView<Stack>, from: Position) {
  const square = (pos: Position): Position => ({ x: wrap(pos.x), y: wrap(pos.y) });
  return {
    isValidPosition: (pos: Position) =>
      Math.max(Math.abs(pos.x - from.x), Math.abs(pos.y - from.y)) < LAP,
    isCollapsedSpace: (pos: Position) => view.isCollapsedSpace(square(pos)),
    getStackAt: (pos: Position) => view.getStackAt(square(pos)),
    getMarkerOwner: (pos: Position) => view.getMarkerOwner?.(square(pos)),
  };
}

/**
 * Every `length` markers in a row of a line, by where they start. A full lap
 * of the board has no ends, so a piece starts at each of its markers.
 */
export function piecesOfLine(board: Edges, line: Position[], length: number): Position[][] {
  const lap = board.edges && line.length === LAP;
  const markers = lap ? [...line, ...line] : line;
  const starts = lap ? LAP : line.length - length + 1;
  return Array.from({ length: Math.max(0, starts) }, (_, start) =>
    markers.slice(start, start + length)
  );
}

/** Whether these squares are markers in a row of that line. */
export function isPieceOfLine(board: Edges, line: Position[], squares: Position[]): boolean {
  const key = (cells: Position[]) => cells.map(positionToString).sort().join('|');
  return piecesOfLine(board, line, squares.length).some((piece) => key(piece) === key(squares));
}

/** How spaces of one territory region touch on this board. */
export function territoryAdjacencyOf(board: Edges & Pick<BoardState, 'type'>): AdjacencyType {
  return board.edges && board.territoryJoins === 'corners'
    ? 'moore'
    : BOARD_CONFIGS[board.type].territoryAdjacency;
}
