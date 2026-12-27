import { squareOn } from '../../../shared/engine/joinedEdges';
import { positionToString, type BoardType, type Position } from '../../../shared/types/game';

/**
 * Where every space sits, in the units the pieces are drawn in: one hundred units
 * to a space. The board picture, the buttons, the paths and the moving pieces all
 * read this one layout, so nothing has to be measured on screen.
 */

export interface BoardSpaceLayout {
  position: Position;
  key: string;
  x: number;
  y: number;
}

export interface BoardLayout {
  hex: boolean;
  /** Spaces in reading order. */
  spaces: BoardSpaceLayout[];
  byKey: ReadonlyMap<string, BoardSpaceLayout>;
  /** Distance from the centre space to the edge (hex boards), or spaces per side. */
  extent: number;
  /** Wood showing around the outermost spaces. */
  frame: number;
  view: { x: number; y: number; width: number; height: number };
}

/** Distance between two rows of a hex board. */
export const HEX_ROW = 50 * Math.sqrt(3);
/** How far the wooden slab hangs below its face. */
export const SLAB_EDGE = 14;
const SHADOW = 16;

export const isHexBoardType = (type: BoardType): boolean => type === 'hexagonal' || type === 'hex8';

export function createBoardLayout(
  type: BoardType,
  size: number,
  withEdgeLabels = false
): BoardLayout {
  const spaces: BoardSpaceLayout[] = [];
  const add = (position: Position, x: number, y: number) =>
    spaces.push({ position, key: positionToString(position), x, y });

  if (isHexBoardType(type)) {
    const radius = (size - 1) / 2;
    for (let q = -radius; q <= radius; q++) {
      for (let r = Math.max(-radius, -q - radius); r <= Math.min(radius, -q + radius); r++) {
        add({ x: q, y: r, z: -q - r }, (r + q / 2) * 100, q * HEX_ROW);
      }
    }
    const halfWidth = radius * 100 + 130;
    const halfHeight = radius * HEX_ROW + 78;
    return {
      hex: true,
      spaces,
      byKey: new Map(spaces.map((space) => [space.key, space])),
      extent: radius,
      frame: 18,
      view: {
        x: -halfWidth,
        y: -halfHeight,
        width: halfWidth * 2,
        height: halfHeight * 2 + SLAB_EDGE + SHADOW,
      },
    };
  }

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) add({ x, y }, x * 100, y * 100);
  }
  const frame = withEdgeLabels ? (size > 10 ? 72 : 46) : 20;
  const side = size * 100 + frame * 2;
  return {
    hex: false,
    spaces,
    byKey: new Map(spaces.map((space) => [space.key, space])),
    extent: size,
    frame,
    view: {
      x: -50 - frame,
      y: -50 - frame,
      width: side,
      height: side + SLAB_EDGE + SHADOW,
    },
  };
}

/** A space on a path, with the direction that led to it where the edges are joined. */
export type PathStep = Position & { by?: Position | undefined };

export interface Point {
  x: number;
  y: number;
}

/**
 * One leg of a path as straight lines. Over joined edges it leaves the board at
 * one edge and comes back at the other, so it takes two lines, or three.
 */
export function legLines(
  layout: BoardLayout,
  from: BoardSpaceLayout,
  to: BoardSpaceLayout,
  by: Position | undefined
): Array<[Point, Point]> {
  if (!by) return [[from, to]];
  const lines: Array<[Point, Point]> = [];
  let start: Point = from;
  let at = from;
  for (let step = 0; step < layout.extent && at.key !== to.key; step++) {
    const ahead = { x: at.position.x + by.x, y: at.position.y + by.y };
    const next = layout.byKey.get(positionToString(squareOn({ edges: 'joined' }, ahead)));
    if (!next) break;
    if (next.position.x !== ahead.x || next.position.y !== ahead.y) {
      lines.push([start, { x: at.x + by.x * 50, y: at.y + by.y * 50 }]);
      start = { x: next.x - by.x * 50, y: next.y - by.y * 50 };
    }
    at = next;
  }
  return [...lines, [start, to]];
}

/** The lines pieces can travel along, one per pair of neighbouring spaces. */
export function neighbourLines(
  layout: BoardLayout
): Array<{ key: string; from: BoardSpaceLayout; to: BoardSpaceLayout }> {
  const steps = layout.hex
    ? [
        [0, 1],
        [1, 0],
        [1, -1],
      ]
    : [
        [1, 0],
        [0, 1],
        [1, 1],
        [1, -1],
      ];
  return layout.spaces.flatMap((from) =>
    steps.flatMap(([dx, dy]) => {
      const x = from.position.x + dx;
      const y = from.position.y + dy;
      const to = layout.byKey.get(positionToString(layout.hex ? { x, y, z: -x - y } : { x, y }));
      return to ? [{ key: `${from.key}>${to.key}`, from, to }] : [];
    })
  );
}
