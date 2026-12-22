import { type BoardType, type Position, positionToString } from '../types/game';

/** An axial pair and its valid cube triple identify one cell on hex boards. */
export function alternatePosition(pos: Position, type: BoardType): Position | undefined {
  if (type !== 'hexagonal' && type !== 'hex8') return undefined;
  const { x, y, z } = pos;
  if (z === undefined) return { x, y, z: -x - y };
  return z === -x - y ? { x, y } : undefined;
}

export function positionKeys(pos: Position, type: BoardType): string[] {
  const primary = positionToString(pos);
  const other = alternatePosition(pos, type);
  return other ? [primary, positionToString(other)] : [primary];
}

/** Preserve the existing representation when updating a map in place. */
export function storedPosition(
  cells: ReadonlyMap<string, unknown>,
  pos: Position,
  type: BoardType
): Position {
  if (cells.has(positionToString(pos))) return pos;
  const alt = alternatePosition(pos, type);
  return alt && cells.has(positionToString(alt)) ? alt : pos;
}

export function storedKey(
  cells: ReadonlyMap<string, unknown>,
  pos: Position,
  type: BoardType
): string {
  return positionToString(storedPosition(cells, pos, type));
}
