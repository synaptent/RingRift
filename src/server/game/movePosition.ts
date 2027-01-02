import type { Move, Position } from '../../shared/types/game';
import { logger } from '../utils/logger';

/** What a move request says about its squares, rings and stacks. */
export interface MovePosition {
  from?: Position | undefined;
  to?: Position | undefined;
  placementCount?: number | undefined;
  placedOnStack?: boolean | undefined;
  captureTarget?: Position | undefined;
  leaves?: Move['leaves'];
}

function parseJson(raw: string, gameId: string): MovePosition & { leaves?: unknown } {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('Parsed move position is not an object');
    }
    const fields = parsed as Record<string, unknown>;
    return {
      from: fields.from as Position | undefined,
      to: (fields.to as Position | undefined) ?? (parsed as Position),
      placementCount: typeof fields.placementCount === 'number' ? fields.placementCount : undefined,
      placedOnStack: typeof fields.placedOnStack === 'boolean' ? fields.placedOnStack : undefined,
      captureTarget: fields.captureTarget as Position | undefined,
      leaves: fields.leaves as Move['leaves'],
    };
  } catch (err) {
    logger.warn('Failed to parse move.position payload', {
      gameId,
      rawPosition: raw,
      error: (err as Error).message,
    });
    throw new Error('Invalid move position payload');
  }
}

function readObject(position: object): MovePosition {
  if (!('from' in position || 'to' in position)) return { to: position as Position };
  const fields = position as MovePosition;
  return {
    from: fields.from,
    to: fields.to ?? (fields as Position),
    placementCount: fields.placementCount,
    placedOnStack: fields.placedOnStack,
    captureTarget: fields.captureTarget,
    leaves: fields.leaves,
  };
}

/** Reads `position` of a move request: JSON text from older clients, or an object. */
export function readMovePosition(
  position: unknown,
  gameId: string
): MovePosition & { to: Position } {
  let read: MovePosition = {};
  if (typeof position === 'string') read = parseJson(position, gameId);
  else if (position && typeof position === 'object') read = readObject(position);

  const { to, leaves } = read;
  if (!to) throw new Error('Move destination is required');
  if (leaves != null && leaves !== 'top' && leaves !== 'bottom') {
    throw new Error('Invalid move position payload');
  }
  return { ...read, to };
}
