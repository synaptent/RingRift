/**
 * How a game and its moves are stored in the database, and how they are read again.
 * Nothing here opens the database: GamePersistenceService does that.
 */
import type { Prisma, Move as PrismaMove, MoveType as PrismaMoveType } from '@prisma/client';
import { z } from 'zod';
import type { GameState, Move, MoveType } from '../../shared/types/game';
import { withoutBoardListings } from '../utils/boardListings';
import { logger } from '../utils/logger';
import { replaySeat } from './hostedHistory';

/**
 * Move data to be persisted
 */
export interface SaveMoveData {
  gameId: string;
  playerId: string;
  moveNumber: number;
  move: Move;
}

// Snapshots retain game-specific metadata. Only revive Dates at known GameState paths.
const savedDate = z.iso.datetime().transform((value) => new Date(value));
const savedMove = z.looseObject({ timestamp: savedDate });
const savedMap = z.array(z.tuple([z.string(), z.unknown()])).transform((pairs) => new Map(pairs));
const savedBoard = (entries: z.ZodType<Map<string, unknown>>) =>
  z.looseObject({
    type: z.string(),
    stacks: entries,
    markers: entries,
    collapsedSpaces: entries,
    territories: entries,
  });
const snapshot = z.looseObject({
  id: z.string(),
  boardType: z.string(),
  currentPlayer: z.number(),
  currentPhase: z.string(),
  gameStatus: z.string(),
  players: z.array(z.unknown()),
});
const legacySnapshot = snapshot.extend({
  numPlayers: z.number(),
  turnNumber: z.number(),
  board: savedBoard(savedMap.default(() => new Map())),
});
const currentSnapshot = snapshot.extend({
  board: savedBoard(savedMap),
  maxPlayers: z.int().positive(),
  createdAt: savedDate,
  lastMoveAt: savedDate,
  moveHistory: z.array(savedMove),
  history: z.array(z.looseObject({ action: savedMove })),
});

/**
 * Map domain MoveType to Prisma MoveType
 */
function mapMoveType(type: MoveType): PrismaMoveType {
  // Without a cast, a move type the Prisma enum lacks is a compile error here.
  return type;
}

/**
 * Serialize a Move to rich moveData JSON
 */
function serializeMoveData(move: Move): Record<string, unknown> {
  // Keep canonical decision fields, including future optional move metadata.
  return { ...move };
}

// All writers store a searchable projection and the full replay action.
// Copy both before handing anything to Prisma, including the mutable Date.
function moveFields({ move, moveNumber }: SaveMoveData) {
  if (!Number.isSafeInteger(moveNumber) || moveNumber < 1 || move.moveNumber !== moveNumber) {
    throw new Error('Non-contiguous move sequence');
  }
  const moveData = JSON.parse(JSON.stringify(serializeMoveData(move)));
  const timestamp = new Date(moveData.timestamp);
  if (!Number.isFinite(timestamp.getTime()) || timestamp.toISOString() !== moveData.timestamp) {
    throw new Error('Invalid move timestamp');
  }
  return {
    moveNumber,
    timestamp,
    moveType: mapMoveType(move.type),
    position: JSON.parse(JSON.stringify({ from: move.from, to: move.to })),
    moveData,
  };
}

export function savedMoveInput(row: SaveMoveData): Prisma.MoveCreateInput {
  return {
    game: { connect: { id: row.gameId } },
    player: { connect: { id: row.playerId } },
    ...moveFields(row),
  };
}

export function savedMoveRows(gameId: string, moves: SaveMoveData[], start: number) {
  return moves.map((row, i) => {
    if (row.gameId !== gameId) throw new Error('Move belongs to another game');
    if (row.moveNumber !== start + i + 1) throw new Error('Non-contiguous move sequence');
    return { gameId, playerId: row.playerId, ...moveFields(row) };
  });
}

export function readSavedMoves(rows: readonly PrismaMove[], players: GameState['players']) {
  const ids: string[] = [];
  for (const p of players) if (p.type === 'human') ids[p.playerNumber - 1] = p.id;
  let swapped = false;
  const legacySeatMoves: number[] = [];
  const history = rows.map((row) => {
    const move = readSavedMove(row, () => {
      legacySeatMoves.push(row.moveNumber);
      return replaySeat(ids, row.playerId, swapped);
    });
    if (!Number.isInteger(move.player) || !players.some((p) => p.playerNumber === move.player)) {
      throw new Error('Invalid replay player at move ' + row.moveNumber);
    }
    if (move.type === 'swap_sides') swapped = true;
    return move;
  });
  return { history, legacySeatMoves };
}

/** Only a missing legacy seat can be inferred from the account. */
export function readSavedMove(dbMove: PrismaMove, legacySeat?: () => number | undefined): Move {
  const rawData =
    typeof dbMove.moveData === 'string'
      ? dbMove.moveData.trim()
        ? JSON.parse(dbMove.moveData)
        : {}
      : dbMove.moveData;
  const data =
    rawData && typeof rawData === 'object' && !Array.isArray(rawData)
      ? (rawData as Record<string, unknown>)
      : {};
  const rawPosition =
    typeof dbMove.position === 'string'
      ? dbMove.position.trim()
        ? JSON.parse(dbMove.position)
        : {}
      : dbMove.position;
  const position =
    rawPosition && typeof rawPosition === 'object' && !Array.isArray(rawPosition)
      ? (rawPosition as Record<string, unknown>)
      : {};
  const to = (data.to ?? position.to ?? (position.x !== undefined ? position : undefined)) as
    Move['to'] | undefined;
  const from = (data.from ?? position.from) as Move['from'] | undefined;
  // Validate the same fallback type we return for legacy rows with an empty type.
  const type = (data.type || dbMove.moveType) as Move['type'];
  if (
    [
      'place_ring',
      'move_stack',
      'overtaking_capture',
      'continue_capture_segment',
      'forced_elimination',
      'eliminate_rings_from_stack',
      'recovery_slide',
    ].includes(type) &&
    (!Number.isInteger(to?.x) || !Number.isInteger(to?.y))
  ) {
    throw new Error('Missing or invalid replay destination');
  }
  return {
    ...data,
    // Historical hosts issued empty IDs. Substituting the database key
    // on reload would change a committed prefix at the next save.
    id: (data.id as string | undefined) ?? dbMove.id,
    type,
    player: 'player' in data ? (data.player ?? 0) : (legacySeat?.() ?? 0),
    ...(from && { from }),
    to: to ?? { x: 0, y: 0 },
    moveNumber: dbMove.moveNumber,
    timestamp: dbMove.timestamp,
    thinkTime: (data.thinkTime as number | undefined) ?? 0,
  } as Move;
}

/**
 * Serialize GameState for storage
 */
export function writeSavedState(state: GameState): string {
  // Convert Maps to serializable format
  const serializable = {
    ...state,
    // Written again with every turn: with the listings a long game reached 10 MB.
    ...(state.history && { history: withoutBoardListings(state.history) }),
    board: {
      ...state.board,
      stacks: Array.from(state.board.stacks.entries()),
      markers: Array.from(state.board.markers.entries()),
      collapsedSpaces: Array.from(state.board.collapsedSpaces.entries()),
      territories: Array.from(state.board.territories.entries()),
    },
  };
  return JSON.stringify(serializable);
}

/**
 * Deserialize GameState from storage with validation.
 * @throws Error if JSON is invalid or doesn't match expected schema
 */
export function readSavedState(json: string): GameState {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch (parseError) {
    const message = parseError instanceof Error ? parseError.message : String(parseError);
    logger.error('Failed to parse game state JSON', { error: message, jsonLength: json.length });
    throw new Error(`Invalid game state JSON: ${message}`);
  }

  // Either legacy counter identifies the old format, which requires both.
  const legacy =
    parsed && typeof parsed === 'object' && ('numPlayers' in parsed || 'turnNumber' in parsed);
  const validationResult = (legacy ? legacySnapshot : currentSnapshot).safeParse(parsed);
  if (!validationResult.success) {
    const issues = validationResult.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`);
    logger.error('Game state validation failed', {
      errors: issues,
      parsedKeys: parsed && typeof parsed === 'object' ? Object.keys(parsed) : [],
    });
    throw new Error(`Game state validation failed: ${issues.join(', ')}`);
  }

  // This checks the storage shape, leaving game-specific fields intact.
  return validationResult.data as unknown as GameState;
}
