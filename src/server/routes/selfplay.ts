/**
 * API routes for browsing and replaying recorded self-play games.
 *
 * These endpoints provide read-only access to games recorded during
 * CMA-ES training runs, self-play soaks, and other AI training activities.
 */

import { Router, Request, Response } from 'express';
import * as fs from 'fs';
import * as path from 'path';
import {
  getSelfPlayGameService,
  SelfPlayRecordDamagedError,
} from '../services/SelfPlayGameService';
import { httpLogger } from '../utils/logger';
import { routeParam } from '../utils/routeParam';
import { config } from '../config';

const router = Router();

/**
 * Sanitize error messages for client responses.
 * In production, returns a generic message to prevent information leakage.
 * In development, returns the actual error for debugging.
 */
const sanitizeErrorMessage = (error: unknown, fallback: string): string => {
  if (config.isDevelopment) {
    return error instanceof Error ? error.message : fallback;
  }
  return fallback;
};

const MAX_LIMIT = 500;
const MAX_OFFSET = 100_000;
const ALLOWED_BOARD_TYPES = new Set(['square8', 'square19', 'hex8', 'hexagonal']);

const serializeMapField = <T>(field: T): T | Record<string, unknown> =>
  field instanceof Map ? Object.fromEntries(field) : field;

const serializeStateBoardMaps = <
  T extends {
    board?: {
      stacks?: unknown;
      markers?: unknown;
      collapsedSpaces?: unknown;
      territories?: unknown;
    };
  },
>(
  state: T
): T => {
  const board = state.board;
  if (!board) {
    return state;
  }
  const hasMapField =
    board.stacks instanceof Map ||
    board.markers instanceof Map ||
    board.collapsedSpaces instanceof Map ||
    board.territories instanceof Map;
  if (!hasMapField) {
    return state;
  }
  return {
    ...state,
    board: {
      ...board,
      stacks: serializeMapField(board.stacks),
      markers: serializeMapField(board.markers),
      collapsedSpaces: serializeMapField(board.collapsedSpaces),
      territories: serializeMapField(board.territories),
    },
  };
};

const getAllowedDbRoots = (): string[] => {
  const cwd = process.cwd();
  const candidates = [
    path.join(cwd, 'data', 'games'),
    path.join(cwd, 'ai-service', 'logs', 'cmaes'),
    path.join(cwd, 'ai-service', 'data', 'games'),
  ];

  const roots: string[] = [];
  for (const candidate of candidates) {
    try {
      if (!fs.existsSync(candidate)) continue;
      roots.push(fs.realpathSync(candidate));
    } catch {
      // Ignore unreadable roots; they won't be allowed.
    }
  }
  return roots;
};

const validateDbPath = (
  dbPath: string
): { ok: true; resolved: string } | { ok: false; error: string } => {
  if (!dbPath || typeof dbPath !== 'string') {
    return { ok: false, error: 'Invalid database path' };
  }
  if (dbPath.includes('\0')) {
    return { ok: false, error: 'Invalid database path' };
  }
  if (dbPath.length > 1024) {
    return { ok: false, error: 'Database path too long' };
  }

  const candidate = path.isAbsolute(dbPath) ? dbPath : path.resolve(process.cwd(), dbPath);

  if (!candidate.endsWith('.db')) {
    return { ok: false, error: 'Database path must point to a .db file' };
  }

  let resolved: string;
  try {
    const stat = fs.statSync(candidate);
    if (!stat.isFile()) {
      return { ok: false, error: 'Database path must be a file' };
    }
    resolved = fs.realpathSync(candidate);
  } catch {
    return { ok: false, error: 'Database not found' };
  }

  if (!resolved.endsWith('.db')) {
    return { ok: false, error: 'Database path must point to a .db file' };
  }

  const allowedRoots = getAllowedDbRoots();
  const isAllowed = allowedRoots.some((root) => {
    const prefix = root.endsWith(path.sep) ? root : `${root}${path.sep}`;
    return resolved.startsWith(prefix);
  });

  if (!isAllowed) {
    return {
      ok: false,
      error: 'Database path is not within an allowed directory',
    };
  }

  return { ok: true, resolved };
};

const parseBoundedInt = (
  value: unknown,
  label: string,
  fallback: number,
  min: number,
  max: number
): { ok: true; value: number } | { ok: false; error: string } => {
  if (value === undefined || value === null || value === '') {
    return { ok: true, value: fallback };
  }
  if (typeof value !== 'string') {
    return { ok: false, error: `Invalid ${label}` };
  }
  const trimmed = value.trim();
  if (!/^-?\d+$/.test(trimmed)) {
    return { ok: false, error: `Invalid ${label}` };
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed)) {
    return { ok: false, error: `Invalid ${label}` };
  }
  if (parsed < min || parsed > max) {
    return { ok: false, error: `${label} must be between ${min} and ${max}` };
  }
  return { ok: true, value: parsed };
};

/**
 * @openapi
 * /selfplay/databases:
 *   get:
 *     summary: List available game databases
 *     description: |
 *       Scans the project for SQLite databases containing recorded self-play games.
 *       Returns metadata about each database including game count.
 *     tags:
 *       - Self-Play
 *     responses:
 *       200:
 *         description: List of available databases
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 success:
 *                   type: boolean
 *                 databases:
 *                   type: array
 *                   items:
 *                     type: object
 *                     properties:
 *                       path:
 *                         type: string
 *                       name:
 *                         type: string
 *                       gameCount:
 *                         type: integer
 *                       createdAt:
 *                         type: string
 *                         nullable: true
 */
router.get('/databases', (req: Request, res: Response) => {
  try {
    const service = getSelfPlayGameService();
    const databases = service.listDatabases(process.cwd());

    res.json({
      success: true,
      databases,
    });
  } catch (error) {
    httpLogger.error(req, 'Failed to list databases', { error });
    res.status(500).json({
      success: false,
      error: 'Failed to list databases',
    });
  }
});

/**
 * @openapi
 * /selfplay/games:
 *   get:
 *     summary: List games from a database
 *     description: |
 *       Returns a paginated list of games from the specified database.
 *       Supports filtering by board type, player count, and source.
 *     tags:
 *       - Self-Play
 *     parameters:
 *       - name: db
 *         in: query
 *         required: true
 *         description: Path to the database file
 *         schema:
 *           type: string
 *       - name: boardType
 *         in: query
 *         description: Filter by board type (square8, square19, hex8, hexagonal)
 *         schema:
 *           type: string
 *           enum: [square8, square19, hex8, hexagonal]
 *       - name: numPlayers
 *         in: query
 *         description: Filter by number of players (2-4)
 *         schema:
 *           type: integer
 *           minimum: 2
 *           maximum: 4
 *       - name: source
 *         in: query
 *         description: Filter by source (cmaes, selfplay, etc.)
 *         schema:
 *           type: string
 *       - name: hasWinner
 *         in: query
 *         description: Filter to only games with/without a winner
 *         schema:
 *           type: boolean
 *       - name: limit
 *         in: query
 *         description: Maximum number of games to return
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 500
 *           default: 50
 *       - name: offset
 *         in: query
 *         description: Number of games to skip
 *         schema:
 *           type: integer
 *           minimum: 0
 *           maximum: 100000
 *           default: 0
 *     responses:
 *       200:
 *         description: List of games
 *       400:
 *         description: Missing or invalid database path
 */
router.get('/games', (req: Request, res: Response) => {
  const dbPath = req.query.db as string | undefined;

  if (!dbPath) {
    res.status(400).json({
      success: false,
      error: 'Missing required parameter: db',
    });
    return;
  }

  const validatedDb = validateDbPath(dbPath);
  if (!validatedDb.ok) {
    res.status(400).json({
      success: false,
      error: validatedDb.error,
    });
    return;
  }

  try {
    const service = getSelfPlayGameService();

    const limitParsed = parseBoundedInt(req.query.limit, 'limit', 50, 1, MAX_LIMIT);
    if (!limitParsed.ok) {
      res.status(400).json({ success: false, error: limitParsed.error });
      return;
    }
    const offsetParsed = parseBoundedInt(req.query.offset, 'offset', 0, 0, MAX_OFFSET);
    if (!offsetParsed.ok) {
      res.status(400).json({ success: false, error: offsetParsed.error });
      return;
    }

    let numPlayers: number | undefined;
    if (
      req.query.numPlayers !== undefined &&
      req.query.numPlayers !== null &&
      req.query.numPlayers !== ''
    ) {
      const numPlayersParsed = parseBoundedInt(req.query.numPlayers, 'numPlayers', 0, 2, 4);
      if (!numPlayersParsed.ok) {
        res.status(400).json({ success: false, error: 'numPlayers must be 2, 3, or 4' });
        return;
      }
      numPlayers = numPlayersParsed.value;
    }

    let boardType: string | undefined;
    if (
      req.query.boardType !== undefined &&
      req.query.boardType !== null &&
      req.query.boardType !== ''
    ) {
      if (
        typeof req.query.boardType !== 'string' ||
        !ALLOWED_BOARD_TYPES.has(req.query.boardType)
      ) {
        res.status(400).json({ success: false, error: 'Invalid boardType' });
        return;
      }
      boardType = req.query.boardType;
    }

    let source: string | undefined;
    if (req.query.source !== undefined && req.query.source !== null && req.query.source !== '') {
      if (typeof req.query.source !== 'string') {
        res.status(400).json({ success: false, error: 'Invalid source' });
        return;
      }
      source = req.query.source;
    }

    let hasWinner: boolean | undefined;
    if (
      req.query.hasWinner !== undefined &&
      req.query.hasWinner !== null &&
      req.query.hasWinner !== ''
    ) {
      if (req.query.hasWinner === 'true') {
        hasWinner = true;
      } else if (req.query.hasWinner === 'false') {
        hasWinner = false;
      } else {
        res.status(400).json({ success: false, error: 'hasWinner must be true or false' });
        return;
      }
    }

    const options = {
      boardType,
      numPlayers,
      source,
      hasWinner,
      limit: limitParsed.value,
      offset: offsetParsed.value,
    };

    const games = service.listGames(validatedDb.resolved, options);

    res.json({
      success: true,
      games,
      pagination: {
        limit: options.limit,
        offset: options.offset,
        returned: games.length,
      },
    });
  } catch (error) {
    if (error instanceof SelfPlayRecordDamagedError) {
      res.status(422).json({ success: false, error: error.message });
      return;
    }
    httpLogger.error(req, 'Failed to list games', { error, dbPath });
    res.status(500).json({
      success: false,
      error: sanitizeErrorMessage(error, 'Failed to list games'),
    });
  }
});

/**
 * @openapi
 * /selfplay/games/{gameId}:
 *   get:
 *     summary: Get a single game with full details
 *     description: |
 *       Returns complete game data including initial state, all moves,
 *       and player metadata. Suitable for full replay.
 *     tags:
 *       - Self-Play
 *     parameters:
 *       - name: gameId
 *         in: path
 *         required: true
 *         description: The game ID
 *         schema:
 *           type: string
 *       - name: db
 *         in: query
 *         required: true
 *         description: Path to the database file
 *         schema:
 *           type: string
 *     responses:
 *       200:
 *         description: Full game data
 *       404:
 *         description: Game not found
 *       422:
 *         description: The recording contains unreadable data
 */
router.get('/games/:gameId', (req: Request, res: Response) => {
  const gameId = routeParam(req, 'gameId');
  const dbPath = req.query.db as string | undefined;

  if (!dbPath) {
    res.status(400).json({
      success: false,
      error: 'Missing required parameter: db',
    });
    return;
  }

  const validatedDb = validateDbPath(dbPath);
  if (!validatedDb.ok) {
    res.status(400).json({
      success: false,
      error: validatedDb.error,
    });
    return;
  }

  try {
    const service = getSelfPlayGameService();
    const game = service.getGame(validatedDb.resolved, gameId);

    if (!game) {
      res.status(404).json({
        success: false,
        error: 'Game not found',
      });
      return;
    }

    res.json({
      success: true,
      game,
    });
  } catch (error) {
    if (error instanceof SelfPlayRecordDamagedError) {
      res.status(422).json({ success: false, error: error.message });
      return;
    }
    httpLogger.error(req, 'Failed to get game', { error, gameId, dbPath });
    res.status(500).json({
      success: false,
      error: sanitizeErrorMessage(error, 'Failed to get game'),
    });
  }
});

/**
 * @openapi
 * /selfplay/games/{gameId}/state:
 *   get:
 *     summary: Get game state at a specific move
 *     description: |
 *       Returns the game state at a specific move number. Uses snapshots
 *       when available for faster retrieval.
 *     tags:
 *       - Self-Play
 *     parameters:
 *       - name: gameId
 *         in: path
 *         required: true
 *         description: The game ID
 *         schema:
 *           type: string
 *       - name: db
 *         in: query
 *         required: true
 *         description: Path to the database file
 *         schema:
 *           type: string
 *       - name: move
 *         in: query
 *         required: true
 *         description: Move number (0 for initial state)
 *         schema:
 *           type: integer
 *     responses:
 *       200:
 *         description: Game state at the specified move
 *       404:
 *         description: Game or state not found
 *       422:
 *         description: The recording contains unreadable data
 */
router.get('/games/:gameId/state', (req: Request, res: Response) => {
  const gameId = routeParam(req, 'gameId');
  const dbPath = req.query.db as string | undefined;
  const moveStr = req.query.move as string | undefined;

  if (!dbPath) {
    res.status(400).json({
      success: false,
      error: 'Missing required parameter: db',
    });
    return;
  }

  const validatedDb = validateDbPath(dbPath);
  if (!validatedDb.ok) {
    res.status(400).json({
      success: false,
      error: validatedDb.error,
    });
    return;
  }

  if (moveStr === undefined) {
    res.status(400).json({
      success: false,
      error: 'Missing required parameter: move',
    });
    return;
  }

  const parsedMove = /^\d+$/.test(moveStr)
    ? parseBoundedInt(moveStr, 'move', 0, 0, 100000)
    : ({ ok: false, error: 'Invalid move number' } as const);
  if (!parsedMove.ok) {
    res.status(400).json({
      success: false,
      error: 'Invalid move number',
    });
    return;
  }
  const moveNumber = parsedMove.value;

  try {
    const service = getSelfPlayGameService();
    const state = service.getStateAtMove(validatedDb.resolved, gameId, moveNumber);

    if (state === null) {
      res.status(404).json({
        success: false,
        error: 'State not found',
      });
      return;
    }

    res.json({
      success: true,
      moveNumber,
      state: serializeStateBoardMaps(state),
    });
  } catch (error) {
    if (error instanceof SelfPlayRecordDamagedError) {
      res.status(422).json({ success: false, error: error.message });
      return;
    }
    httpLogger.error(req, 'Failed to get state', { error, gameId, dbPath, moveNumber });
    res.status(500).json({
      success: false,
      error: sanitizeErrorMessage(error, 'Failed to get state'),
    });
  }
});

/**
 * @openapi
 * /selfplay/stats:
 *   get:
 *     summary: Get aggregate statistics for a database
 *     description: |
 *       Returns statistics about the games in a database, including
 *       counts by board type, player count, and winner.
 *     tags:
 *       - Self-Play
 *     parameters:
 *       - name: db
 *         in: query
 *         required: true
 *         description: Path to the database file
 *         schema:
 *           type: string
 *     responses:
 *       200:
 *         description: Database statistics
 */
router.get('/stats', (req: Request, res: Response) => {
  const dbPath = req.query.db as string | undefined;

  if (!dbPath) {
    res.status(400).json({
      success: false,
      error: 'Missing required parameter: db',
    });
    return;
  }

  const validatedDb = validateDbPath(dbPath);
  if (!validatedDb.ok) {
    res.status(400).json({
      success: false,
      error: validatedDb.error,
    });
    return;
  }

  try {
    const service = getSelfPlayGameService();
    const stats = service.getStats(validatedDb.resolved);

    res.json({
      success: true,
      stats,
    });
  } catch (error) {
    if (error instanceof SelfPlayRecordDamagedError) {
      res.status(422).json({ success: false, error: error.message });
      return;
    }
    httpLogger.error(req, 'Failed to get stats', { error, dbPath });
    res.status(500).json({
      success: false,
      error: sanitizeErrorMessage(error, 'Failed to get stats'),
    });
  }
});

export default router;
