import { reverseStackOrder } from '../../shared/engine/contracts/ringOrder';
import { type SerializedGameState } from '../../shared/engine/contracts/serialization';
/**
 * Service for accessing recorded self-play games from SQLite databases.
 *
 * This service provides read-only access to games stored by the Python
 * ai-service during CMA-ES training, self-play soaks, and other training runs.
 */

import Database from 'better-sqlite3';
import * as fs from 'fs';
import * as path from 'path';
import { gunzipSync } from 'zlib';
import type { GameStatus as PrismaGameStatus } from '@prisma/client';
import { getDatabaseClient } from '../database/connection';
import { logger } from '../utils/logger';
import { GamePersistenceService } from './GamePersistenceService';
import { gameRecordRepository } from './GameRecordRepository';
import { getOrCreateAIUser } from './AIUserService';
import type { BoardType as DomainBoardType, GameState } from '../../shared/types/game';
import { verifiedSelfPlayRecord } from './verifiedSelfPlayRecord';
import type { RecordSource } from '../../shared/types/gameRecord';
import { replayRecordedActions } from '../../shared/replay/recordedActions';

type RecordingPart = 'initial state' | 'move';

export class SelfPlayRecordDamagedError extends Error {
  constructor(
    readonly gameId: string,
    readonly part: RecordingPart
  ) {
    super('This recording is damaged and cannot be opened.');
    this.name = 'SelfPlayRecordDamagedError';
  }
}

const MAX_DECOMPRESSED_RECORDING_BYTES = 16 * 1024 * 1024;

function parseRecordingJson(
  gameId: string,
  part: RecordingPart,
  data: string | Buffer | Uint8Array | null | undefined,
  compressed = false
): unknown {
  const isBinary = Buffer.isBuffer(data) || ArrayBuffer.isView(data);
  if (typeof data !== 'string' && !isBinary) {
    throw new SelfPlayRecordDamagedError(gameId, part);
  }
  try {
    const json =
      compressed && isBinary
        ? gunzipSync(data, { maxOutputLength: MAX_DECOMPRESSED_RECORDING_BYTES })
        : data;
    return JSON.parse(typeof json === 'string' ? json : Buffer.from(json).toString('utf8'));
  } catch (error) {
    const code = (error as NodeJS.ErrnoException)?.code;
    if (
      error instanceof SyntaxError ||
      code === 'Z_DATA_ERROR' ||
      code === 'Z_BUF_ERROR' ||
      code === 'Z_NEED_DICT' ||
      code === 'ERR_BUFFER_TOO_LARGE' ||
      code === 'ERR_BUFFER_OUT_OF_RANGE'
    ) {
      throw new SelfPlayRecordDamagedError(gameId, part);
    }
    throw error;
  }
}

// Types for game data
export interface SelfPlayGameSummary {
  gameId: string;
  boardType: string;
  numPlayers: number;
  winner: number | null;
  totalMoves: number;
  totalTurns: number;
  createdAt: string;
  completedAt: string | null;
  /** Null means the archive has no completion evidence. Older readers omit this field. */
  completed?: boolean | null;
  source: string | null;
  terminationReason: string | null;
  durationMs: number | null;
}

export interface SelfPlayGameDetail extends SelfPlayGameSummary {
  initialState: unknown;
  moves: SelfPlayMove[];
  players: SelfPlayPlayer[];
}

export interface SelfPlayMove {
  moveNumber: number;
  turnNumber: number;
  player: number;
  phase: string;
  moveType: string;
  move: unknown;
  thinkTimeMs: number | null;
  engineEval: number | null;
}

type StoredMoveRow = Omit<SelfPlayMove, 'move'> & { moveJson: string | Buffer };

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// Legacy archives sometimes saved a second copy of the row in move_json.
// Like Python's replay_serialization._unwrap_move_record, decode one layer
// only. A native move can have extra fields and must always take precedence.
function parseRecordingMove(gameId: string, row: StoredMoveRow): unknown {
  const outer = parseRecordingJson(gameId, 'move', row.moveJson);
  if (!isRecord(outer) || 'type' in outer || !('move_json' in outer)) return outer;

  const move =
    typeof outer.move_json === 'string'
      ? parseRecordingJson(gameId, 'move', outer.move_json)
      : outer.move_json;
  // The wrapper repeats the SQL index (zero or one based). The action's
  // own one-based moveNumber is checked separately by replayRecordedActions.
  if (
    !isRecord(move) ||
    move.type !== row.moveType ||
    move.player !== row.player ||
    (outer.move_type != null && outer.move_type !== move.type) ||
    (outer.player != null && outer.player !== move.player) ||
    (outer.move_number != null && outer.move_number !== row.moveNumber)
  )
    throw new SelfPlayRecordDamagedError(gameId, 'move');
  return move;
}

export interface SelfPlayPlayer {
  playerNumber: number;
  playerType: string;
  aiType: string | null;
  aiDifficulty: number | null;
  aiProfileId: string | null;
  finalEliminatedRings: number | null;
  finalTerritorySpaces: number | null;
}

export interface GameListOptions {
  boardType?: string | undefined;
  numPlayers?: number | undefined;
  source?: string | undefined;
  hasWinner?: boolean | undefined;
  limit?: number | undefined;
  offset?: number | undefined;
}

export interface DatabaseInfo {
  path: string;
  name: string;
  gameCount: number;
  createdAt: string | null;
}

// Keep recent archive switches fast without retaining one file descriptor per recording database.
const MAX_PLAYBACK_READERS = 16;

// GameReplayDB writes the last move time into completed_at even for active
// games. Prefer the explicit status. With neither column a recorded winner
// still requires terminal verification, but a missing winner is inconclusive.
function completionSql(db: Database.Database) {
  const columns = db.pragma('table_info(games)') as Array<{ name: string }>;
  const names = new Set(columns.map(({ name }) => name.toLowerCase()));
  const legacy = names.has('completed_at')
    ? "NULLIF(completed_at, '') IS NOT NULL"
    : 'CASE WHEN winner IS NOT NULL THEN 1 END';
  const completed = names.has('game_status')
    ? `COALESCE(NULLIF(game_status, '') IN ('completed', 'finished'), ${legacy})`
    : legacy;
  return { completed, timestamp: names.has('completed_at') ? 'completed_at' : 'NULL' };
}

function summaryColumns(db: Database.Database): string {
  const { timestamp, completed } = completionSql(db);
  return `
        game_id as gameId,
        board_type as boardType,
        num_players as numPlayers,
        winner,
        total_moves as totalMoves,
        total_turns as totalTurns,
        created_at as createdAt,
        ${timestamp} as completedAt,
        ${completed} as completed,
        source,
        termination_reason as terminationReason,
        duration_ms as durationMs`;
}

type SummaryRow = Omit<SelfPlayGameSummary, 'completed'> & { completed: number | null };

function gameSummary(row: SummaryRow): SelfPlayGameSummary {
  return { ...row, completed: row.completed === null ? null : row.completed === 1 };
}

// Compact starts record activity but omit the controller. The generic
// deserializer treats active seats as human, which would make imported
// bots with no account look like deleted people. Only fill missing types
// when the archive identifies every seat as AI, even after a swap.
function replayStart(game: SelfPlayGameDetail): unknown {
  const start = game.initialState as SerializedGameState;
  if (
    !Array.isArray(start.players) ||
    game.players.length !== game.numPlayers ||
    !start.players.every((p) =>
      game.players.some((row) => row.playerNumber === p.playerNumber && row.playerType === 'ai')
    )
  )
    return start;

  return {
    ...start,
    players: start.players.map((p) => (p.type === undefined ? { ...p, type: 'ai' } : p)),
  };
}

/**
 * Service for querying self-play game databases.
 */
export class SelfPlayGameService {
  private dbCache = new Map<string, { db: Database.Database; dev: bigint; ino: bigint }>();

  private getDb(dbPath: string, cache = true): Database.Database {
    // An archive can be atomically replaced. The open SQLite handle still
    // refers to the old inode, even when the file name and size are unchanged.
    const cached = this.dbCache.get(dbPath);
    let file: fs.BigIntStats | undefined;
    try {
      file = fs.statSync(dbPath, { bigint: true });
    } catch {
      // Discard an unreachable reader before reporting the missing archive.
    }
    if (cached) {
      if (file && file.dev === cached.dev && file.ino === cached.ino) {
        // Map insertion order tracks playback visits only, never discovery scans.
        if (cache) {
          this.dbCache.delete(dbPath);
          this.dbCache.set(dbPath, cached);
        }
        return cached.db;
      }
      this.dbCache.delete(dbPath);
      try {
        cached.db.close();
      } catch {
        // Best-effort cleanup of replaced database reader.
      }
    }
    if (!file) throw new Error(`Database not found: ${dbPath}`);

    const db = new Database(dbPath, { readonly: true });
    if (cache) {
      this.dbCache.set(dbPath, { db, dev: file.dev, ino: file.ino });
      if (this.dbCache.size > MAX_PLAYBACK_READERS) {
        const oldest = this.dbCache.entries().next();
        if (!oldest.done) {
          const [key, reader] = oldest.value;
          this.dbCache.delete(key);
          try {
            reader.db.close();
          } catch {
            // Best-effort cleanup of evicted database reader.
          }
        }
      }
    }
    return db;
  }

  /**
   * Close all open database connections.
   */
  closeAll(): void {
    const entries = Array.from(this.dbCache.values());
    this.dbCache.clear();
    for (const { db } of entries) {
      try {
        db.close();
      } catch {
        // Best-effort cleanup so one failing handle cannot leak remaining readers.
      }
    }
  }

  /**
   * List available game databases in a directory.
   */
  listDatabases(rootDir: string): DatabaseInfo[] {
    const results: DatabaseInfo[] = [];

    const searchPaths = [
      path.join(rootDir, 'data', 'games'),
      path.join(rootDir, 'ai-service', 'logs', 'cmaes'),
      path.join(rootDir, 'ai-service', 'data', 'games'),
    ];

    for (const searchPath of searchPaths) {
      if (!fs.existsSync(searchPath)) continue;

      this.findDatabasesRecursive(searchPath, results, 7);
    }

    return results;
  }

  private findDatabasesRecursive(dir: string, results: DatabaseInfo[], maxDepth: number): void {
    if (maxDepth <= 0) return;

    try {
      const entries = fs.readdirSync(dir, { withFileTypes: true });

      for (const entry of entries) {
        const fullPath = path.join(dir, entry.name);

        if (entry.isDirectory()) {
          this.findDatabasesRecursive(fullPath, results, maxDepth - 1);
        } else if (entry.name === 'games.db' || entry.name.endsWith('.db')) {
          // Scanning a directory must not pin every file in the playback cache.
          let db: Database.Database | undefined;
          try {
            db = this.getDb(fullPath, false);
            const countResult = db.prepare('SELECT COUNT(*) as count FROM games').get() as {
              count: number;
            };

            // Skip empty databases so the sandbox self-play browser only shows
            // databases that contain at least one recorded game. This keeps the
            // dropdown tidy when old runs created placeholder DBs with no data.
            if (!countResult.count || countResult.count <= 0) {
              continue;
            }

            const firstGame = db
              .prepare('SELECT created_at FROM games ORDER BY created_at LIMIT 1')
              .get() as
              | {
                  created_at: string;
                }
              | undefined;

            results.push({
              path: fullPath,
              name: path.relative(process.cwd(), fullPath),
              gameCount: countResult.count,
              createdAt: firstGame?.created_at ?? null,
            });
          } catch {
            // Skip invalid databases
          } finally {
            if (db && db !== this.dbCache.get(fullPath)?.db) db.close();
          }
        }
      }
    } catch {
      // Skip directories we can't read
    }
  }

  /**
   * List games from a specific database.
   */
  listGames(dbPath: string, options: GameListOptions = {}): SelfPlayGameSummary[] {
    const db = this.getDb(dbPath);

    let sql = `
      SELECT
        ${summaryColumns(db)}
      FROM games
      WHERE 1=1
    `;
    const params: unknown[] = [];

    if (options.boardType) {
      sql += ' AND board_type = ?';
      params.push(options.boardType);
    }

    if (options.numPlayers !== undefined) {
      sql += ' AND num_players = ?';
      params.push(options.numPlayers);
    }

    if (options.source) {
      sql += ' AND source = ?';
      params.push(options.source);
    }

    if (options.hasWinner !== undefined) {
      sql += options.hasWinner ? ' AND winner IS NOT NULL' : ' AND winner IS NULL';
    }

    // Batch recordings can share a timestamp. Keep page boundaries
    // independent of which index SQLite uses for that archive.
    sql += ' ORDER BY created_at DESC, game_id DESC';

    if (options.limit !== undefined) {
      if (!Number.isSafeInteger(options.limit) || options.limit < 0) {
        throw new RangeError(`Invalid limit: ${options.limit}`);
      }
    }
    if (options.offset !== undefined) {
      if (!Number.isSafeInteger(options.offset) || options.offset < 0) {
        throw new RangeError(`Invalid offset: ${options.offset}`);
      }
    }

    if (options.limit === 0) {
      return [];
    }

    if (options.limit !== undefined) {
      sql += ' LIMIT ?';
      params.push(options.limit);
    } else if (options.offset) {
      // SQLite requires a LIMIT before OFFSET. A negative limit is unbounded.
      sql += ' LIMIT -1';
    }

    if (options.offset) {
      sql += ' OFFSET ?';
      params.push(options.offset);
    }

    return (db.prepare(sql).all(...params) as SummaryRow[]).map(gameSummary);
  }

  /**
   * Get a single game with full details.
   */
  getGame(dbPath: string, gameId: string): SelfPlayGameDetail | null {
    const db = this.getDb(dbPath);

    // A recorder can commit between SELECTs. Read one snapshot, then release
    // it before decompressing the opening or decoding the move history.
    const rows = db.transaction(() => this.readGameRows(db, gameId))();
    if (!rows) return null;
    const { game, stateRow, moves, players } = rows;

    let initialState: unknown = null;
    if (stateRow) {
      const parsed = parseRecordingJson(
        gameId,
        'initial state',
        stateRow.initial_state_json,
        Boolean(stateRow.compressed)
      );
      if (!isRecord(parsed)) {
        throw new SelfPlayRecordDamagedError(gameId, 'initial state');
      }
      const raw = parsed as Partial<SerializedGameState>;
      if (raw.board?.stacks) raw.board.stacks = reverseStackOrder(raw.board.stacks);
      initialState = raw;
    }

    const parsedMoves: SelfPlayMove[] = moves.map((m) => ({
      moveNumber: m.moveNumber,
      turnNumber: m.turnNumber,
      player: m.player,
      phase: m.phase,
      moveType: m.moveType,
      move: parseRecordingMove(gameId, m),
      thinkTimeMs: m.thinkTimeMs,
      engineEval: m.engineEval,
    }));

    return {
      ...gameSummary(game),
      initialState,
      moves: parsedMoves,
      players,
    };
  }

  private readGameRows(db: Database.Database, gameId: string) {
    // Get game summary
    const game = db
      .prepare(
        `
      SELECT
        ${summaryColumns(db)}
      FROM games
      WHERE game_id = ?
    `
      )
      .get(gameId) as SummaryRow | undefined;

    if (!game) return null;

    // Get initial state
    const stateRow = db
      .prepare(
        `
      SELECT initial_state_json, compressed
      FROM game_initial_state
      WHERE game_id = ?
    `
      )
      .get(gameId) as { initial_state_json: string | Buffer; compressed: number } | undefined;

    // Get moves
    const moves = db
      .prepare(
        `
      SELECT
        move_number as moveNumber,
        turn_number as turnNumber,
        player,
        phase,
        move_type as moveType,
        move_json as moveJson,
        think_time_ms as thinkTimeMs,
        engine_eval as engineEval
      FROM game_moves
      WHERE game_id = ?
      ORDER BY move_number
    `
      )
      .all(gameId) as StoredMoveRow[];

    // Get players
    const players = db
      .prepare(
        `
      SELECT
        player_number as playerNumber,
        player_type as playerType,
        ai_type as aiType,
        ai_difficulty as aiDifficulty,
        ai_profile_id as aiProfileId,
        final_eliminated_rings as finalEliminatedRings,
        final_territory_spaces as finalTerritorySpaces
      FROM game_players
      WHERE game_id = ?
      ORDER BY player_number
    `
      )
      .all(gameId) as SelfPlayPlayer[];

    return { game, stateRow, moves, players };
  }

  /**
   * Get game state at a specific move number.
   * Move zero means the initial state. Python's first stored row can be
   * numbered zero or one. Never substitute a snapshot for a missing ply.
   * Importers that already read the detail must replay that snapshot, even
   * if the archive was replaced before verification.
   */
  getStateAtMove(
    dbPath: string,
    gameId: string,
    moveNumber: number,
    game = this.getGame(dbPath, gameId)
  ): GameState | null {
    if (
      !game?.initialState ||
      game.gameId !== gameId ||
      !Number.isSafeInteger(moveNumber) ||
      moveNumber < 0 ||
      moveNumber > game.moves.length
    )
      return null;
    try {
      return replayRecordedActions(
        {
          ...game,
          initialState: replayStart(game),
          rows: game.moves,
          moves: game.moves.map((row) => row.move),
          // Require a terminal match if the archive cannot establish status.
          completed:
            game.completed === undefined ? Boolean(game.completedAt) : game.completed !== false,
        },
        moveNumber
      );
    } catch (error) {
      logger.warn('Failed strict self-play replay', { gameId, moveNumber, error });
      return null;
    }
  }

  /**
   * Get aggregate statistics for a database. byWinner separates player wins
   * (p1, p2, ...) from completed games with no winner (draw) and recordings
   * marked unfinished, even with a provisional winner. Archives without
   * completion columns retain the historical draw bucket for missing winners.
   * Empty buckets are omitted.
   */
  getStats(dbPath: string): {
    totalGames: number;
    byBoardType: Record<string, number>;
    byNumPlayers: Record<number, number>;
    byWinner: Record<string, number>;
    avgMoves: number;
    avgDuration: number | null;
  } {
    const db = this.getDb(dbPath);

    // Every breakdown must describe the same set of recorded games.
    return db.transaction(() => this.readStats(db))();
  }

  private readStats(db: Database.Database) {
    const byBoard = db
      .prepare(
        `
      SELECT board_type, COUNT(*) as count
      FROM games
      GROUP BY board_type
    `
      )
      .all() as Array<{ board_type: string; count: number }>;

    const byPlayers = db
      .prepare(
        `
      SELECT num_players, COUNT(*) as count
      FROM games
      GROUP BY num_players
    `
      )
      .all() as Array<{ num_players: number; count: number }>;

    const byWinner = db
      .prepare(
        `
      SELECT
        CASE
          WHEN (${completionSql(db).completed}) = 0 THEN 'unfinished'
          WHEN winner IS NOT NULL THEN 'p' || winner
          ELSE 'draw'
        END as winner_key,
        COUNT(*) as count
      FROM games
      GROUP BY winner_key
    `
      )
      .all() as Array<{ winner_key: string; count: number }>;

    const avgStats = db
      .prepare(
        `
      SELECT
        COUNT(*) as totalGames,
        AVG(total_moves) as avgMoves,
        AVG(duration_ms) as avgDuration
      FROM games
    `
      )
      .get() as { totalGames: number; avgMoves: number | null; avgDuration: number | null };

    return {
      totalGames: avgStats.totalGames,
      byBoardType: Object.fromEntries(byBoard.map((r) => [r.board_type, r.count])),
      byNumPlayers: Object.fromEntries(byPlayers.map((r) => [r.num_players, r.count])),
      byWinner: Object.fromEntries(byWinner.map((r) => [r.winner_key, r.count])),
      avgMoves: avgStats.avgMoves ?? 0,
      avgDuration: avgStats.avgDuration,
    };
  }
}

/**
 * Options for importing a recorded self-play game into the canonical
 * Postgres Game + GameRecord pipeline.
 */
export interface SelfPlayImportOptions {
  dbPath: string;
  gameId: string;
  source?: RecordSource;
  tags?: string[];
}

/**
 * Import a completed self-play game from a SQLite GameReplayDB into the
 * canonical Postgres Game + GameRecord pipeline.
 *
 * This function:
 * - Creates an unrated Game row with AI-only seats.
 * - Persists all recorded moves in the same transaction as the result so
 *   moveData JSON is available to GameRecordRepository.
 * - Checks the recorded outcome, scores and client replay before writing.
 * - Writes finalState/finalScore/outcome/recordMetadata via
 *   GameRecordRepository.saveGameRecord so that JSONL exporters can stream it.
 *
 * Returns the newly created Game.id.
 */
export async function importSelfPlayGameAsGameRecord(
  options: SelfPlayImportOptions,
  serviceOverride?: Pick<SelfPlayGameService, 'getGame' | 'getStateAtMove'>
): Promise<string> {
  const prisma = getDatabaseClient();
  if (!prisma) {
    throw new Error('Database not available');
  }

  const service = serviceOverride ?? getSelfPlayGameService();
  const resolvedDbPath = path.isAbsolute(options.dbPath)
    ? options.dbPath
    : path.join(process.cwd(), options.dbPath);

  const detail = service.getGame(resolvedDbPath, options.gameId);
  if (!detail) {
    throw new Error(`Self-play game ${options.gameId} not found in DB ${resolvedDbPath}`);
  }

  if (detail.completed === false || !detail.completedAt) {
    throw new Error(`Self-play game ${options.gameId} is not completed and cannot be imported`);
  }

  const finalState = service.getStateAtMove(
    resolvedDbPath,
    detail.gameId,
    detail.totalMoves,
    detail
  );
  if (!finalState)
    throw new Error('Self-play replay did not reproduce the recorded terminal result');
  const { finalScore, outcome } = verifiedSelfPlayRecord(detail, finalState);
  const createdAt = new Date(detail.createdAt);
  const endedAt = new Date(detail.completedAt);

  const tagSet = new Set<string>(options.tags ?? []);
  tagSet.add('self_play');
  tagSet.add('import:selfplay_sqlite');
  tagSet.add(`db:${path.basename(resolvedDbPath)}`);
  tagSet.add(`selfplay_game_id:${detail.gameId}`);
  if (detail.source) {
    tagSet.add(`selfplay_source:${detail.source}`);
  }
  if (detail.terminationReason) {
    tagSet.add(`termination:${detail.terminationReason}`);
  }
  if (detail.numPlayers) {
    tagSet.add(`players:${detail.numPlayers}`);
  }
  if (detail.winner !== null && detail.winner !== undefined) {
    tagSet.add(`winner_seat:${detail.winner}`);
  }

  // Resolve the shared AI account before opening the transaction. No importer
  // may publish a result without all its verified replay rows, even on retry.
  const aiUser = await getOrCreateAIUser();
  return prisma.$transaction(async (tx) => {
    const gameId = await GamePersistenceService.createGame(
      {
        boardType: detail.boardType as DomainBoardType,
        maxPlayers: detail.numPlayers,
        timeControl: { type: 'classical', initialTime: 0, increment: 0 },
        isRated: false,
        allowSpectators: true,
      },
      tx
    );
    await GamePersistenceService.insertReplayMoves(tx, gameId, aiUser.id, finalState.moveHistory);
    await gameRecordRepository.saveGameRecord(
      gameId,
      finalState,
      outcome,
      finalScore,
      {
        source: options.source ?? 'self_play',
        sourceId: detail.gameId,
        eligibleForTraining: false,
        tags: Array.from(tagSet),
      },
      tx
    );
    await tx.game.update({
      where: { id: gameId },
      data: {
        status: 'completed' as PrismaGameStatus,
        createdAt,
        startedAt: createdAt,
        endedAt,
        updatedAt: new Date(),
      },
    });
    return gameId;
  });
}

// Singleton instance
let serviceInstance: SelfPlayGameService | null = null;

export function getSelfPlayGameService(): SelfPlayGameService {
  if (!serviceInstance) {
    serviceInstance = new SelfPlayGameService();
  }
  return serviceInstance;
}
