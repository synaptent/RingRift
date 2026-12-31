/**
 * GameRecordRepository - CRUD operations for game records
 *
 * Provides database access for storing and retrieving completed game records,
 * supporting:
 * - Online game completion storage
 * - Self-play game recording (CMA-ES, soak tests)
 * - Training data export
 * - Replay system data access
 */

import { PrismaClient, Game, BoardType, Prisma } from '@prisma/client';
import type { JsonValue } from '@prisma/client/runtime/client';
import { z } from 'zod';
import { getDatabaseClient } from '../database/connection';
import {
  GameRecord,
  MoveRecord,
  GameRecordMetadata,
  FinalScore,
  GameOutcome,
  RecordSource,
  PlayerRecordInfo,
  gameRecordToJsonlLine,
} from '../../shared/types/gameRecord';
import { replaySeat, verifyHostedHistory } from './hostedHistory';
import { readStoredMove } from '../../shared/replay/storedMove';
import {
  readGameSnapshot,
  removedPlayers,
  replayOpponents,
  replayMetadata,
} from './replayMetadata';
import { GameState } from '../../shared/types/game';
import { withoutBoardListings } from '../utils/boardListings';
import { logger } from '../utils/logger';

// ────────────────────────────────────────────────────────────────────────────
// Types
// ────────────────────────────────────────────────────────────────────────────

export interface GameRecordFilter {
  boardType?: BoardType;
  numPlayers?: number;
  outcome?: GameOutcome;
  source?: RecordSource;
  isRated?: boolean;
  tags?: string[];
  fromDate?: Date;
  toDate?: Date;
  playerId?: string;
  limit?: number;
  offset?: number;
}

export interface GameRecordSummary {
  id: string;
  boardType: BoardType;
  numPlayers: number;
  winner: number | null;
  outcome: GameOutcome;
  totalMoves: number;
  totalDurationMs: number;
  startedAt: Date;
  endedAt: Date;
  source: RecordSource;
}

const savedTime = z.iso.datetime({ offset: true });

/** Some older completed rows have no end time. Use the last recorded activity
 * as a lower bound on duration, or zero when even that time is unknown.
 * The time of an export or a later account update is unrelated to play.
 */
function recordTimes(game: Pick<Game, 'createdAt' | 'startedAt' | 'endedAt' | 'finalState'>) {
  const startedAt = game.startedAt ?? game.createdAt;
  let endedAt = game.endedAt;
  if (!endedAt) {
    const last = savedTime.safeParse(readGameSnapshot(game.finalState).lastMoveAt);
    const at = last.success ? new Date(last.data) : startedAt;
    endedAt = at > startedAt ? at : startedAt;
  }
  return {
    startedAt,
    endedAt,
    totalDurationMs: Math.max(0, endedAt.getTime() - startedAt.getTime()),
  };
}

const recordInclude = {
  moves: {
    orderBy: { moveNumber: 'asc' },
    include: { player: { select: { username: true } } },
  },
  player1: { select: { username: true, rating: true } },
  player2: { select: { username: true, rating: true } },
  player3: { select: { username: true, rating: true } },
  player4: { select: { username: true, rating: true } },
  winner: { select: { username: true } },
} satisfies Prisma.GameInclude;

type GameWithRelations = Prisma.GameGetPayload<{ include: typeof recordInclude }>;

/**
 * JSON-copy a value, writing Maps as plain objects keyed by their keys.
 * A plain JSON copy turns every Map into {}, which stored every finished
 * game's final board (stacks, markers, collapsed spaces, territories) empty.
 */
export function toJsonWithMaps(value: unknown): Prisma.InputJsonValue {
  return JSON.parse(
    JSON.stringify(value, (_key, v: unknown) =>
      v instanceof Map ? Object.fromEntries(v as Map<string, unknown>) : v
    )
  ) as Prisma.InputJsonValue;
}

// A stale result alone does not make a game eligible for replay. Keep
// direct reads and the completed record query on the same set of statuses.
const completedRecordStatuses: readonly Game['status'][] = ['completed', 'finished', 'abandoned'];

function isCompletedGameRecord(
  game: Prisma.GameGetPayload<object> | null
): game is Prisma.GameGetPayload<object> & { finalState: JsonValue; outcome: string } {
  return (
    game !== null &&
    completedRecordStatuses.includes(game.status) &&
    game.finalState != null &&
    game.outcome != null
  );
}

// ────────────────────────────────────────────────────────────────────────────
// Repository
// ────────────────────────────────────────────────────────────────────────────

// Shared with the transaction that commits the last move. A completed row
// must already be a usable record if the API exits immediately after commit.
export function buildGameRecordFields(
  finalState: GameState,
  outcome: GameOutcome,
  finalScore: FinalScore,
  metadata: Partial<GameRecordMetadata> = {}
) {
  const recordMetadata: GameRecordMetadata = {
    recordVersion: '1.0.0',
    createdAt: new Date(),
    source: metadata.source ?? 'online_game',
    tags: metadata.tags ?? [],
    ...(metadata.sourceId !== undefined && { sourceId: metadata.sourceId }),
    ...(metadata.generation !== undefined && { generation: metadata.generation }),
    ...(metadata.candidateId !== undefined && { candidateId: metadata.candidateId }),
    // Human vs AI training metadata (January 2026)
    ...(metadata.humanPlayer !== undefined && { humanPlayer: metadata.humanPlayer }),
    ...(metadata.aiDifficulty !== undefined && { aiDifficulty: metadata.aiDifficulty }),
    ...(metadata.aiType !== undefined && { aiType: metadata.aiType }),
    ...(metadata.humanWon !== undefined && { humanWon: metadata.humanWon }),
    ...(metadata.eligibleForTraining !== undefined && {
      eligibleForTraining: metadata.eligibleForTraining,
    }),
  };

  return {
    finalState: toJsonWithMaps({
      ...finalState,
      ...(finalState.history && { history: withoutBoardListings(finalState.history) }),
    }),
    finalScore: JSON.parse(JSON.stringify(finalScore)),
    outcome,
    recordMetadata: JSON.parse(JSON.stringify(recordMetadata)),
    endedAt: new Date(),
  };
}

export class GameRecordRepository {
  private getDb(): PrismaClient {
    const db = getDatabaseClient();
    if (!db) {
      throw new Error('Database not connected');
    }
    return db;
  }

  /**
   * Save a completed game as a GameRecord.
   *
   * This updates the Game row with:
   * - finalState: Complete GameState snapshot
   * - finalScore: Per-player score breakdown
   * - outcome: How the game ended
   * - recordMetadata: Training pipeline metadata
   */
  async saveGameRecord(
    gameId: string,
    finalState: GameState,
    outcome: GameOutcome,
    finalScore: FinalScore,
    metadata: Partial<GameRecordMetadata> = {},
    transaction?: Prisma.TransactionClient
  ): Promise<void> {
    const db = transaction ?? this.getDb();

    await db.game.update({
      where: { id: gameId },
      data: buildGameRecordFields(finalState, outcome, finalScore, metadata),
    });

    logger.info('Game record saved', { gameId, outcome, source: metadata.source ?? 'online_game' });
  }

  /**
   * Load a complete GameRecord by ID.
   *
   * Returns null if the game doesn't exist or hasn't been completed.
   */
  async getGameRecord(gameId: string): Promise<GameRecord | null> {
    const db = this.getDb();

    const game = await db.game.findUnique({
      where: { id: gameId },
      include: recordInclude,
    });

    // Use type guard to verify the game has complete record data
    if (!isCompletedGameRecord(game)) {
      return null;
    }

    // At this point, TypeScript knows game has the required fields
    await verifyHostedHistory(game, game.moves);
    return this.gameToGameRecord(game);
  }

  private validatePagination(limit?: number, offset?: number): void {
    if (limit !== undefined && (!Number.isInteger(limit) || limit < 0)) {
      throw new RangeError(`Invalid pagination limit: ${String(limit)}`);
    }
    if (offset !== undefined && (!Number.isInteger(offset) || offset < 0)) {
      throw new RangeError(`Invalid pagination offset: ${String(offset)}`);
    }
  }

  /**
   * List game records with optional filtering.
   */
  async listGameRecords(filter: GameRecordFilter = {}): Promise<GameRecordSummary[]> {
    this.validatePagination(filter.limit, filter.offset);
    const db = this.getDb();

    const where = this.buildCompletedGamesWhereClause(filter);

    const games = await db.game.findMany({
      where,
      include: {
        _count: { select: { moves: true } },
        moves: { where: { moveType: 'swap_sides' }, select: { moveNumber: true } },
      },
      orderBy: [{ endedAt: 'desc' }, { id: 'asc' }],
      take: filter.limit ?? 50,
      skip: filter.offset ?? 0,
    });

    return games.map((game) => this.gameToSummary(game));
  }

  /**
   * Export game records as JSONL for training pipelines.
   *
   * Returns an async generator that yields one JSONL line per game.
   */
  async *exportAsJsonl(filter: GameRecordFilter = {}): AsyncGenerator<string> {
    this.validatePagination(filter.limit, filter.offset);
    const db = this.getDb();
    const batchSize = 100;
    const where = this.buildCompletedGamesWhereClause(filter);
    let pageWhere = where;
    let offset = filter.offset ?? 0;
    const hasLimit = typeof filter.limit === 'number';
    let remaining = hasLimit ? (filter.limit as number) : 0;

    while (true) {
      if (hasLimit && remaining <= 0) {
        break;
      }

      const take = hasLimit ? Math.min(batchSize, remaining) : batchSize;

      const games = await db.game.findMany({
        where: pageWhere,
        include: recordInclude,
        orderBy: [{ endedAt: { sort: 'desc', nulls: 'first' } }, { id: 'asc' }],
        take,
        skip: offset,
      });

      for (const game of games) {
        // Use type guard to verify complete record data
        if (isCompletedGameRecord(game)) {
          await verifyHostedHistory(game, game.moves);
          const record = this.gameToGameRecord(game);
          yield gameRecordToJsonlLine(record);

          if (hasLimit) {
            remaining -= 1;
            if (remaining <= 0) {
              return;
            }
          }
        }
      }

      if (games.length < take) break;
      // New completions shift offsets, and retention can remove the last row.
      // Seek by both sort values. PostgreSQL sorts undated games first here.
      const { endedAt, id } = games[games.length - 1];
      offset = 0;
      pageWhere = {
        AND: [
          where,
          {
            OR: [
              { endedAt, id: { gt: id } },
              { endedAt: endedAt === null ? { not: null } : { lt: endedAt } },
            ],
          },
        ],
      };
    }
  }

  /**
   * Count total game records matching filter.
   */
  async countGameRecords(filter: GameRecordFilter = {}): Promise<number> {
    const db = this.getDb();

    const where = this.buildCompletedGamesWhereClause(filter);

    return db.game.count({ where });
  }

  /**
   * Delete old game records for data retention.
   */
  async deleteOldRecords(beforeDate: Date, source?: RecordSource): Promise<number> {
    const db = this.getDb();

    const where: Prisma.GameWhereInput = {
      endedAt: { lt: beforeDate },
      status: { in: ['completed', 'finished', 'abandoned'] },
      finalState: { not: Prisma.AnyNull },
    };

    // Never broaden a scoped cleanup to games from other sources.
    if (source !== undefined) where.recordMetadata = { path: ['source'], equals: source };

    const result = await db.game.deleteMany({ where });
    logger.info('Deleted old game records', {
      deletedCount: result.count,
      beforeDate: beforeDate.toISOString(),
      source,
    });
    return result.count;
  }

  // ────────────────────────────────────────────────────────────────────────
  // Private helpers
  // ────────────────────────────────────────────────────────────────────────

  private buildCompletedGamesWhereClause(filter: GameRecordFilter = {}): Prisma.GameWhereInput {
    const where: Prisma.GameWhereInput = {
      status: { in: [...completedRecordStatuses] },
      finalState: { not: Prisma.AnyNull },
      outcome: { not: null },
    };

    if (filter.boardType) where.boardType = filter.boardType;
    if (filter.numPlayers) where.maxPlayers = filter.numPlayers;
    if (filter.outcome) where.outcome = filter.outcome;
    if (filter.isRated !== undefined) where.isRated = filter.isRated;

    if (filter.fromDate || filter.toDate) {
      const dateFilter: Prisma.DateTimeFilter<'Game'> = {};
      if (filter.fromDate) dateFilter.gte = filter.fromDate;
      if (filter.toDate) dateFilter.lte = filter.toDate;
      where.endedAt = dateFilter;
    }

    if (filter.playerId) {
      where.OR = [
        { player1Id: filter.playerId },
        { player2Id: filter.playerId },
        { player3Id: filter.playerId },
        { player4Id: filter.playerId },
      ];
    }

    if (filter.source !== undefined)
      where.recordMetadata = { path: ['source'], equals: filter.source };
    if (filter.tags?.length)
      where.AND = [{ recordMetadata: { path: ['tags'], array_contains: filter.tags } }];
    return where;
  }

  private gameToGameRecord(game: GameWithRelations): GameRecord {
    const times = recordTimes(game);
    const metadata = (game.recordMetadata ?? {
      recordVersion: '1.0.0',
      createdAt: times.endedAt,
      source: 'online_game' as RecordSource,
      tags: [],
    }) as GameRecordMetadata;

    const players: PlayerRecordInfo[] = [];
    const playerRefs = [game.player1, game.player2, game.player3, game.player4];

    const opponents = replayOpponents(game, game.moves.length);
    const removed = removedPlayers(game);
    for (let i = 0; i < game.maxPlayers; i++) {
      const user = playerRefs[i];
      const opponent = opponents.find((p) => p.playerNumber === i + 1);
      const gone = removed.get(i + 1);
      if (user && opponent) throw new Error('Conflicting replay opponent seat');
      if (user) {
        // Human player
        players.push({
          playerNumber: i + 1,
          username: user.username,
          playerType: 'human',
          ratingBefore: user.rating,
        });
      } else if (gone) {
        players.push({ playerNumber: i + 1, username: gone.username, playerType: 'human' });
      } else {
        players.push(
          opponent ?? { playerNumber: i + 1, username: 'AI Player ' + (i + 1), playerType: 'ai' }
        );
      }
    }

    // Older saves can claim a numbered win after a substitution. Keep the
    // requested tier only on the relevant seat, never as a match result.
    const publicMetadata = { ...metadata };
    if (players.some((p) => p.playerType === 'human')) publicMetadata.eligibleForTraining = false;
    if (opponents.some((p) => p.aiMode === 'local_heuristic')) {
      publicMetadata.eligibleForTraining = false;
      const existingTags = Array.isArray(metadata.tags) ? metadata.tags : [];
      publicMetadata.tags = Array.from(new Set([...existingTags, 'local_opponent']));
      delete publicMetadata.aiType;
      delete publicMetadata.aiDifficulty;
    }

    const ids = [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
    // Foreign keys refer to the original identities even after a pie-rule swap.
    let swapped = false;
    const moves: MoveRecord[] = game.moves.map((move, i) => {
      const record = readStoredMove(
        move,
        i + 1,
        game.maxPlayers,
        replaySeat(ids, move.playerId, swapped)
      );
      if (record.type === 'swap_sides') swapped = true;
      return record;
    });
    const inputs = replayMetadata(game);
    const byName = game.winner ? players.filter((p) => p.username === game.winner?.username) : [];
    const winnerIndex =
      ('result' in inputs ? inputs.result?.winner : undefined) ??
      replaySeat(ids, game.winnerId, swapped) ??
      (byName.length === 1
        ? swapped
          ? 3 - byName[0].playerNumber
          : byName[0].playerNumber
        : undefined);

    const record: GameRecord = {
      id: game.id,
      boardType: game.boardType,
      numPlayers: game.maxPlayers,
      isRated: game.isRated,
      players,
      outcome: game.outcome as GameOutcome,
      finalScore: (('result' in inputs ? inputs.result.finalScore : undefined) ?? {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      }) as FinalScore,
      ...times,
      totalMoves: moves.length,
      moves,
      metadata: publicMetadata,
    };

    // Only add optional fields if they have values
    if (inputs.rngSeed !== undefined) record.rngSeed = inputs.rngSeed;
    if (inputs.rulesOptions) record.rulesOptions = inputs.rulesOptions;
    if (typeof winnerIndex === 'number') record.winner = winnerIndex;

    return record;
  }

  private gameToSummary(
    game: Game & { _count: { moves: number }; moves: { moveNumber: number }[] }
  ): GameRecordSummary {
    const inputs = replayMetadata(game);
    const recorded = 'result' in inputs ? inputs.result.winner : undefined;
    const seat = game.winnerId
      ? [game.player1Id, game.player2Id, game.player3Id, game.player4Id].indexOf(game.winnerId) + 1
      : 0;
    const inferred = seat
      ? game.maxPlayers === 2 && game.moves.length === 1
        ? 3 - seat
        : seat
      : null;
    if (recorded !== undefined && inferred !== null && recorded !== inferred)
      throw new Error('Summary winner disagrees with recorded account');
    const metadata = (game.recordMetadata ?? {}) as Partial<GameRecordMetadata>;

    return {
      id: game.id,
      boardType: game.boardType,
      numPlayers: game.maxPlayers,
      winner: recorded ?? inferred,
      outcome: (game.outcome ?? 'abandonment') as GameOutcome,
      totalMoves: game._count.moves,
      ...recordTimes(game),
      source: metadata.source ?? 'online_game',
    };
  }

  // ────────────────────────────────────────────────────────────────────────────
  // Human vs AI Game Export (January 2026)
  // For review by administrators only. Human games stay out of training.
  // ────────────────────────────────────────────────────────────────────────────

  /** Only spectator-visible review games with a declared mixed roster.
   * Inactive slots beyond maxPlayers say nothing about AI participation.
   * The lobby fills human seats first and AI seats last. */
  private buildHumanVsAiWhereClause(filter: GameRecordFilter = {}): Prisma.GameWhereInput {
    return {
      status: { in: ['completed', 'finished'] },
      allowSpectators: true,
      player1Id: { not: null },
      recordMetadata: { path: ['source'], equals: 'human_vs_ai' },
      AND: [
        this.buildCompletedGamesWhereClause(filter),
        {
          OR: [
            { maxPlayers: 2, player2Id: null },
            { maxPlayers: 3, player3Id: null },
            { maxPlayers: 4, player4Id: null },
          ],
        },
      ],
    };
  }

  /**
   * Count human vs AI games matching the filter.
   */
  async countHumanVsAiGames(filter: GameRecordFilter = {}): Promise<number> {
    const db = this.getDb();
    const where = this.buildHumanVsAiWhereClause(filter);
    return db.game.count({ where });
  }

  /**
   * Export held-out human vs AI games for administrative review only.
   * Each yielded line is a JSON string representing a complete game record.
   */
  async *exportHumanVsAiGamesAsJsonl(
    filter: GameRecordFilter = {}
  ): AsyncGenerator<string, void, unknown> {
    this.validatePagination(filter.limit, filter.offset);
    const db = this.getDb();
    const where = this.buildHumanVsAiWhereClause(filter);
    const limit = filter.limit ?? 500;

    const games = await db.game.findMany({
      where,
      orderBy: [{ endedAt: 'asc' }, { id: 'asc' }],
      skip: filter.offset ?? 0,
      take: limit,
      include: recordInclude,
    });

    for (const game of games) {
      if (!isCompletedGameRecord(game)) {
        continue;
      }

      try {
        await verifyHostedHistory(game, game.moves);
        const record = this.gameToGameRecord(game);
        // This feed is for evaluation. Do not send account details or
        // arbitrary metadata from the original save to the review tool.
        const { recordVersion, createdAt } = record.metadata;
        record.metadata = {
          recordVersion,
          createdAt,
          source: 'human_vs_ai',
          tags: ['evaluation'],
          eligibleForTraining: false,
        };
        record.players = record.players.map((p) =>
          p.playerType === 'human'
            ? {
                playerNumber: p.playerNumber,
                playerType: 'human',
                username: 'Player ' + p.playerNumber,
              }
            : p
        );
        yield gameRecordToJsonlLine(record);
      } catch (error) {
        logger.warn(`[GameRecordRepository] Failed to convert game ${game.id} to record: ${error}`);
      }
    }
  }

  /**
   * Get statistics about human vs AI games.
   */
  async getHumanVsAiStats(fromDate?: Date): Promise<{
    totalGames: number;
    humanWins: number;
    aiWins: number;
    draws: number;
    byBoardType: Record<string, number>;
    latestGameAt: Date | null;
  }> {
    const db = this.getDb();
    const filter: GameRecordFilter = fromDate ? { fromDate } : {};
    const where = this.buildHumanVsAiWhereClause(filter);

    // Get total count
    const totalGames = await db.game.count({ where });

    // Get counts by outcome
    // Human wins = winner is not null (a human player won)
    let humanWins = await db.game.count({
      where: { ...where, winnerId: { not: null } },
    });

    // A removed account clears both the winner and its seat. This
    // filter already requires a human in the first seat and AI in the
    // last, so only an empty middle seat can hide another human.
    const missingSeat = {
      OR: [
        { maxPlayers: 3, player2Id: null },
        { maxPlayers: 4, player2Id: null },
        { maxPlayers: 4, player3Id: null },
      ],
    };
    const decisive = {
      outcome: {
        in: [
          'ring_elimination',
          'territory_control',
          'last_player_standing',
          'timeout',
          'resignation',
        ],
      },
    };
    let aiWins = await db.game.count({
      where: { ...where, winnerId: null, ...decisive, NOT: missingSeat },
    });

    // Tiebreaks are stored as draws. An abandonment can also award
    // a win. Resolve these and missing seats from the recorded result.
    let draws = 0;
    const batchSize = 20;
    let after: string | undefined;
    while (true) {
      const games = await db.game.findMany({
        where: {
          ...where,
          winnerId: null,
          OR: [{ outcome: { in: ['draw', 'abandonment'] } }, { ...decisive, ...missingSeat }],
          ...(after && { id: { gt: after } }),
        },
        select: {
          id: true,
          status: true,
          maxPlayers: true,
          outcome: true,
          gameState: true,
          finalState: true,
        },
        orderBy: { id: 'asc' },
        take: batchSize,
      });
      for (const game of games) {
        try {
          const gameState = readGameSnapshot(game.gameState);
          const finalState = readGameSnapshot(game.finalState);
          const inputs = replayMetadata({ ...game, gameState, finalState });
          const winner = 'result' in inputs ? inputs.result.winner : undefined;
          if (winner == null) {
            if (game.outcome === 'draw') draws++;
            continue;
          }
          // The final roster accounts for seats changed by swap_sides.
          const players = finalState.players ?? gameState.players;
          if (
            Array.isArray(players) &&
            players.some((p) => p?.playerNumber === winner && p.type === 'human')
          )
            humanWins++;
          else aiWins++;
        } catch {
          logger.warn('Cannot classify unreadable review game', { gameId: game.id });
        }
      }
      if (games.length < batchSize) break;
      after = games[games.length - 1].id;
    }

    // Get counts by board type
    const boardTypeCounts = await db.game.groupBy({
      by: ['boardType'],
      where,
      _count: true,
    });
    const byBoardType: Record<string, number> = {};
    for (const item of boardTypeCounts) {
      byBoardType[item.boardType] = item._count;
    }

    // Get latest game timestamp
    const latestGame = await db.game.findFirst({
      where,
      orderBy: [{ endedAt: 'desc' }, { id: 'asc' }],
      select: { endedAt: true },
    });

    return {
      totalGames,
      humanWins,
      aiWins,
      draws,
      byBoardType,
      latestGameAt: latestGame?.endedAt ?? null,
    };
  }
}

// Singleton export
export const gameRecordRepository = new GameRecordRepository();
