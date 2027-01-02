import { gameWrite } from '../database/serializableWrite';
import {
  Prisma,
  Game as PrismaGame,
  Move as PrismaMove,
  GameStatus as PrismaGameStatus,
  BoardType as PrismaBoardType,
} from '@prisma/client';
import type { AIFallbackMeta } from '../../shared/types/websocket';
import { isDeepStrictEqual } from 'node:util';
import { matchesCheckpoint } from './checkpointHash';
import { hashGameStateSHA256 } from '../../shared/engine/core';
import { getDatabaseClient } from '../database/connection';
import { logger } from '../utils/logger';
import {
  Move,
  GameState,
  BoardType,
  TimeControl,
  GameResult,
  GameStatus,
} from '../../shared/types/game';
import { ratedParticipants, ratingSeats } from './ratingEligibility';
import { RatingService, RatingUpdateResult } from './RatingService';
import { getDisplayUsername, isDeletedUserUsername } from '../routes/user';

import { buildGameRecordFields } from './GameRecordRepository';
import {
  readSavedMove,
  readSavedMoves,
  readSavedState,
  savedMoveInput,
  savedMoveRows,
  writeSavedState,
  type SaveMoveData,
} from './savedGame';

export type { SaveMoveData };

export interface RestartClock {
  checkpoint: number;
  playerId: string;
  playerNumber: number;
  timeRemaining: number;
}

// A host may still have the same moves but a balance from before a restart.
function assertRestartClock(saved: unknown, expected: RestartClock | undefined): void {
  if (!isDeepStrictEqual(saved, expected)) throw new Error('Stale restart clock');
}

export interface PendingOpponentDecision {
  checkpoint: number;
  playerId: string;
  offer: AIFallbackMeta & { offerId: string; hostId: string };
}

// A stale host can still have the right action count but a different
// prefix. Modern checkpoints carry the exact moves as well as a board hash.
// Compare JSON values so Date and absent optional properties round-trip.
function assertCurrentPrefix(
  saved: { _checkpoint?: unknown; moveHistory?: unknown },
  history: readonly Move[] | undefined
): void {
  if (saved._checkpoint === undefined) return;
  if (
    !history ||
    saved._checkpoint !== history.length ||
    (saved.moveHistory !== undefined &&
      !isDeepStrictEqual(saved.moveHistory, JSON.parse(JSON.stringify(history))))
  ) {
    throw new Error('Stale game history at checkpoint');
  }
}

// Human games are evaluation holdouts, including wins. Completion must
// never feed the same moves back to the online training endpoint.
function completedRecord(state: GameState, result: GameResult) {
  const humans = state.players.filter((p) => p.type === 'human');
  const human = humans[0];
  const ai = state.players.find((p) => p.type === 'ai');
  const hasLocal = state.players.some(
    (p) => p.type === 'ai' && p.aiProfile?.mode === 'local_heuristic'
  );
  const aiDifficulty = ai?.aiDifficulty ?? ai?.aiProfile?.difficulty;
  return buildGameRecordFields(
    state,
    result.reason === 'game_completed' ? 'draw' : result.reason,
    result.finalScore,
    {
      source: human && ai ? 'human_vs_ai' : 'online_game',
      tags: [state.isRated ? 'rated' : 'unrated', ...(hasLocal ? ['local_opponent'] : [])],
      ...((human || hasLocal) && { eligibleForTraining: false }),
      ...(human &&
        ai && {
          ...(humans.length === 1 && {
            humanPlayer: human.playerNumber,
            humanWon: result.winner === human.playerNumber,
          }),
          ...(!hasLocal && aiDifficulty != null && { aiDifficulty }),
          ...(!hasLocal && ai.aiProfile?.aiType && { aiType: ai.aiProfile.aiType }),
        }),
    }
  );
}

/**
 * Configuration for creating a new game in the database
 */
export interface CreateGameConfig {
  boardType: BoardType;
  maxPlayers: number;
  timeControl: TimeControl;
  isRated: boolean;
  allowSpectators?: boolean;
  rngSeed?: number;
  player1Id?: string;
  player2Id?: string;
  player3Id?: string;
  player4Id?: string;
  initialGameState?: Partial<GameState>;
}

/**
 * Player info returned from game queries, with display name handling for deleted users.
 */
export interface PlayerInfo {
  id: string;
  username: string;
  /** User-friendly display name ("Deleted Player" for anonymized users) */
  displayName: string;
  /** Whether this user has been deleted/anonymized */
  isDeleted: boolean;
}

/**
 * Result of loading a game from the database
 */
export interface LoadedGame {
  game: PrismaGame;
  moves: PrismaMove[];
  players: {
    player1?: PlayerInfo | null;
    player2?: PlayerInfo | null;
    player3?: PlayerInfo | null;
    player4?: PlayerInfo | null;
  };
}

/**
 * Summary of a game for listing purposes
 */
export interface GameSummary {
  id: string;
  boardType: BoardType;
  status: GameStatus;
  playerCount: number;
  maxPlayers: number;
  winnerId?: string | null;
  createdAt: Date;
  endedAt?: Date | null;
  moveCount: number;
}

/**
 * Service for persisting and loading game state to/from the database.
 *
 * This service handles:
 * - Creating new games with initial configuration
 * - Saving moves as they happen (async, non-blocking)
 * - Loading games from storage including move history
 * - Reconstructing game state from moves for replay
 * - Finishing games with final state and result
 *
 * Design decisions:
 * - Prisma client is obtained via getDatabaseClient() for flexibility
 * - All methods are static for ease of use without instance management
 * - Move saving is non-blocking to avoid impacting gameplay
 * - Rich move data is stored in the moveData JSON field
 */
export class GamePersistenceService {
  /** Preserve elapsed time at a clean stop, without appending a move or
   * overwriting the immutable last-move snapshot. The next move consumes it. */
  static async saveRestartClock(
    gameId: string,
    state: GameState,
    clock: RestartClock,
    previous?: RestartClock
  ): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');
    const actor = state.players.find((p) => p.playerNumber === state.currentPlayer);
    if (
      !actor ||
      actor.type !== 'human' ||
      actor.id !== clock.playerId ||
      actor.playerNumber !== clock.playerNumber ||
      state.gameStatus !== 'active' ||
      state.moveHistory.length !== clock.checkpoint ||
      !Number.isFinite(clock.timeRemaining) ||
      clock.timeRemaining < 0 ||
      clock.timeRemaining > actor.timeRemaining
    )
      throw new Error('Invalid clock at shutdown');
    await gameWrite(prisma, gameId, async (tx) => {
      const game = await tx.game.findUniqueOrThrow({
        where: { id: gameId },
        select: {
          status: true,
          gameState: true,
          updatedAt: true,
          player1Id: true,
          player2Id: true,
          player3Id: true,
          player4Id: true,
        },
      });
      const saved =
        typeof game.gameState === 'string' ? JSON.parse(game.gameState) : (game.gameState ?? {});
      const last = await tx.move.findFirst({
        where: { gameId },
        orderBy: { moveNumber: 'desc' },
        select: { moveNumber: true },
      });
      if (
        game.status !== 'active' ||
        saved._pendingAI ||
        saved.result ||
        (last?.moveNumber ?? 0) !== clock.checkpoint ||
        ![game.player1Id, game.player2Id, game.player3Id, game.player4Id].includes(clock.playerId)
      ) {
        throw new Error('Stale game at clock save');
      }
      assertCurrentPrefix(saved, state.moveHistory);
      if (isDeepStrictEqual(saved._restartClock, clock)) return;
      assertRestartClock(saved._restartClock, previous);
      await tx.game.update({
        where: {
          id: gameId,
          status: 'active',
          gameState: { equals: game.gameState ?? Prisma.JsonNull },
        },
        data: {
          gameState: JSON.stringify({ ...saved, _restartClock: clock }),
          // Not a change to the game: one that nobody has played for days
          // must not look recent because someone had it open at the stop.
          updatedAt: game.updatedAt,
        },
      });
    });
  }

  /** An opponent choice is not a rules move. Save it at the existing move
   * boundary so a restart can neither retry nor substitute on the host's behalf. */
  static async saveOpponentDecision(
    gameId: string,
    pending: PendingOpponentDecision,
    action: 'offer' | 'retry' | 'local'
  ): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');
    const { checkpoint, playerId, offer } = pending;
    await gameWrite(prisma, gameId, async (tx) => {
      const game = await tx.game.findUniqueOrThrow({
        where: { id: gameId },
        select: {
          status: true,
          player1Id: true,
          player2Id: true,
          player3Id: true,
          player4Id: true,
          gameState: true,
        },
      });
      const metadata =
        typeof game.gameState === 'string' ? JSON.parse(game.gameState) : (game.gameState ?? {});
      const last = await tx.move.findFirst({
        where: { gameId },
        orderBy: { moveNumber: 'desc' },
        select: { moveNumber: true },
      });
      const calibration = metadata.calibration?.isCalibrationGame === true;
      if (
        game.status !== 'active' ||
        !offer.hostId ||
        // Usually seat 1. Another player answers once that player has left.
        ![game.player1Id, game.player2Id, game.player3Id, game.player4Id].includes(offer.hostId) ||
        (last?.moveNumber ?? 0) !== checkpoint ||
        (metadata._checkpoint !== undefined && metadata._checkpoint !== checkpoint) ||
        metadata._localOpponents?.includes(playerId) ||
        Boolean(offer.retryOnly) !== calibration ||
        (calibration && action === 'local') ||
        (action === 'offer'
          ? metadata._pendingAI !== undefined
          : !isDeepStrictEqual(metadata._pendingAI, pending))
      ) {
        throw new Error('Stale or invalid opponent decision');
      }
      const updated = { ...metadata };
      if (action === 'offer') updated._pendingAI = pending;
      else delete updated._pendingAI;
      if (action === 'local') {
        updated._localOpponents = [...(metadata._localOpponents ?? []), playerId];
        updated._opponentChanges = [
          ...(metadata._opponentChanges ?? []),
          {
            afterMove: checkpoint,
            playerId,
            playerNumber: offer.playerNumber,
            aiTier: offer.aiTier,
            reason: offer.reason,
          },
        ];
      }
      await tx.game.update({
        where: { id: gameId, status: 'active' },
        data: { gameState: JSON.stringify(updated) },
      });
    });
  }

  /**
   * Save what the engine keeps outside the moves, between two turns' commits.
   * Used when a player leaves during someone else's turn (RR-CANON-R185).
   */
  static async saveInternalState(
    gameId: string,
    checkpoint: number,
    internalState: unknown
  ): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');
    await gameWrite(prisma, gameId, async (tx) => {
      const game = await tx.game.findUniqueOrThrow({
        where: { id: gameId },
        select: { status: true, gameState: true },
      });
      const metadata =
        typeof game.gameState === 'string' ? JSON.parse(game.gameState) : (game.gameState ?? {});
      if (game.status !== 'active' || metadata._checkpoint !== checkpoint)
        throw new Error('Stale internal state');
      await tx.game.update({
        where: { id: gameId, status: 'active' },
        data: { gameState: JSON.stringify({ ...metadata, _internalState: internalState }) },
      });
    });
  }

  /**
   * Create a new game record in the database
   */
  static async createGame(
    config: CreateGameConfig,
    transaction?: Prisma.TransactionClient
  ): Promise<string> {
    const prisma = transaction ?? getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      // Build data object with proper Prisma types
      // TimeControl is serialized to JSON for storage
      const data: Prisma.GameCreateInput = {
        boardType: config.boardType as PrismaBoardType,
        maxPlayers: config.maxPlayers,
        timeControl: JSON.parse(JSON.stringify(config.timeControl)) as Prisma.InputJsonValue,
        isRated: config.isRated,
        allowSpectators: config.allowSpectators ?? true,
        status: 'waiting' as PrismaGameStatus,
        gameState: config.initialGameState ? JSON.stringify(config.initialGameState) : '{}',
        ...(config.rngSeed !== undefined && { rngSeed: config.rngSeed }),
        ...(config.player1Id && { player1: { connect: { id: config.player1Id } } }),
        ...(config.player2Id && { player2: { connect: { id: config.player2Id } } }),
        ...(config.player3Id && { player3: { connect: { id: config.player3Id } } }),
        ...(config.player4Id && { player4: { connect: { id: config.player4Id } } }),
      };

      const game = await prisma.game.create({ data });

      logger.info('Game created in database', {
        gameId: game.id,
        boardType: config.boardType,
        maxPlayers: config.maxPlayers,
      });

      return game.id;
    } catch (error) {
      logger.error('Failed to create game in database', {
        error: error instanceof Error ? error.message : String(error),
        config,
      });
      throw error;
    }
  }

  static async insertReplayMoves(
    tx: Prisma.TransactionClient,
    gameId: string,
    playerId: string,
    history: Move[]
  ): Promise<void> {
    const moves = history.map((move) => ({ gameId, playerId, moveNumber: move.moveNumber, move }));
    const { count } = await tx.move.createMany({ data: savedMoveRows(gameId, moves, 0) });
    if (count !== moves.length) throw new Error('Incomplete replay import');
  }

  /** Commit the entire engine transition, including decisions and forced actions.
   * A retry may repeat the identical batch, never overwrite a different history.
   */
  static async commitTurn(
    gameId: string,
    moves: SaveMoveData[],
    state: GameState,
    internalState: unknown,
    localOpponents: string[],
    result?: GameResult,
    restartClock?: RestartClock,
    legacySeatMoves?: readonly number[]
  ): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');
    if (!moves.length) throw new Error('Empty turn');
    const start = state.moveHistory.length - moves.length;
    if (start < 0) throw new Error('Non-contiguous move sequence');
    const rows = savedMoveRows(gameId, moves, start);
    // Capture the submitted turn once. The lock and any rollback retries may
    // outlive the caller's copies of the engine state and controller data.
    const serialized = writeSavedState(state);
    const snapshot = JSON.parse(serialized);
    if (!rows.every((row, i) => isDeepStrictEqual(row.moveData, snapshot.moveHistory[start + i]))) {
      throw new Error('Move batch disagrees with game history');
    }
    const stateHash = hashGameStateSHA256(state);
    const inputs = { internalState, localOpponents, result, restartClock, legacySeatMoves };
    const turn: typeof inputs = JSON.parse(JSON.stringify(inputs));
    const completed = result && completedRecord(state, result);
    const finalState = result && readSavedState(serialized);
    const winnerId =
      state.players.find((p) => p.type === 'human' && p.playerNumber === result?.winner)?.id ??
      null;
    const committed = await gameWrite(prisma, gameId, async (tx) => {
      const existing = await tx.game.findUniqueOrThrow({
        where: { id: gameId },
        select: {
          gameState: true,
          status: true,
          ...ratingSeats,
          winnerId: true,
          ratingJob: { select: { gameId: true } },
        },
      });
      const metadata =
        typeof existing.gameState === 'string'
          ? JSON.parse(existing.gameState)
          : (existing.gameState ?? {});
      const participants = turn.result
        ? ratedParticipants(existing, winnerId, metadata, turn.result, finalState)
        : undefined;
      const last = await tx.move.findFirst({
        where: { gameId },
        orderBy: { moveNumber: 'desc' },
      });
      const cursor = last?.moveNumber ?? 0;
      if (cursor === snapshot.moveHistory.length) {
        const saved = await tx.move.findMany({
          where: { gameId, moveNumber: { gt: start } },
          orderBy: { moveNumber: 'asc' },
        });
        if (
          saved.length === rows.length &&
          rows.every(
            (row, i) =>
              saved[i].playerId === row.playerId &&
              saved[i].moveNumber === row.moveNumber &&
              saved[i].moveType === row.moveType &&
              saved[i].timestamp.getTime() === row.timestamp.getTime() &&
              isDeepStrictEqual(saved[i].position, row.position) &&
              isDeepStrictEqual(saved[i].moveData, row.moveData)
          ) &&
          (metadata.moveHistory === undefined ||
            isDeepStrictEqual(metadata.moveHistory, snapshot.moveHistory)) &&
          matchesCheckpoint(metadata, finalState ?? readSavedState(serialized)) &&
          metadata._checkpoint === cursor &&
          existing.status === (turn.result ? 'completed' : 'active') &&
          (!turn.result || existing.winnerId === winnerId) &&
          isDeepStrictEqual(metadata.result, turn.result)
        )
          return existing.ratingJob ? participants : undefined;
        throw new Error('Conflicting turn retry');
      }
      if (cursor !== start || existing.status !== 'active') throw new Error('Stale turn');
      assertCurrentPrefix(metadata, snapshot.moveHistory.slice(0, start));
      assertRestartClock(metadata._restartClock, turn.restartClock);
      if (
        metadata._pendingAI ||
        metadata._localOpponents?.some((id: string) => !turn.localOpponents.includes(id))
      ) {
        throw new Error('Opponent choice changed before turn commit');
      }
      const { count } = await tx.move.createMany({ data: rows });
      if (count !== rows.length) throw new Error('Incomplete turn');
      await tx.game.update({
        where: { id: gameId },
        data: {
          gameState: JSON.stringify({
            ...snapshot,
            aiOpponents: metadata.aiOpponents,
            calibration: metadata.calibration,
            rulesOptions: metadata.rulesOptions ?? snapshot.rulesOptions,
            _internalState: turn.internalState,
            _stateHashVersion: 2,
            _stateHash: stateHash,
            _checkpoint: snapshot.moveHistory.length,
            // Only the first checkpoint may identify preexisting rows without a seat.
            _legacySeatMoves:
              metadata._checkpoint !== undefined
                ? metadata._legacySeatMoves
                : turn.legacySeatMoves?.length
                  ? turn.legacySeatMoves
                  : undefined,
            _localOpponents: turn.localOpponents,
            _opponentChanges: metadata._opponentChanges,
            result: turn.result,
          }),
          ...(completed && {
            status: 'completed',
            ...completed,
            winnerId,
            ...(participants && { ratingJob: { create: {} } }),
          }),
        },
      });
      return participants;
    });
    if (committed) await this.applyRatings(gameId, winnerId, committed);
  }

  /**
   * Save a move to the database (async, non-blocking)
   *
   * This method saves the move asynchronously to avoid blocking gameplay.
   * Errors are logged but not thrown to prevent gameplay disruption.
   */
  static async saveMove(data: SaveMoveData): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      logger.warn('Database not available for saving move', { gameId: data.gameId });
      return;
    }

    try {
      await prisma.move.create({ data: savedMoveInput(data) });

      logger.debug('Move saved to database', {
        gameId: data.gameId,
        moveNumber: data.moveNumber,
        moveType: data.move.type,
      });
    } catch (error) {
      // Log but don't throw to avoid disrupting gameplay
      logger.error('Failed to save move to database', {
        gameId: data.gameId,
        moveNumber: data.moveNumber,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /**
   * Save a move and return a promise that resolves when complete
   * Use this when you need to ensure the move is persisted
   */
  static async saveMoveSync(data: SaveMoveData): Promise<boolean> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      return false;
    }

    try {
      await prisma.move.create({ data: savedMoveInput(data) });

      return true;
    } catch (error) {
      logger.error('Failed to save move synchronously', {
        gameId: data.gameId,
        moveNumber: data.moveNumber,
        error: error instanceof Error ? error.message : String(error),
      });
      return false;
    }
  }

  /**
   * Format a player from database query to include display name handling.
   * @param player Raw player data from Prisma query
   * @returns PlayerInfo with display name and deleted status, or null
   */
  private static formatPlayer(player: { id: string; username: string } | null): PlayerInfo | null {
    if (!player) {
      return null;
    }
    const isDeleted = isDeletedUserUsername(player.username);
    return {
      id: player.id,
      username: player.username,
      displayName: getDisplayUsername(player.username),
      isDeleted,
    };
  }

  /**
   * Load a game from the database with all moves.
   * Player info includes display names that handle deleted/anonymized users.
   */
  static async loadGame(gameId: string): Promise<LoadedGame | null> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const game = await prisma.game.findUnique({
        where: { id: gameId },
        include: {
          player1: { select: { id: true, username: true } },
          player2: { select: { id: true, username: true } },
          player3: { select: { id: true, username: true } },
          player4: { select: { id: true, username: true } },
          moves: {
            orderBy: { moveNumber: 'asc' },
          },
        },
      });

      if (!game) {
        return null;
      }

      // Format players to include display names, handling deleted users gracefully
      return {
        game,
        moves: game.moves,
        players: {
          player1: this.formatPlayer(game.player1),
          player2: this.formatPlayer(game.player2),
          player3: this.formatPlayer(game.player3),
          player4: this.formatPlayer(game.player4),
        },
      };
    } catch (error) {
      logger.error('Failed to load game from database', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get move history for a game
   */
  static async getGameHistory(gameId: string): Promise<Move[]> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const moves = await prisma.move.findMany({
        where: { gameId },
        orderBy: { moveNumber: 'asc' },
      });

      return moves.map((dbMove) => readSavedMove(dbMove));
    } catch (error) {
      logger.error('Failed to get game history', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Mark a game as completed with final state and result.
   * Also updates player ratings for rated games.
   *
   * @returns Rating update results if ratings were updated, undefined otherwise
   */
  static async finishGame(
    gameId: string,
    winnerId: string | null,
    finalState?: GameState,
    result?: GameResult,
    restartClock?: RestartClock
  ): Promise<{ ratingUpdates?: RatingUpdateResult[] }> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const existingGame = await prisma.game.findUnique({
        where: { id: gameId },
        select: {
          ...ratingSeats,
          gameState: true,
          status: true,
          winnerId: true,
          ratingJob: { select: { gameId: true } },
        },
      });

      if (!existingGame) {
        throw new Error(`Game not found: ${gameId}`);
      }

      const parsedState =
        typeof existingGame.gameState === 'string'
          ? JSON.parse(existingGame.gameState)
          : (existingGame.gameState ?? {});
      const participants = ratedParticipants(
        existingGame,
        winnerId,
        parsedState,
        result,
        finalState
      );
      if (existingGame.status === 'completed') {
        if (
          existingGame.winnerId === winnerId &&
          isDeepStrictEqual(
            parsedState.result,
            result ? JSON.parse(JSON.stringify(result)) : undefined
          )
        )
          return existingGame.ratingJob && participants
            ? this.applyRatings(gameId, winnerId, participants)
            : {};
        throw new Error('Conflicting game completion');
      }

      assertCurrentPrefix(parsedState, finalState?.moveHistory);
      assertRestartClock(parsedState._restartClock, restartClock);
      const updateData: Prisma.GameUpdateInput = {
        status: 'completed' as PrismaGameStatus,
        ...(winnerId && { winner: { connect: { id: winnerId } } }),
        ...(participants && { ratingJob: { create: {} } }),
        endedAt: new Date(),
        updatedAt: new Date(),
      };

      if (finalState && result) {
        Object.assign(updateData, completedRecord(finalState, result));
      } else if (finalState) {
        updateData.finalState = writeSavedState(finalState);
      }
      if (result)
        updateData.gameState = JSON.stringify({
          ...parsedState,
          _pendingAI: undefined,
          _restartClock: undefined,
          result,
        });
      await prisma.game.update({
        // Include the exact stored JSON in the update. Even a consent
        // change without a new move must invalidate this read.
        where: {
          id: gameId,
          status: 'active',
          gameState: { equals: existingGame.gameState ?? Prisma.JsonNull },
        },
        data: updateData,
      });

      logger.info('Game finished', {
        gameId,
        winnerId,
        hasResult: !!result,
        isRated: existingGame.isRated,
      });

      return participants ? this.applyRatings(gameId, winnerId, participants) : {};
    } catch (error) {
      logger.error('Failed to finish game', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  // Enqueue in the same write as the result. A worker can recover after
  // any failure here, including a process exit before the first attempt.
  private static async applyRatings(
    gameId: string,
    winnerId: string | null,
    playerIds: string[]
  ): Promise<{ ratingUpdates?: RatingUpdateResult[] }> {
    try {
      const ratingUpdates = await RatingService.processGameResult(gameId, winnerId, playerIds);
      return ratingUpdates?.length ? { ratingUpdates } : {};
    } catch (error) {
      logger.error('Failed to update ratings after game completion', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
      return {};
    }
  }

  /**
   * Update game status (e.g., waiting -> active)
   */
  static async updateGameStatus(gameId: string, status: GameStatus): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const updateData: Prisma.GameUpdateInput = {
        status: status as PrismaGameStatus,
        updatedAt: new Date(),
        ...(status === 'active' && { startedAt: new Date() }),
      };

      await prisma.game.update({
        where: { id: gameId },
        data: updateData,
      });

      logger.debug('Game status updated', { gameId, status });
    } catch (error) {
      logger.error('Failed to update game status', {
        gameId,
        status,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /** Best-effort legacy snapshot. Active sessions save moves and state together in commitTurn. */
  static async updateGameState(gameId: string, gameState: GameState): Promise<void> {
    return this.writeLegacySnapshot(gameId, gameState);
  }

  /** Legacy snapshot with the supplied internal checks for crash recovery. */
  static async updateGameStateWithInternal(
    gameId: string,
    gameState: GameState,
    internalState: {
      hasPlacedThisTurn?: boolean | undefined;
      mustMoveFromStackKey?: string | undefined;
      chainCaptureState?: unknown;
      pendingTerritorySelfElimination?: boolean | undefined;
      pendingLineRewardElimination?: boolean | undefined;
      swapSidesApplied?: boolean | undefined;
    }
  ): Promise<void> {
    return this.writeLegacySnapshot(gameId, gameState, internalState);
  }

  private static async writeLegacySnapshot(
    gameId: string,
    gameState: GameState,
    internalState?: unknown
  ): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) return;

    try {
      const existing = await prisma.game.findUnique({
        where: { id: gameId },
        select: { gameState: true },
      });
      const stored = existing?.gameState;
      const metadata = typeof stored === 'string' ? JSON.parse(stored) : stored;

      // Preserve the creation settings used by commitTurn. On reload a calibration
      // game must still require the service opponent at the selected difficulty.
      const snapshot = {
        ...gameState,
        ...(metadata?.aiOpponents && { aiOpponents: metadata.aiOpponents }),
        calibration: metadata?.calibration,
        rulesOptions: metadata?.rulesOptions ?? gameState.rulesOptions,
        ...(internalState !== undefined && { _internalState: internalState }),
      };
      await prisma.game.update({
        where: { id: gameId },
        data: {
          gameState: writeSavedState(snapshot),
          updatedAt: new Date(),
        },
      });
    } catch (error) {
      logger.error(
        internalState === undefined
          ? 'Failed to update game state'
          : 'Failed to update game state with internal state',
        { gameId, error: error instanceof Error ? error.message : String(error) }
      );
    }
  }

  /**
   * Get recent games for a user
   */
  static async getUserGames(userId: string, limit = 10): Promise<GameSummary[]> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const games = await prisma.game.findMany({
        where: {
          OR: [
            { player1Id: userId },
            { player2Id: userId },
            { player3Id: userId },
            { player4Id: userId },
          ],
        },
        orderBy: { createdAt: 'desc' },
        take: limit,
        include: {
          _count: {
            select: { moves: true },
          },
        },
      });

      return games.map((game) => ({
        id: game.id,
        boardType: game.boardType as BoardType,
        status: game.status as GameStatus,
        playerCount: [game.player1Id, game.player2Id, game.player3Id, game.player4Id].filter(
          Boolean
        ).length,
        maxPlayers: game.maxPlayers,
        winnerId: game.winnerId,
        createdAt: game.createdAt,
        endedAt: game.endedAt,
        moveCount: game._count.moves,
      }));
    } catch (error) {
      logger.error('Failed to get user games', {
        userId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get active games (for server restart recovery)
   */
  static async getActiveGames(changedSince?: Date): Promise<string[]> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const games = await prisma.game.findMany({
        where: {
          status: 'active' as PrismaGameStatus,
          ...(changedSince && { updatedAt: { gte: changedSince } }),
        },
        select: { id: true },
      });

      return games.map((g) => g.id);
    } catch (error) {
      logger.error('Failed to get active games', {
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Check if a game exists
   */
  static async gameExists(gameId: string): Promise<boolean> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      return false;
    }

    try {
      const game = await prisma.game.findUnique({
        where: { id: gameId },
        select: { id: true },
      });
      return !!game;
    } catch (_error) {
      return false;
    }
  }

  /**
   * Delete a game and all its moves (for cleanup/testing)
   */
  static async deleteGame(gameId: string): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      // Moves will be deleted via cascade
      await prisma.game.delete({
        where: { id: gameId },
      });

      logger.info('Game deleted', { gameId });
    } catch (error) {
      logger.error('Failed to delete game', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  // Reading what is stored. The rules are in savedGame.ts.
  static readonly deserializeSessionMoves = readSavedMoves;
  static readonly deserializeMove = readSavedMove;
  static readonly deserializeGameState = readSavedState;
}

export default GamePersistenceService;
