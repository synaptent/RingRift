import { serializableWrite } from '../database/serializableWrite';
import {
  Prisma,
  Game as PrismaGame,
  Move as PrismaMove,
  MoveType as PrismaMoveType,
  GameStatus as PrismaGameStatus,
  BoardType as PrismaBoardType,
} from '@prisma/client';
import type { AIFallbackMeta } from '../../shared/types/websocket';
import { z } from 'zod';
import { isDeepStrictEqual } from 'node:util';
import { matchesCheckpoint } from './checkpointHash';
import { hashGameStateSHA256 } from '../../shared/engine/core';
import { getDatabaseClient } from '../database/connection';
import { withoutBoardListings } from '../utils/boardListings';
import { logger } from '../utils/logger';
import {
  Move,
  MoveType,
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
 * Move data to be persisted
 */
export interface SaveMoveData {
  gameId: string;
  playerId: string;
  moveNumber: number;
  move: Move;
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
    await serializableWrite(prisma, async (tx) => {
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
    await serializableWrite(prisma, async (tx) => {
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
    await serializableWrite(prisma, async (tx) => {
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

  private static moveRows(gameId: string, moves: SaveMoveData[], start: number) {
    return moves.map(({ playerId, move, moveNumber }, i) => {
      if (moveNumber !== start + i + 1 || move.moveNumber !== moveNumber) {
        throw new Error('Non-contiguous move sequence');
      }
      return {
        gameId,
        playerId,
        moveNumber,
        timestamp: move.timestamp,
        moveType: this.mapMoveType(move.type),
        position: JSON.parse(JSON.stringify({ from: move.from, to: move.to })),
        moveData: JSON.parse(JSON.stringify(this.serializeMoveData(move))),
      };
    });
  }

  static async insertReplayMoves(
    tx: Prisma.TransactionClient,
    gameId: string,
    playerId: string,
    history: Move[]
  ): Promise<void> {
    const moves = history.map((move) => ({ gameId, playerId, moveNumber: move.moveNumber, move }));
    const { count } = await tx.move.createMany({ data: this.moveRows(gameId, moves, 0) });
    if (count !== history.length) throw new Error('Incomplete replay import');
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
    restartClock?: RestartClock
  ): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');
    if (!moves.length) throw new Error('Empty turn');
    const start = state.moveHistory.length - moves.length;
    if (start < 0) throw new Error('Non-contiguous move sequence');
    const rows = this.moveRows(gameId, moves, start);
    const snapshot = JSON.parse(this.serializeGameState(state));
    const winnerId =
      state.players.find((p) => p.type === 'human' && p.playerNumber === result?.winner)?.id ??
      null;
    const committed = await serializableWrite(prisma, async (tx) => {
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
      const participants = result
        ? ratedParticipants(existing, winnerId, metadata, result, state)
        : undefined;
      const last = await tx.move.findFirst({
        where: { gameId },
        orderBy: { moveNumber: 'desc' },
      });
      const cursor = last?.moveNumber ?? 0;
      if (cursor === state.moveHistory.length) {
        const saved = await tx.move.findMany({
          where: { gameId, moveNumber: { gt: start } },
          orderBy: { moveNumber: 'asc' },
        });
        if (
          saved.length === rows.length &&
          rows.every(
            (row, i) =>
              saved[i].playerId === row.playerId &&
              isDeepStrictEqual(saved[i].moveData, row.moveData)
          ) &&
          matchesCheckpoint(metadata, state) &&
          metadata._checkpoint === cursor &&
          existing.status === (result ? 'completed' : 'active') &&
          (!result || existing.winnerId === winnerId) &&
          isDeepStrictEqual(
            metadata.result,
            result ? JSON.parse(JSON.stringify(result)) : undefined
          )
        )
          return existing.ratingJob ? participants : undefined;
        throw new Error('Conflicting turn retry');
      }
      if (cursor !== start || existing.status !== 'active') throw new Error('Stale turn');
      assertCurrentPrefix(metadata, state.moveHistory.slice(0, start));
      assertRestartClock(metadata._restartClock, restartClock);
      if (
        metadata._pendingAI ||
        metadata._localOpponents?.some((id: string) => !localOpponents.includes(id))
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
            _internalState: internalState,
            _stateHashVersion: 2,
            _stateHash: hashGameStateSHA256(state),
            _checkpoint: state.moveHistory.length,
            _localOpponents: localOpponents,
            _opponentChanges: metadata._opponentChanges,
            result,
          }),
          ...(result && {
            status: 'completed',
            ...completedRecord(state, result),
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
      // Convert Move to position and moveData as JSON-serializable objects
      const position = JSON.parse(
        JSON.stringify({
          from: data.move.from,
          to: data.move.to,
        })
      );

      // Rich move data for replay and analysis
      const moveData = JSON.parse(JSON.stringify(this.serializeMoveData(data.move)));

      const createData: Prisma.MoveCreateInput = {
        game: { connect: { id: data.gameId } },
        player: { connect: { id: data.playerId } },
        moveNumber: data.moveNumber,
        position: position,
        moveType: this.mapMoveType(data.move.type),
        moveData: moveData,
        timestamp: data.move.timestamp,
      };

      await prisma.move.create({ data: createData });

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
      // Convert Move to position and moveData as JSON-serializable objects
      const position = JSON.parse(
        JSON.stringify({
          from: data.move.from,
          to: data.move.to,
        })
      );

      const moveData = JSON.parse(JSON.stringify(this.serializeMoveData(data.move)));

      const createData: Prisma.MoveCreateInput = {
        game: { connect: { id: data.gameId } },
        player: { connect: { id: data.playerId } },
        moveNumber: data.moveNumber,
        position: position,
        moveType: this.mapMoveType(data.move.type),
        moveData: moveData,
        timestamp: data.move.timestamp,
      };

      await prisma.move.create({ data: createData });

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

      return moves.map((dbMove) => this.deserializeMove(dbMove));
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
        updateData.finalState = this.serializeGameState(finalState);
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

  /**
   * Update the current game state snapshot
   */
  static async updateGameState(gameId: string, gameState: GameState): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      return;
    }

    try {
      // First, read the existing game state to preserve metadata fields
      // (aiOpponents, rulesOptions) that were set at game creation time
      const existingGame = await prisma.game.findUnique({
        where: { id: gameId },
        select: { gameState: true },
      });

      // Extract preserved metadata from existing state
      const existingState =
        typeof existingGame?.gameState === 'string'
          ? JSON.parse(existingGame.gameState)
          : existingGame?.gameState;
      const aiOpponents = existingState?.aiOpponents;
      const rulesOptions = existingState?.rulesOptions;

      // Serialize game state while preserving metadata
      const serialized = this.serializeGameState(gameState);
      const serializedObj = JSON.parse(serialized);

      // Re-add preserved metadata
      if (aiOpponents) serializedObj.aiOpponents = aiOpponents;
      if (rulesOptions) serializedObj.rulesOptions = rulesOptions;

      await prisma.game.update({
        where: { id: gameId },
        data: {
          gameState: JSON.stringify(serializedObj),
          updatedAt: new Date(),
        },
      });
    } catch (error) {
      logger.error('Failed to update game state', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /**
   * Update game state snapshot including internal engine state for crash recovery.
   * This is called after each move to persist state that cannot be reconstructed
   * from move history alone (e.g., decision phase internal flags).
   *
   * This is an async, non-blocking operation. Failures are logged but do not
   * affect gameplay.
   */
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
    const prisma = getDatabaseClient();
    if (!prisma) {
      return;
    }

    try {
      // First, read the existing game state to preserve metadata fields
      // (aiOpponents, rulesOptions) that were set at game creation time
      const existingGame = await prisma.game.findUnique({
        where: { id: gameId },
        select: { gameState: true },
      });

      // Extract preserved metadata from existing state
      const existingState =
        typeof existingGame?.gameState === 'string'
          ? JSON.parse(existingGame.gameState)
          : existingGame?.gameState;
      const aiOpponents = existingState?.aiOpponents;
      const rulesOptions = existingState?.rulesOptions;

      // Serialize with internal state included, preserving metadata
      const serializable = {
        ...gameState,
        ...(gameState.history && { history: withoutBoardListings(gameState.history) }),
        board: {
          ...gameState.board,
          stacks: Array.from(gameState.board.stacks.entries()),
          markers: Array.from(gameState.board.markers.entries()),
          collapsedSpaces: Array.from(gameState.board.collapsedSpaces.entries()),
          territories: Array.from(gameState.board.territories.entries()),
        },
        // Include internal state for crash recovery
        _internalState: internalState,
        // Preserve metadata from game creation
        ...(aiOpponents && { aiOpponents }),
        ...(rulesOptions && { rulesOptions }),
      };

      await prisma.game.update({
        where: { id: gameId },
        data: {
          gameState: JSON.stringify(serializable),
          updatedAt: new Date(),
        },
      });
    } catch (error) {
      logger.error('Failed to update game state with internal state', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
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

  // =====================
  // Private Helper Methods
  // =====================

  /**
   * Map domain MoveType to Prisma MoveType
   */
  private static mapMoveType(type: MoveType): PrismaMoveType {
    // Cast directly since we've aligned the Prisma enum with domain types
    // The Prisma enum now contains all the same values as the domain MoveType
    return type as unknown as PrismaMoveType;
  }

  /**
   * Serialize a Move to rich moveData JSON
   */
  private static serializeMoveData(move: Move): Record<string, unknown> {
    // Keep canonical decision fields, including future optional move metadata.
    return { ...move };
  }

  /**
   * Deserialize a database move record to domain Move
   */
  static deserializeMove(dbMove: PrismaMove): Move {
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
      | Move['to']
      | undefined;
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
      player: (data.player as number | undefined) ?? 0,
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
  private static serializeGameState(state: GameState): string {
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
   * Zod schema for validating deserialized game state structure.
   * Uses passthrough() to allow additional fields for forward compatibility.
   */
  private static readonly GameStateSchema = z
    .object({
      id: z.string(),
      boardType: z.string(),
      numPlayers: z.number(),
      currentPlayer: z.number(),
      currentPhase: z.string(),
      turnNumber: z.number(),
      gameStatus: z.string(),
      board: z
        .object({
          type: z.string(),
          // stacks, markers, collapsedSpaces, territories are arrays (serialized Maps)
          stacks: z.array(z.tuple([z.string(), z.any()])).optional(),
          markers: z.array(z.tuple([z.string(), z.any()])).optional(),
          collapsedSpaces: z.array(z.tuple([z.string(), z.any()])).optional(),
          territories: z.array(z.tuple([z.string(), z.any()])).optional(),
        })
        .passthrough(),
      players: z.array(z.any()),
    })
    .passthrough();

  /**
   * Deserialize GameState from storage with validation.
   * @throws Error if JSON is invalid or doesn't match expected schema
   */
  static deserializeGameState(json: string): GameState {
    let parsed: unknown;
    try {
      parsed = JSON.parse(json);
    } catch (parseError) {
      const message = parseError instanceof Error ? parseError.message : String(parseError);
      logger.error('Failed to parse game state JSON', { error: message, jsonLength: json.length });
      throw new Error(`Invalid game state JSON: ${message}`);
    }

    // Validate basic structure
    const validationResult = this.GameStateSchema.safeParse(parsed);
    if (!validationResult.success) {
      const issues = validationResult.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`);
      logger.error('Game state validation failed', {
        errors: issues,
        parsedKeys: parsed && typeof parsed === 'object' ? Object.keys(parsed) : [],
      });
      throw new Error(`Game state validation failed: ${issues.join(', ')}`);
    }

    const validated = validationResult.data;

    // Reconstruct Maps from serialized arrays.
    // We create a new board object since Zod's types are strict about array vs Map.
    const reconstructedBoard = {
      ...validated.board,
      stacks: Array.isArray(validated.board.stacks)
        ? new Map(validated.board.stacks)
        : (validated.board.stacks ?? new Map()),
      markers: Array.isArray(validated.board.markers)
        ? new Map(validated.board.markers)
        : (validated.board.markers ?? new Map()),
      collapsedSpaces: Array.isArray(validated.board.collapsedSpaces)
        ? new Map(validated.board.collapsedSpaces)
        : (validated.board.collapsedSpaces ?? new Map()),
      territories: Array.isArray(validated.board.territories)
        ? new Map(validated.board.territories)
        : (validated.board.territories ?? new Map()),
    };

    // Cast through unknown since passthrough() preserves additional GameState fields
    // that aren't in our validation schema
    return {
      ...validated,
      board: reconstructedBoard,
    } as unknown as GameState;
  }
}

export default GamePersistenceService;
