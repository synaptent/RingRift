import { isDeepStrictEqual } from 'node:util';
import { personalLobbyRoom, notifyPersonalLobbies } from './personalLobby';
import { Server as SocketIOServer } from 'socket.io';
import { Server as HTTPServer } from 'http';
import { Socket } from 'socket.io';
import { ZodError } from 'zod';
import { getDatabaseClient } from '../database/connection';
import {
  checkChatRateLimit,
  checkMatchmakingRateLimit,
  checkDiagnosticRateLimit,
  sweepExpiredInMemoryRateLimitCounters,
} from './rateLimits';
export { sweepExpiredInMemoryRateLimitCounters, __testInMemoryCounters } from './rateLimits';
import { withDisplayName } from '../utils/deletedUsers';
import { logger } from '../utils/logger';
import { PlayerChoiceResponse, GameState } from '../../shared/types/game';
import { GameSaveError } from '../game/GameSaveError';
import { isBeatenSeat } from '../game/seatStatus';
import { GameSessionManager } from '../game/GameSessionManager';
import type { RulesResult } from '../game/RulesBackendFacade';
import { config } from '../config';
import {
  WebSocketPayloadSchemas,
  PlayerMovePayload,
  ChatMessagePayload,
} from '../../shared/validation/websocketSchemas';
import {
  WebSocketErrorCode,
  WebSocketErrorPayload,
  ClientToServerEvents,
  ServerToClientEvents,
  DiagnosticPongPayload,
  ChatMessagePersisted,
} from '../../shared/types/websocket';
import { webSocketConnectionsGauge } from '../utils/rulesParityMetrics';
import { getMetricsService } from '../services/MetricsService';
import { verifyToken, validateUser } from '../middleware/auth';
import {
  type PlayerConnectionState,
  markConnected,
  markDisconnectedExpired,
  markDisconnectedPendingReconnect,
} from '../../shared/stateMachines/connection';
import { type ChatMessageDTO, getChatPersistenceService } from '../services/ChatPersistenceService';
import { getRematchService, type RematchRequestDTO } from '../services/RematchService';
import { rematchSetup } from '../services/rematchSetup';
import { generateGameSeed } from '../../shared/utils/rng';
import { SOCKET_PING_INTERVAL_MS } from '../../shared/utils/socketTimings';
import { PersistentMatchmakingService } from '../services/PersistentMatchmakingService';
import { toClientState } from '../game/clientState';
import { sendGameState } from '../game/sendGameState';
import { playsOnAfterDeparture } from '../../shared/engine/departures';

/**
 * Extract only the keys from ServerToClientEvents that have defined (non-optional) handlers.
 * This ensures generic emit helpers work correctly with TypeScript's Parameters<> utility.
 */
type DefinedServerEvent = {
  [K in keyof ServerToClientEvents]-?: ServerToClientEvents[K] extends (...args: infer _A) => void
    ? K
    : never;
}[keyof ServerToClientEvents];

export interface AuthenticatedSocket extends Socket<ClientToServerEvents, ServerToClientEvents> {
  userId?: string;
  username?: string;
  gameId?: string;
  joiningGames?: Map<string, symbol>;
  leavingGame?: Promise<void>;
}

const seatSelection = {
  player1Id: true,
  player2Id: true,
  player3Id: true,
  player4Id: true,
} as const;

function socketPlayer(socket: AuthenticatedSocket) {
  return { id: socket.userId ?? '', username: socket.username ?? '' };
}

function announceReconnection(socket: AuthenticatedSocket, gameId: string, playerNumber: number) {
  socket.to(gameId).emit('player_reconnected', {
    type: 'player_reconnected',
    data: { gameId, player: socketPlayer(socket), playerNumber },
    timestamp: new Date().toISOString(),
  });
}

function chatPayload(messageRow: ChatMessageDTO): ChatMessagePersisted {
  const { id, gameId, userId, username, message, createdAt } = messageRow;
  return { id, gameId, userId, username, message, createdAt: createdAt.toISOString() };
}

export class WebSocketServer {
  private io: SocketIOServer<ClientToServerEvents, ServerToClientEvents>;
  private draining = false;
  private shutdownPromise?: Promise<void>;
  private cleanupTimer?: NodeJS.Timeout;
  private resumeTimer?: NodeJS.Timeout;
  private gameRooms: Map<string, Set<string>> = new Map();
  private userSockets: Map<string, string> = new Map();
  private sessionManager: GameSessionManager;
  private matchmakingService: PersistentMatchmakingService;
  private static LOBBY_ROOM = 'lobby';

  // Track users who have disconnected but might reconnect
  // Key: `${gameId}:${userId}`, Value: { timeout, playerNumber, gameId, userId }
  private pendingReconnections: Map<
    string,
    {
      timeout: NodeJS.Timeout;
      playerNumber: number;
      gameId: string;
      userId: string;
      /** The sockets that asked for the game, if the first one asked in time. */
      returning?: Set<AuthenticatedSocket>;
    }
  > = new Map();

  /**
   * Diagnostic view of per-player connection state for each game. This is
   * keyed by `${gameId}:${userId}` and is primarily used for tests and
   * incident debugging rather than gameplay logic.
   */
  private readonly playerConnectionStates = new Map<string, PlayerConnectionState>();

  constructor(httpServer: HTTPServer) {
    // Align WebSocket CORS with the HTTP API CORS configuration. Prefer an
    // explicit CLIENT_URL, then fall back to CORS_ORIGIN (used by Express),
    // then the first entry in ALLOWED_ORIGINS, and finally the Vite dev
    // origin http://localhost:5173. This avoids local dev failures where the
    // Socket.IO layer only allowed http://localhost:3000.
    const allowedOrigin = config.server.websocketOrigin;

    this.io = new SocketIOServer<ClientToServerEvents, ServerToClientEvents>(httpServer, {
      cors: {
        origin: allowedOrigin,
        methods: ['GET', 'POST'],
        credentials: true,
      },
      transports: ['websocket', 'polling'],
      // Align Socket.IO ping timeout with the configured reconnection window
      // so clients that lose connectivity are detected within the same
      // timeframe used by our server-side reconnection grace period.
      pingTimeout: config.server.wsReconnectionTimeoutMs,
      // The page counts on this rhythm to tell a quiet game from a dead server.
      pingInterval: SOCKET_PING_INTERVAL_MS,
    });

    this.sessionManager = new GameSessionManager(this.io, this.userSockets);
    this.matchmakingService = new PersistentMatchmakingService(this);

    this.setupMiddleware();
    this.setupEventHandlers();

    // P2 FIX: Periodic cleanup of stale connection state entries to prevent memory leaks.
    // Runs every 5 minutes and removes entries for games that no longer exist.
    this.startStaleEntryCleanup();
  }

  /**
   * Start periodic cleanup of stale connection state entries.
   * P2 FIX: Prevents memory leak from playerConnectionStates and pendingReconnections
   * maps accumulating entries for completed/removed games.
   */
  private startStaleEntryCleanup(): void {
    const CLEANUP_INTERVAL_MS = 5 * 60 * 1000; // 5 minutes

    this.cleanupTimer = setInterval(() => {
      sweepExpiredInMemoryRateLimitCounters();
      let cleanedConnectionStates = 0;
      let cleanedPendingReconnections = 0;

      // Clean up playerConnectionStates for games that no longer exist
      for (const key of this.playerConnectionStates.keys()) {
        const gameId = key.split(':')[0];
        if (gameId && !this.sessionManager.hasSession(gameId)) {
          this.playerConnectionStates.delete(key);
          cleanedConnectionStates++;
        }
      }

      // Clean up pendingReconnections for games that no longer exist
      for (const [key, pending] of this.pendingReconnections.entries()) {
        if (!this.sessionManager.hasSession(pending.gameId)) {
          clearTimeout(pending.timeout);
          this.pendingReconnections.delete(key);
          cleanedPendingReconnections++;
        }
      }

      if (cleanedConnectionStates > 0 || cleanedPendingReconnections > 0) {
        logger.info('Cleaned up stale WebSocket state entries', {
          cleanedConnectionStates,
          cleanedPendingReconnections,
          remainingConnectionStates: this.playerConnectionStates.size,
          remainingPendingReconnections: this.pendingReconnections.size,
        });
      }
    }, CLEANUP_INTERVAL_MS);
    // Don't keep the process alive just for cleanup (unref absent under Jest fake timers)
    this.cleanupTimer.unref?.();
  }

  /**
   * After a restart, unfinished games go on by their clocks even if nobody opens
   * them again. Players get the usual time to return first, so that the restart
   * costs them nothing. Several hosts share out the games by connection, so none
   * of them can tell which unopened games are its own.
   */
  public scheduleUnfinishedGames(
    delayMs = config.server.wsReconnectionTimeoutMs,
    attempts = 10
  ): void {
    if (this.draining || attempts <= 0 || config.app.topology !== 'single') return;
    this.resumeTimer = setTimeout(() => {
      void this.sessionManager
        .resumeUnfinishedGames()
        .catch((error: unknown) => {
          logger.error('Could not look for unfinished games', {
            error: error instanceof Error ? error.message : String(error),
          });
          return 1;
        })
        .then((failed) => {
          if (failed) this.scheduleUnfinishedGames(60_000, attempts - 1);
        });
    }, delayMs);
    this.resumeTimer.unref?.();
  }

  /** Socket.IO owns the attached HTTP listener. Closing HTTP first would
   * wait indefinitely for upgraded connections. A transport close lets
   * clients reconnect automatically after a restart. */
  public shutdown(): Promise<void> {
    if (this.shutdownPromise) return this.shutdownPromise;
    this.draining = true;
    if (this.cleanupTimer) clearInterval(this.cleanupTimer);
    if (this.resumeTimer) clearTimeout(this.resumeTimer);
    for (const { timeout } of this.pendingReconnections.values()) clearTimeout(timeout);
    this.pendingReconnections.clear();
    this.shutdownPromise = this.closeHost();
    return this.shutdownPromise;
  }

  private async closeHost(): Promise<void> {
    // The process exits as soon as this ends. A failure in one part must not
    // cut off another, above all the saving of running clocks.
    const results = await Promise.allSettled([
      this.sessionManager.shutdown(),
      this.matchmakingService.shutdown(),
      new Promise<void>((resolve, reject) => {
        void this.io.close((err) => (err ? reject(err) : resolve())).catch(reject);
      }),
    ]);
    this.userSockets.clear();
    this.gameRooms.clear();
    this.playerConnectionStates.clear();
    const [first, ...others] = results.filter((result) => result.status === 'rejected');
    // The caller logs the failure thrown here, so log the others now.
    for (const { reason } of others) logger.error('Part of the shutdown failed', { error: reason });
    if (first) throw first.reason;
  }

  private setupMiddleware() {
    // Authentication middleware
    this.io.use(async (socket: AuthenticatedSocket, next) => {
      try {
        // SECURITY: Reject tokens in query string to prevent leakage via logs,
        // browser history, and referrer headers. Tokens must be sent via auth object.
        if (socket.handshake.query.token) {
          logger.warn('WebSocket connection rejected: token in query string', {
            socketId: socket.id,
          });
          const payload: WebSocketErrorPayload = {
            type: 'error',
            code: 'ACCESS_DENIED',
            message: 'Tokens must not be sent in query string. Use auth object instead.',
          };
          socket.emit('error', payload);
          return next(new Error('Token in query string is not allowed'));
        }

        const rawToken =
          socket.handshake.auth && (socket.handshake.auth as Record<string, unknown>).token;

        if (!rawToken || typeof rawToken !== 'string') {
          const payload: WebSocketErrorPayload = {
            type: 'error',
            code: 'ACCESS_DENIED',
            message: 'Authentication token required',
          };
          socket.emit('error', payload);
          return next(new Error('Authentication token required'));
        }

        let decoded;
        try {
          decoded = verifyToken(rawToken);
        } catch (err) {
          logger.warn('WebSocket JWT verification failed', {
            error: err instanceof Error ? err.message : String(err),
            socketId: socket.id,
          });

          const payload: WebSocketErrorPayload = {
            type: 'error',
            code: 'ACCESS_DENIED',
            message: 'Authentication failed',
          };
          socket.emit('error', payload);

          return next(new Error('Authentication failed'));
        }

        try {
          const user = await validateUser(decoded.userId, decoded.tokenVersion);

          socket.userId = user.id;
          socket.username = user.username;

          logger.info('WebSocket authenticated', {
            userId: user.id,
            username: user.username,
            socketId: socket.id,
            connectionId: socket.id,
          });

          next();
        } catch (err) {
          logger.warn('WebSocket auth user validation failed', {
            error: err instanceof Error ? err.message : String(err),
            socketId: socket.id,
            userId: decoded.userId,
          });

          const payload: WebSocketErrorPayload = {
            type: 'error',
            code: 'ACCESS_DENIED',
            message: 'Authentication failed',
          };
          socket.emit('error', payload);

          return next(new Error('Authentication failed'));
        }
      } catch (error) {
        logger.error('WebSocket authentication middleware threw unexpectedly', {
          error: error instanceof Error ? error.message : String(error),
          socketId: socket.id,
        });
        const payload: WebSocketErrorPayload = {
          type: 'error',
          code: 'ACCESS_DENIED',
          message: 'Authentication failed',
        };
        socket.emit('error', payload);
        next(new Error('Authentication failed'));
      }
    });
  }

  private setupEventHandlers() {
    this.io.on('connection', (socket: AuthenticatedSocket) => {
      // Track active WebSocket connections for Prometheus metrics.
      // We update both the legacy gauge and the MetricsService for consistency.
      webSocketConnectionsGauge.inc();
      getMetricsService().incWebSocketConnections();

      logger.info('WebSocket connected', {
        userId: socket.userId,
        username: socket.username,
        socketId: socket.id,
        connectionId: socket.id,
      });

      // Store user socket mapping
      if (socket.userId) {
        this.userSockets.set(socket.userId, socket.id);
      }

      // Join game room
      socket.on('join_game', async (data: unknown) => {
        try {
          const { gameId } = WebSocketPayloadSchemas.join_game.parse(data);
          await this.handleJoinGame(socket, gameId);
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'join_game', error);
            return;
          }

          const message = error instanceof Error ? error.message : String(error);

          if (message === 'Game not found') {
            this.emitError(socket, 'GAME_NOT_FOUND', 'Game not found', 'join_game');
          } else if (message === 'Access denied') {
            this.emitError(
              socket,
              'ACCESS_DENIED',
              'You are not allowed to join this game',
              'join_game'
            );
          } else {
            logger.error('Error joining game', {
              gameId: socket.gameId,
              socketId: socket.id,
              userId: socket.userId,
              error: error instanceof Error ? error.message : String(error),
            });
            this.emitError(socket, 'INTERNAL_ERROR', 'Failed to join game', 'join_game');
          }
        }
      });

      // Leave game room
      socket.on('leave_game', async (data: unknown) => {
        try {
          const { gameId } = WebSocketPayloadSchemas.leave_game.parse(data);
          await this.leaveGame(socket, gameId);
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'leave_game', error);
            return;
          }
          logger.error('Error leaving game', {
            gameId: socket.gameId,
            socketId: socket.id,
            userId: socket.userId,
            error: error instanceof Error ? error.message : String(error),
          });
          this.emitError(socket, 'INTERNAL_ERROR', 'Failed to leave game', 'leave_game');
        }
      });

      // Lobby subscription handlers
      socket.on('lobby:subscribe', () => {
        socket.join(WebSocketServer.LOBBY_ROOM);
        if (socket.userId) socket.join(personalLobbyRoom(socket.userId));
        logger.info('Client subscribed to lobby updates', {
          socketId: socket.id,
          userId: socket.userId,
        });
      });

      socket.on('lobby:unsubscribe', () => {
        socket.leave(WebSocketServer.LOBBY_ROOM);
        if (socket.userId) socket.leave(personalLobbyRoom(socket.userId));
        logger.info('Client unsubscribed from lobby updates', {
          socketId: socket.id,
          userId: socket.userId,
        });
      });

      // A leave can arrive while the rating query is pending.
      let searchRequest = 0;
      socket.on('matchmaking:join', async (data: unknown) => {
        try {
          const payload = WebSocketPayloadSchemas['matchmaking:join'].parse(data);
          const request = ++searchRequest;

          if (!socket.userId) {
            this.emitError(
              socket,
              'ACCESS_DENIED',
              'Authentication required to join matchmaking',
              'matchmaking:join'
            );
            return;
          }

          // Rate limit matchmaking join attempts to prevent queue flooding
          const allowed = await checkMatchmakingRateLimit(socket);
          if (!allowed) {
            this.emitError(
              socket,
              'RATE_LIMITED',
              'Too many matchmaking attempts. Please wait before trying again.',
              'matchmaking:join'
            );
            return;
          }

          // Get user rating from database with timeout protection.
          // Falls back to default rating (1200) if DB is slow or unavailable.
          const DB_QUERY_TIMEOUT_MS = 5000;
          const prisma = getDatabaseClient();
          let rating = 1200; // Default rating

          if (prisma) {
            const DB_QUERY_TIMED_OUT = Symbol('db_query_timed_out');
            let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
            try {
              const timeoutPromise = new Promise<typeof DB_QUERY_TIMED_OUT>((resolve) => {
                timeoutHandle = setTimeout(() => resolve(DB_QUERY_TIMED_OUT), DB_QUERY_TIMEOUT_MS);
              });
              const queryPromise = prisma.user.findUnique({
                where: { id: socket.userId },
                select: { rating: true },
              });

              const user = await Promise.race([queryPromise, timeoutPromise]);
              if (user === DB_QUERY_TIMED_OUT) {
                logger.warn('Matchmaking DB query timed out, using default rating', {
                  userId: socket.userId,
                  timeoutMs: DB_QUERY_TIMEOUT_MS,
                });
              } else if (typeof user?.rating === 'number' && Number.isFinite(user.rating)) {
                rating = user.rating;
              }
            } catch (dbError) {
              logger.warn('Matchmaking DB query failed, using default rating', {
                userId: socket.userId,
                error: dbError instanceof Error ? dbError.message : String(dbError),
              });
            } finally {
              if (timeoutHandle !== undefined) {
                clearTimeout(timeoutHandle);
              }
            }
          }

          if (request !== searchRequest || socket.connected === false) return;
          await this.matchmakingService.addToQueue(
            socket.userId,
            socket.id,
            payload.preferences,
            rating
          );

          logger.info('User joined matchmaking queue', {
            userId: socket.userId,
            preferences: payload.preferences,
          });
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'matchmaking:join', error);
            return;
          }

          logger.error('Failed to join matchmaking queue', {
            userId: socket.userId,
            error: error instanceof Error ? error.message : String(error),
          });
          this.emitError(
            socket,
            'INTERNAL_ERROR',
            'Failed to join matchmaking queue',
            'matchmaking:join'
          );
        }
      });

      socket.on('matchmaking:leave', async () => {
        if (socket.userId) {
          searchRequest++;
          try {
            await this.matchmakingService.removeFromQueue(socket.userId, socket.id);
          } catch (error) {
            logger.warn('Queue cancellation failed', { error });
            this.emitError(
              socket,
              'INTERNAL_ERROR',
              'Queue cancellation could not be confirmed.',
              'matchmaking:leave'
            );
            return;
          }
          logger.info('User left matchmaking queue', { userId: socket.userId });
        }
      });

      socket.on('ai_fallback_response', async (data: unknown) => {
        const parsed = WebSocketPayloadSchemas.ai_fallback_response.safeParse(data);
        if (!parsed.success || !socket.userId || socket.gameId !== parsed.data.gameId) {
          this.emitError(
            socket,
            'ACCESS_DENIED',
            'Invalid opponent response',
            'ai_fallback_response'
          );
          return;
        }
        const { gameId, offerId, action } = parsed.data;
        const userId = socket.userId;
        try {
          await this.sessionManager.withGameLock(gameId, async () => {
            const session = this.sessionManager.getSession(gameId);
            if (!session || !(await session.respondToAIFallback(userId, offerId, action))) {
              this.emitError(
                socket,
                'ACCESS_DENIED',
                'Opponent offer expired or unavailable',
                'ai_fallback_response'
              );
            }
          });
        } catch (err) {
          logger.error('Failed to resume AI turn', { gameId, err });
          this.emitError(
            socket,
            'INTERNAL_ERROR',
            'Unable to resume AI turn',
            'ai_fallback_response'
          );
        }
      });

      // Handle player moves (geometry-based)
      socket.on('player_move', async (data: unknown) => {
        try {
          const payload = WebSocketPayloadSchemas.player_move.parse(data);
          await this.handlePlayerMove(socket, payload);
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'player_move', error);
            return;
          }

          const message = error instanceof Error ? error.message : String(error);

          if (error instanceof GameSaveError) return; // The session notified the entire room.
          if (message === 'Database not available') {
            logger.error('Error handling player move (database not available)', {
              gameId: socket.gameId,
              socketId: socket.id,
              userId: socket.userId,
              error: error instanceof Error ? error.message : String(error),
            });
            getMetricsService().recordMoveRejected('db_unavailable');
            this.emitError(socket, 'INTERNAL_ERROR', 'Unable to process move', 'player_move');
          } else if (message === 'Game not found') {
            getMetricsService().recordMoveRejected('game_not_found');
            this.emitError(socket, 'GAME_NOT_FOUND', 'Game not found', 'player_move');
          } else if (message === 'Game is not active') {
            getMetricsService().recordMoveRejected('game_not_active');
            this.emitError(socket, 'INTERNAL_ERROR', 'Game is not active', 'player_move');
          } else if (
            message === 'Spectators cannot make moves' ||
            message === 'Current socket user is not a player in this game' ||
            message === 'Not in game room'
          ) {
            getMetricsService().recordMoveRejected('authz');
            this.emitError(
              socket,
              'ACCESS_DENIED',
              'You are not allowed to make moves in this game',
              'player_move'
            );
          } else if (
            message === 'Invalid move position payload' ||
            message === 'Move destination is required'
          ) {
            getMetricsService().recordMoveRejected('invalid_payload');
            this.emitError(socket, 'INVALID_PAYLOAD', 'Invalid move payload', 'player_move');
          } else {
            // Default: treat as a rules-engine rejection of an illegal move.
            logger.warn('Engine rejected move', {
              socketId: socket.id,
              userId: socket.userId,
              gameId: socket.gameId,
              message,
            });
            getMetricsService().recordMoveRejected('rules_invalid');
            this.emitError(
              socket,
              'MOVE_REJECTED',
              'Move was not valid in the current game state',
              'player_move'
            );
          }
        }
      });

      // Handle canonical Move selection by id. This allows clients to:
      //   1. Fetch legal moves via game_state.validMoves (including advanced
      //      decision phases such as line_processing / territory_processing),
      //   2. Choose a Move.id on the client,
      //   3. Send { gameId, moveId } to have the backend resolve and apply
      //      the selected Move via GameEngine.makeMoveById.
      socket.on('player_move_by_id', async (data: unknown) => {
        try {
          const payload = WebSocketPayloadSchemas.player_move_by_id.parse(data);
          await this.handlePlayerMoveById(socket, payload);
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'player_move_by_id', error);
            return;
          }

          const message = error instanceof Error ? error.message : String(error);

          if (error instanceof GameSaveError) return; // The session notified the entire room.
          if (message === 'Database not available') {
            logger.error('Error handling player move by id (database not available)', {
              gameId: socket.gameId,
              socketId: socket.id,
              userId: socket.userId,
              error: error instanceof Error ? error.message : String(error),
            });
            getMetricsService().recordMoveRejected('db_unavailable');
            this.emitError(
              socket,
              'INTERNAL_ERROR',
              'Unable to process move selection',
              'player_move_by_id'
            );
          } else if (message === 'Game not found') {
            getMetricsService().recordMoveRejected('game_not_found');
            this.emitError(socket, 'GAME_NOT_FOUND', 'Game not found', 'player_move_by_id');
          } else if (message === 'Game is not active') {
            getMetricsService().recordMoveRejected('game_not_active');
            this.emitError(socket, 'INTERNAL_ERROR', 'Game is not active', 'player_move_by_id');
          } else if (
            message === 'Spectators cannot make moves' ||
            message === 'Current socket user is not a player in this game' ||
            message === 'Not in game room'
          ) {
            getMetricsService().recordMoveRejected('authz');
            this.emitError(
              socket,
              'ACCESS_DENIED',
              'You are not allowed to make moves in this game',
              'player_move_by_id'
            );
          } else {
            // Default: treat as a rules-engine rejection of an illegal move selection.
            logger.warn('Engine rejected move by id', {
              socketId: socket.id,
              userId: socket.userId,
              gameId: socket.gameId,
              message,
            });
            getMetricsService().recordMoveRejected('rules_invalid');
            this.emitError(
              socket,
              'MOVE_REJECTED',
              'Move selection was not valid in the current game state',
              'player_move_by_id'
            );
          }
        }
      });

      // Handle chat messages
      socket.on('chat_message', async (data: unknown) => {
        try {
          const payload = WebSocketPayloadSchemas.chat_message.parse(data);
          await this.handleChatMessage(socket, payload);
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'chat_message', error);
            return;
          }

          const message = error instanceof Error ? error.message : String(error);

          if (message === 'User not in game room') {
            // Authorization invariant: only sockets that have successfully joined
            // the game room (via join_game) may send chat messages for that game.
            this.emitError(
              socket,
              'ACCESS_DENIED',
              'You are not allowed to chat in this game',
              'chat_message'
            );
          } else {
            logger.error('Error handling chat message', {
              socketId: socket.id,
              userId: socket.userId,
              gameId: socket.gameId,
              error: message,
            });
            this.emitError(socket, 'INVALID_PAYLOAD', 'Invalid chat message', 'chat_message');
          }
        }
      });

      // Lightweight diagnostic ping/pong channel used by load tests.
      // This is intentionally transport-only and does not touch game
      // state, the rules engine, or the database.
      socket.on('diagnostic:ping', (data: unknown) => {
        // Rate limit to prevent abuse while allowing legitimate load testing
        if (!checkDiagnosticRateLimit(socket)) {
          this.emitError(
            socket,
            'RATE_LIMITED',
            'Too many diagnostic pings. Please slow down.',
            'diagnostic:ping'
          );
          return;
        }

        try {
          const payload = WebSocketPayloadSchemas['diagnostic:ping'].parse(data);

          // Echo the payload back with a server-side timestamp so clients
          // (including k6) can compute round-trip latency.
          const pongPayload: DiagnosticPongPayload = {
            timestamp: payload.timestamp,
            serverTimestamp: new Date().toISOString(),
            ...(payload.vu !== undefined && { vu: payload.vu }),
            ...(typeof payload.sequence === 'number' && { sequence: payload.sequence }),
          };

          socket.emit('diagnostic:pong', pongPayload);
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'diagnostic:ping', error);
            return;
          }

          logger.warn('Error handling diagnostic:ping', {
            socketId: socket.id,
            userId: socket.userId,
            gameId: socket.gameId,
            error: error instanceof Error ? error.message : String(error),
          });

          this.emitError(
            socket,
            'INVALID_PAYLOAD',
            'Invalid diagnostic ping payload',
            'diagnostic:ping'
          );
        }
      });

      // Handle player choice responses
      socket.on('player_choice_response', (data: unknown) => {
        try {
          const response = WebSocketPayloadSchemas.player_choice_response.parse(
            data
          ) as PlayerChoiceResponse<unknown>;

          const gameId = socket.gameId;
          if (!gameId) {
            throw new Error('player_choice_response received without an active gameId');
          }

          const session = this.sessionManager.getSession(gameId);
          if (!session) {
            throw new Error(`No active session found for gameId=${gameId}`);
          }

          // Game-level authorization: ensure that the responding socket
          // belongs to the human player associated with response.playerNumber.
          const gameState = session.getGameState();

          if (gameState.gameStatus !== 'active') {
            throw new Error('Game is not active');
          }

          // Spectator enforcement: strictly reject choice responses from spectators
          if (socket.userId && gameState.spectators.includes(socket.userId)) {
            throw new Error('Spectators cannot respond to player choices');
          }

          const player = gameState.players.find((p) => p.playerNumber === response.playerNumber);

          if (!player || player.type !== 'human' || player.id !== socket.userId) {
            throw new Error('Current socket user is not the player for this choice');
          }

          if (!session.getInteractionHandler().handleChoiceResponse(response, socket.id)) {
            this.emitError(
              socket,
              'CHOICE_REJECTED',
              'This reply does not match your current choice.',
              'player_choice_response'
            );
          }
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'player_choice_response', error);
            return;
          }

          const message = error instanceof Error ? error.message : String(error);

          if (message === 'Spectators cannot respond to player choices') {
            this.emitError(
              socket,
              'ACCESS_DENIED',
              'Spectators cannot respond to player choices',
              'player_choice_response'
            );
          } else if (
            message === 'Game is not active' ||
            message.startsWith('playerNumber mismatch for choice') ||
            message.startsWith('Invalid selectedOption for choice')
          ) {
            this.emitError(
              socket,
              'CHOICE_REJECTED',
              'Choice response was not valid for the current game state',
              'player_choice_response'
            );
          } else if (message === 'Current socket user is not the player for this choice') {
            this.emitError(
              socket,
              'CHOICE_REJECTED',
              'You are not allowed to respond to this choice',
              'player_choice_response'
            );
          } else if (message.includes('No active session found')) {
            this.emitError(socket, 'GAME_NOT_FOUND', 'Game not found', 'player_choice_response');
          } else {
            logger.error('Error handling player_choice_response', {
              socketId: socket.id,
              userId: socket.userId,
              gameId: socket.gameId,
              error: error instanceof Error ? error.message : String(error),
            });
            this.emitError(
              socket,
              'INTERNAL_ERROR',
              'Invalid choice response',
              'player_choice_response'
            );
          }
        }
      });

      // Handle rematch requests
      socket.on('rematch_request', async (data: unknown) => {
        try {
          const payload = WebSocketPayloadSchemas.rematch_request.parse(data);

          if (!socket.userId) {
            this.emitError(socket, 'ACCESS_DENIED', 'User not authenticated', 'rematch_request');
            return;
          }

          const rematchService = getRematchService();
          const result = await rematchService.createRematchRequest(payload.gameId, socket.userId);

          if (!result.success || !result.request) {
            this.emitError(
              socket,
              'INVALID_PAYLOAD',
              result.error || 'Failed to create rematch request',
              'rematch_request'
            );
            return;
          }

          // Broadcast to all players in the game room
          this.io.to(payload.gameId).emit('rematch_requested', this.rematchPayload(result.request));

          logger.info('Rematch request broadcast', {
            requestId: result.request.id,
            gameId: payload.gameId,
            requesterId: socket.userId,
          });
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'rematch_request', error);
            return;
          }

          logger.error('Error handling rematch_request', {
            socketId: socket.id,
            userId: socket.userId,
            error: error instanceof Error ? error.message : String(error),
          });
          this.emitError(
            socket,
            'INTERNAL_ERROR',
            'Failed to process rematch request',
            'rematch_request'
          );
        }
      });

      // Handle rematch responses (accept/decline)
      socket.on('rematch_respond', async (data: unknown) => {
        try {
          const payload = WebSocketPayloadSchemas.rematch_respond.parse(data);

          if (!socket.userId) {
            this.emitError(socket, 'ACCESS_DENIED', 'User not authenticated', 'rematch_respond');
            return;
          }

          const rematchService = getRematchService();

          if (payload.accept) {
            // Accept rematch - creates a new game
            const result = await rematchService.acceptRematch(
              payload.requestId,
              socket.userId,
              async (originalGameId, prisma) => {
                // Use the same transaction that claims the rematch.
                const originalGame = await prisma.game.findUnique({
                  where: { id: originalGameId },
                  select: {
                    boardType: true,
                    maxPlayers: true,
                    timeControl: true,
                    gameState: true,
                    isRated: true,
                    allowSpectators: true,
                    ...seatSelection,
                  },
                });

                if (!originalGame) {
                  throw new Error('Original game not found');
                }

                // Create new game with swapped player positions (for fairness)
                const newGame = await prisma.game.create({
                  data: {
                    boardType: originalGame.boardType,
                    maxPlayers: originalGame.maxPlayers,
                    timeControl: originalGame.timeControl ?? {
                      initialTime: 300000,
                      increment: 5000,
                    },
                    isRated: originalGame.isRated,
                    allowSpectators: originalGame.allowSpectators,
                    status: 'waiting',
                    gameState: rematchSetup(originalGame),
                    rngSeed: generateGameSeed(),
                    player1Id: originalGame.player2Id, // Swap first two players
                    player2Id: originalGame.player1Id,
                    player3Id: originalGame.player3Id,
                    player4Id: originalGame.player4Id,
                  },
                });

                return newGame.id;
              }
            );

            if (!result.success || !result.request) {
              this.emitError(
                socket,
                'INVALID_PAYLOAD',
                result.error || 'Failed to accept rematch',
                'rematch_respond'
              );
              return;
            }

            // Broadcast response to all players in the original game room
            this.io.to(result.request.gameId).emit('rematch_response', {
              requestId: payload.requestId,
              gameId: result.request.gameId,
              status: 'accepted' as const,
              ...(result.newGameId ? { newGameId: result.newGameId } : {}),
            });

            logger.info('Rematch accepted', {
              requestId: payload.requestId,
              accepterId: socket.userId,
              newGameId: result.newGameId,
            });
          } else {
            // Decline rematch
            const result = await rematchService.declineRematch(payload.requestId, socket.userId);

            if (!result.success || !result.request) {
              this.emitError(
                socket,
                'INVALID_PAYLOAD',
                result.error || 'Failed to decline rematch',
                'rematch_respond'
              );
              return;
            }

            // Broadcast decline to all players
            this.io.to(result.request.gameId).emit('rematch_response', {
              requestId: payload.requestId,
              gameId: result.request.gameId,
              status: 'declined' as const,
            });

            logger.info('Rematch declined', {
              requestId: payload.requestId,
              declinerId: socket.userId,
            });
          }
        } catch (error) {
          if (error instanceof ZodError) {
            this.handleWebSocketValidationError(socket, 'rematch_respond', error);
            return;
          }

          logger.error('Error handling rematch_respond', {
            socketId: socket.id,
            userId: socket.userId,
            error: error instanceof Error ? error.message : String(error),
          });
          this.emitError(
            socket,
            'INTERNAL_ERROR',
            'Failed to process rematch response',
            'rematch_respond'
          );
        }
      });

      // Handle disconnection
      socket.on('disconnect', () => {
        this.handleDisconnect(socket);
      });
    });
  }

  private emitError(
    socket: AuthenticatedSocket,
    code: WebSocketErrorCode,
    message: string,
    event?: string
  ): void {
    logger.warn('WebSocket error', {
      code,
      event,
      socketId: socket.id,
      userId: socket.userId,
      gameId: socket.gameId,
    });

    const payload: WebSocketErrorPayload = {
      type: 'error',
      code,
      message,
      ...(event ? { event } : {}),
    };

    socket.emit('error', payload);
  }

  private handleWebSocketValidationError(
    socket: AuthenticatedSocket,
    eventName: string,
    error: unknown
  ) {
    logger.warn('Rejected WebSocket payload due to validation error', {
      eventName,
      socketId: socket.id,
      userId: socket.userId,
      gameId: socket.gameId,
      error: error instanceof Error ? { name: error.name, message: error.message } : error,
    });

    this.emitError(socket, 'INVALID_PAYLOAD', 'Invalid payload', eventName);
  }

  /** Reconstruct missed presence events only for the joining socket.
   * Reading another seat's deadline must never renew its grace period. */
  private sendPendingAbsences(socket: AuthenticatedSocket, gameId: string, state: GameState): void {
    if (state.gameStatus !== 'active') return;
    const now = Date.now();
    for (const player of state.players) {
      if (player.type !== 'human' || player.id === socket.userId) continue;
      const key = `${gameId}:${player.id}`;
      const presence = this.playerConnectionStates.get(key);
      if (
        presence?.kind !== 'disconnected_pending_reconnect' ||
        presence.deadlineAt <= now ||
        !this.pendingReconnections.has(key)
      )
        continue;
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: {
          gameId,
          player: withDisplayName({ id: player.id, username: player.username }),
          reconnectionWindowMs: presence.deadlineAt - now,
        },
        timestamp: new Date(now).toISOString(),
      });
    }
  }

  /**
   * The move already owns the game lock. A returning opponent can see the
   * same public board as the room, but only the deciding seat gets a prompt.
   * A preview continues through the lock, carrying its presence delivery status.
   */
  private async resumePendingChoice(
    socket: AuthenticatedSocket,
    gameId: string,
    isCurrent: () => boolean = () => true
  ) {
    const userId = socket.userId;
    const switching = () => !!socket.gameId && socket.gameId !== gameId;
    if (!userId) return false;
    const session = this.sessionManager.getSession(gameId);
    if (!session) return false;
    const handler = session.getInteractionHandler();
    if (!handler?.pendingForPlayer || handler.getPendingCount?.() === 0) return false;
    const state = session.getGameState();
    if (state.gameStatus !== 'active' || state.spectators.includes(userId)) return false;
    const seat = state.players.find((p) => p.id === userId && p.type === 'human');
    if (!seat) return false;
    const key = `${gameId}:${userId}`;
    const grace = this.pendingReconnections.get(key);
    const number = seat.playerNumber;
    const withinGrace = () => {
      const presence = this.playerConnectionStates.get(key);
      return (
        grace?.playerNumber === number &&
        this.pendingReconnections.get(key) === grace &&
        presence?.kind === 'disconnected_pending_reconnect' &&
        presence.deadlineAt > Date.now()
      );
    };

    // An expired window may already have abandonment queued behind this move.
    // A first-time decider has no window and still needs the prompt to unblock it.
    const canResume = () =>
      grace
        ? withinGrace()
        : !this.pendingReconnections.has(key) &&
          this.playerConnectionStates.get(key)?.kind !== 'disconnected_expired';
    if (!canResume()) return false;
    let pending = handler.pendingForPlayer(number);
    let decider = number;
    let deciderId = userId;
    const watching = !pending;
    if (watching) {
      // Only restore a previously connected seat, never a new join or viewer.
      if (!grace || switching()) return false;
      for (const other of state.players) {
        if (other.type !== 'human' || other.playerNumber === number) continue;
        pending = handler.pendingForPlayer(other.playerNumber);
        if (pending) {
          decider = other.playerNumber;
          deciderId = other.id;
          break;
        }
      }
    }
    if (!pending || pending.choice.gameId !== gameId || pending.choice.playerNumber !== decider)
      return false;
    const choiceId = pending.choice.id;

    // An observer can wait for the lock. A deciding player switching back
    // needs the prompt to release that lock, so verify their seat here.
    const maySwitch = () =>
      !!socket.gameId &&
      !watching &&
      (!!socket.leavingGame || this.gameRooms.get(socket.gameId)?.has(socket.id));
    const verifySeat = async () => {
      if (switching() && !maySwitch()) return false;
      const game = await getDatabaseClient()?.game.findUnique({
        where: { id: gameId },
        select: { status: true, ...seatSelection },
      });
      if (game?.status !== 'active') return false;
      const seats = [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
      return (
        (watching ? seats.includes(userId) : seats[number - 1] === userId) &&
        isCurrent() &&
        canResume() &&
        !socket.disconnected &&
        socket.userId === userId &&
        (!switching() || maySwitch())
      );
    };
    const needsSeatCheck = watching || switching();
    if (needsSeatCheck && !(await verifySeat())) return false;

    // The session, seat or outstanding decision can change across the awaits.
    const readPreview = () => {
      const current = this.sessionManager.getSession(gameId);
      const latest = current === session ? session.getGameState() : undefined;
      const live =
        current?.getInteractionHandler() === handler
          ? handler.pendingForPlayer(decider)
          : undefined;
      if (
        !isCurrent() ||
        socket.disconnected ||
        socket.userId !== userId ||
        latest?.gameStatus !== 'active' ||
        latest.spectators.includes(userId) ||
        !latest.players.some(
          (p) => p.id === userId && p.type === 'human' && p.playerNumber === number
        ) ||
        !live ||
        live.choice.id !== choiceId ||
        live.choice.gameId !== gameId ||
        live.choice.playerNumber !== decider ||
        !canResume() ||
        (watching &&
          !latest.players.some(
            (p) => p.type === 'human' && p.playerNumber === decider && p.id === deciderId
          ))
      )
        return;
      return { latest, live };
    };

    const alreadyJoined = this.gameRooms.get(gameId)?.has(socket.id) || socket.rooms?.has(gameId);
    if (!alreadyJoined) await socket.join(gameId);
    let preview;
    try {
      // An earlier room may have registered while the adapter subscribed.
      if (!needsSeatCheck && switching() && !(await verifySeat())) return false;
      preview = readPreview();
      while (preview && socket.gameId && socket.gameId !== gameId) {
        if (!maySwitch()) return false;
        const previous = socket.gameId;
        await (socket.leavingGame ?? this.leaveGame(socket, previous));
        if (socket.gameId === previous) return false;
        preview = readPreview();
      }
      if (!preview) return false;
      this.trackGameRoom(socket, gameId);
    } finally {
      if (!alreadyJoined && !this.gameRooms.get(gameId)?.has(socket.id)) await socket.leave(gameId);
    }
    const { latest, live } = preview;
    this.userSockets.set(userId, socket.id);
    const reconnect = this.pendingReconnections.get(key);
    if (reconnect) {
      clearTimeout(reconnect.timeout);
      this.pendingReconnections.delete(key);
      getMetricsService().recordWebsocketReconnection('success');
      announceReconnection(socket, gameId, number);
    }
    const previous = this.playerConnectionStates.get(key);
    this.playerConnectionStates.set(key, markConnected(gameId, userId, number, previous));
    const intermediate = live.intermediateState ?? latest;
    sendGameState(socket, {
      type: 'game_update',
      data: {
        gameId,
        gameState: toClientState(intermediate),
        validMoves: [],
      },
      timestamp: new Date().toISOString(),
    });
    this.renewReconnectionWindows(socket, gameId, latest, previous?.kind !== 'connected');
    this.sendPendingAbsences(socket, gameId, latest);
    // The choice can expire between the preview and the final deadline check.
    // The seat has already joined, so only refresh its settled board in that case.
    if (watching || !handler.resumeChoice(number, live.choice.id, socket.id)) {
      return this.observePreview(socket, gameId, !!reconnect);
    }
    return true;
  }

  // Subscribe synchronously after sending the preview, before yielding to the
  // owning move. Only suppress updates actually sent to this socket.
  private observePreview(socket: AuthenticatedSocket, gameId: string, announced: boolean) {
    const sent: { state?: GameState; result?: boolean; offer?: string } = {};
    const remember = (
      event: string,
      message: { gameId?: string; id?: string; data?: { gameId: string; gameState: GameState } }
    ) => {
      if (event === 'game_state' && message?.data?.gameId === gameId) {
        sent.state = message.data.gameState;
      } else if (event === 'game_over' && message?.data?.gameId === gameId) {
        sent.result = true;
      } else if (event === 'rematch_requested' && message?.gameId === gameId && message.id) {
        sent.offer = message.id;
      }
    };
    socket.onAnyOutgoing?.(remember);
    return { announced, sent, stop: () => socket.offAnyOutgoing?.(remember) };
  }

  private rematchPayload(request: RematchRequestDTO) {
    return {
      id: request.id,
      gameId: request.gameId,
      requesterId: request.requesterId,
      requesterUsername: request.requesterUsername,
      expiresAt: request.expiresAt.toISOString(),
    };
  }

  private trackGameRoom(socket: AuthenticatedSocket, gameId: string) {
    // Map insertion order is request order. Only a successful join supersedes
    // earlier requests. A denied or still-pending one cannot evict a player.
    const joins = socket.joiningGames;
    if (joins?.has(gameId)) {
      for (const earlier of joins.keys()) {
        if (earlier === gameId) break;
        this.cancelJoin(socket, earlier);
      }
    }
    socket.gameId = gameId;
    if (!this.gameRooms.has(gameId)) this.gameRooms.set(gameId, new Set());
    this.gameRooms.get(gameId)?.add(socket.id);
  }

  private cancelJoin(socket: AuthenticatedSocket, gameId: string) {
    socket.joiningGames?.delete(gameId);
    this.pendingReconnections.get(`${gameId}:${socket.userId}`)?.returning?.delete(socket);
  }

  private async handleJoinGame(socket: AuthenticatedSocket, gameId: string) {
    // Socket.IO does not serialize event callbacks. Reserve before the first
    // await, including the preview lookup, and distinguish a leave/rejoin.
    const joins = (socket.joiningGames ??= new Map<string, symbol>());
    // B, C, B makes B the latest choice without starting another lookup.
    const pending = joins.get(gameId);
    const attempt = pending ?? Symbol();
    joins.delete(gameId);
    joins.set(gameId, attempt);
    if (socket.gameId === gameId && this.gameRooms.get(gameId)?.has(socket.id)) {
      this.trackGameRoom(socket, gameId);
    }
    if (pending) return;
    const owner = socket.userId;
    this.noteReturn(socket, gameId);
    const current = () => joins.get(gameId) === attempt && socket.userId === owner;
    let canRollBack = false;
    try {
      // Only a subscription that survives a pending leave predates this join.
      if (socket.gameId === gameId && socket.leavingGame) {
        await socket.leavingGame;
        if (!current() || socket.disconnected) return;
        this.noteReturn(socket, gameId);
      }
      // A canceled join may still hold a provisional adapter subscription.
      // Only an established membership predates this attempt.
      canRollBack = !this.gameRooms.get(gameId)?.has(socket.id);
      await this.joinGameOnce(socket, gameId, current);
    } catch (error) {
      // A preview can fail during either the prompt or the locked callback.
      // Never evict a prior subscription, another tab, or a later join.
      if (
        canRollBack &&
        current() &&
        socket.gameId === gameId &&
        this.gameRooms.get(gameId)?.has(socket.id)
      ) {
        const key = gameId + ':' + owner;
        const presence = this.playerConnectionStates.get(key);
        await this.handleLeaveGame(socket, gameId);
        if (
          owner &&
          presence?.kind === 'connected' &&
          this.playerConnectionStates.get(key) === presence &&
          !this.findLiveSocketIdForUser(owner, socket.id, gameId)
        ) {
          this.playerConnectionStates.delete(key);
        }
      }
      throw error;
    } finally {
      if (joins.get(gameId) === attempt) joins.delete(gameId);
    }
  }

  /**
   * Remember that an absent player asked for the game again. A busy game can keep
   * them waiting or refuse them, but what counts is when they came back. If the
   * first request was in time, asking again later is too.
   */
  private noteReturn(socket: AuthenticatedSocket, gameId: string): void {
    const key = `${gameId}:${socket.userId}`;
    const absence = this.pendingReconnections.get(key);
    const presence = this.playerConnectionStates.get(key);
    const inTime =
      presence?.kind === 'disconnected_pending_reconnect' && presence.deadlineAt > Date.now();
    if (absence && (absence.returning || inTime)) (absence.returning ??= new Set()).add(socket);
  }

  /**
   * Back in time and still connected, but not let into the busy game yet. Any of
   * their sockets will do: it can take a while to notice that one has died.
   */
  private isWaitingToRejoin(absence: {
    userId: string;
    returning?: Set<AuthenticatedSocket>;
  }): boolean {
    return [...(absence.returning ?? [])].some(
      (socket) =>
        socket.userId === absence.userId &&
        socket.connected !== false &&
        this.io.sockets.sockets.get(socket.id) === socket
    );
  }

  /**
   * Whoever came back in time must not lose because the game was too busy to
   * let them in. They get a new window, which their join closes as usual. If
   * they go away again instead, it runs out like any other.
   */
  private renewForWaitingPlayer(absence: {
    gameId: string;
    userId: string;
    playerNumber: number;
    returning?: Set<AuthenticatedSocket>;
  }): boolean {
    const { gameId, userId, playerNumber, returning } = absence;
    if (!this.isWaitingToRejoin(absence)) return false;
    const state = this.sessionManager.getSession(gameId)?.getGameState();
    const player = state?.players.find(
      (p) => p.type === 'human' && p.playerNumber === playerNumber && p.id === userId
    );
    if (state?.gameStatus !== 'active' || !player || isBeatenSeat(state, playerNumber))
      return false;
    this.startReconnectionWindow(gameId, player, this.io.to(gameId));
    const renewed = this.pendingReconnections.get(`${gameId}:${userId}`);
    if (renewed && returning) renewed.returning = returning;
    return true;
  }

  private async joinGameOnce(socket: AuthenticatedSocket, gameId: string, current: () => boolean) {
    const originalRoom = socket.gameId;
    const resumed = await this.resumePendingChoice(socket, gameId, current);
    if (resumed === true) return;
    // An older request can register while a returning observer checks their
    // seat. Only follow a tracked switch through the normal permission checks.
    if (
      !resumed &&
      socket.gameId !== originalRoom &&
      socket.gameId &&
      !socket.leavingGame &&
      !this.gameRooms.get(socket.gameId)?.has(socket.id)
    )
      return;
    const inRoom = () => socket.gameId === gameId && this.gameRooms.get(gameId)?.has(socket.id);
    const cancelled = () => !current() || socket.disconnected || (resumed && !inRoom());
    const finishJoin = async () => {
      if (cancelled()) return;
      const prisma = getDatabaseClient();
      if (!prisma) throw new Error('Database not available');
      const game = await prisma.game.findUnique({
        where: { id: gameId },
        select: { ...seatSelection, allowSpectators: true, status: true },
      });
      if (cancelled()) return;
      if (!game) throw new Error('Game not found');
      const playerIds = [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
      const joiningUser = socket.userId;
      const isPlayer = !!joiningUser && playerIds.includes(joiningUser);
      const canSpectate = game.allowSpectators;
      if (!isPlayer && !canSpectate) throw new Error('Access denied');

      const session = await this.sessionManager.getOrCreateSession(gameId);
      const gameState = session.getGameState();

      // A failed restore or room subscribe must leave the grace period intact.
      if (socket.connected === false || cancelled()) return;
      if (!resumed) await socket.join(gameId);
      try {
        // Joins authorized concurrently must share the same departure result.
        while (!cancelled() && socket.gameId && socket.gameId !== gameId) {
          const previous = socket.gameId;
          await (socket.leavingGame ?? this.leaveGame(socket, previous));
          if (socket.gameId === previous) break;
        }
        if (cancelled()) return;
        this.trackGameRoom(socket, gameId);
      } finally {
        // Undo a provisional subscription, never one claimed by a newer join.
        if (!this.gameRooms.get(gameId)?.has(socket.id)) await socket.leave(gameId);
      }

      // Check if this is a reconnection - clear any pending disconnect timeout
      const reconnectionKey = socket.userId ? `${gameId}:${socket.userId}` : undefined;
      const pendingReconnection = reconnectionKey
        ? this.pendingReconnections.get(reconnectionKey)
        : undefined;

      if (pendingReconnection && reconnectionKey) {
        clearTimeout(pendingReconnection.timeout);
        this.pendingReconnections.delete(reconnectionKey);

        // Record successful reconnection metric
        getMetricsService().recordWebsocketReconnection('success');

        logger.info('Player reconnected within window', {
          userId: socket.userId,
          gameId,
          socketId: socket.id,
          playerNumber: pendingReconnection.playerNumber,
        });
      }

      // Update per-player connection state diagnostics for this game.
      let wasAway = false;
      if (socket.userId) {
        const key = `${gameId}:${socket.userId}`;
        const previous = this.playerConnectionStates.get(key);
        wasAway = previous?.kind !== 'connected';
        const player = gameState.players.find((p) => p.id === socket.userId);
        const playerNumber = player?.playerNumber;
        const nextState = markConnected(gameId, socket.userId, playerNumber, previous);
        this.playerConnectionStates.set(key, nextState);
      }

      // Send current game state with full RingRift state
      const transportState = toClientState(gameState);

      const aiFallback = session.getAIFallbackMeta?.();
      const delivered = resumed && resumed.sent;
      if (
        !delivered ||
        (!delivered.result &&
          (!delivered.state || !isDeepStrictEqual(delivered.state, transportState)))
      ) {
        sendGameState(socket, {
          type: 'game_update' as const,
          data: {
            gameId,
            gameState: transportState,
            validMoves:
              isPlayer && gameState.gameStatus === 'active'
                ? session.getValidMoves(gameState.currentPlayer)
                : [],
            ...(aiFallback && {
              meta: { aiFallback },
            }),
          },
          timestamp: new Date().toISOString(),
        });
      }

      // A returning peer already received the absences with the preview.
      // Subsequent disconnects and returns reach that socket through the room.
      if (!resumed) {
        this.renewReconnectionWindows(socket, gameId, gameState, wasAway);
        this.sendPendingAbsences(socket, gameId, gameState);
      }

      // A replacement session may have a final result without a room broadcast.
      const gameResult = !(delivered && delivered.result) && session.getFinalResult?.();
      if (gameResult && ['completed', 'abandoned'].includes(gameState.gameStatus)) {
        socket.emit('game_over', {
          type: 'game_over',
          data: { gameId, gameState: transportState, gameResult },
          timestamp: new Date().toISOString(),
        });
      }

      // Publish presence before an AI request can delay or reorder it
      // behind a later disconnect.
      if (pendingReconnection) {
        announceReconnection(socket, gameId, pendingReconnection.playerNumber);
      } else if (!resumed || !resumed.announced) {
        socket.to(gameId).emit('player_joined', {
          type: 'player_joined',
          data: { gameId, player: socketPlayer(socket) },
          timestamp: new Date().toISOString(),
        });
      }

      if (gameState.gameStatus === 'active') await session.maybePerformAITurn();

      if (cancelled() || !inRoom()) return;
      try {
        const messages = await getChatPersistenceService().getMessagesForGame(gameId);
        if (messages.length && !cancelled() && inRoom()) {
          socket.emit('chat_history', { gameId, messages: messages.map(chatPayload) });
        }
      } catch (chatError) {
        // Non-fatal: log and continue without chat history
        logger.warn('Failed to load chat history on join', {
          gameId,
          userId: socket.userId,
          error: chatError instanceof Error ? chatError.message : String(chatError),
        });
      }

      logger.info('Player joined game room', {
        userId: socket.userId,
        gameId,
        socketId: socket.id,
        isPlayer,
        canSpectate,
        gamePhase: gameState.currentPhase,
        currentPlayer: gameState.currentPlayer,
      });

      return isPlayer && (game.status === 'completed' || game.status === 'finished')
        ? joiningUser
        : undefined;
    };

    try {
      if (cancelled()) return;
      const returningSeat = await this.sessionManager.withGameLock(gameId, finishJoin);
      if (!returningSeat || cancelled() || (resumed && resumed.sent.offer)) return;
      await this.restoreRematch(
        socket,
        gameId,
        returningSeat,
        (id) => current() && (!resumed || resumed.sent.offer !== id)
      );
    } finally {
      if (resumed) resumed.stop();
    }
  }

  private async restoreRematch(
    socket: AuthenticatedSocket,
    gameId: string,
    returningSeat: string,
    shouldSend: (id: string) => boolean
  ) {
    // A seat may have missed the original broadcast. Recover only the still-live
    // offer, outside the game lock and without restarting its deadline.
    try {
      const request = await getRematchService().getPendingRequest(gameId);
      if (
        request?.gameId === gameId &&
        shouldSend(request.id) &&
        request.status === 'pending' &&
        request.expiresAt.getTime() > Date.now() &&
        socket.userId === returningSeat &&
        socket.gameId === gameId &&
        !socket.disconnected &&
        this.gameRooms.get(gameId)?.has(socket.id)
      ) {
        socket.emit('rematch_requested', this.rematchPayload(request));
      }
    } catch (error) {
      logger.warn('Failed to restore pending rematch on join', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /** A player who leaves a game is missing, whether or not they stay connected. */
  private async leaveGame(socket: AuthenticatedSocket, gameId: string): Promise<void> {
    await this.handleLeaveGame(socket, gameId, true);
  }

  /** Take a socket out of a game's room. Returns whether it was in there. */
  private async handleLeaveGame(socket: AuthenticatedSocket, gameId: string, openWindow = false) {
    // Cancel an in-flight lookup even if the socket has not subscribed yet.
    this.cancelJoin(socket, gameId);
    const room = this.gameRooms.get(gameId);
    // Only the first departure from an actual subscription is an event.
    if (!room?.delete(socket.id)) return false;
    try {
      socket.leavingGame = Promise.resolve().then(() => socket.leave(gameId));
      await socket.leavingGame;
    } catch (error) {
      if (!socket.disconnected) {
        const members = this.gameRooms.get(gameId) ?? new Set<string>();
        members.add(socket.id);
        this.gameRooms.set(gameId, members);
      }
      throw error;
    } finally {
      delete socket.leavingGame;
      if (!room.size && this.gameRooms.get(gameId) === room) this.gameRooms.delete(gameId);
    }

    // Notify others in the room
    socket.to(gameId).emit('player_left', {
      type: 'player_left',
      data: { gameId, player: socketPlayer(socket) },
      timestamp: new Date().toISOString(),
    });

    if (socket.gameId === gameId && !this.gameRooms.get(gameId)?.has(socket.id))
      delete socket.gameId;

    // Publish the absence before a waiting join can inspect the pending choice.
    if (openWindow) this.startWindowIfGone(socket, gameId);
    logger.info('Player left game room', {
      userId: socket.userId,
      gameId,
      socketId: socket.id,
    });
    return true;
  }

  private async handlePlayerMove(socket: AuthenticatedSocket, data: PlayerMovePayload) {
    const { gameId, move } = data;

    if (!socket.gameId || socket.gameId !== gameId) {
      throw new Error('Not in game room');
    }

    // Wrap move processing in a lock to prevent race conditions
    await this.sessionManager.withGameLock(gameId, async () => {
      const session = await this.sessionManager.getOrCreateSession(gameId);
      // Type assertion needed: Zod-inferred types have subtle differences from
      // GameSession's PlayerMoveData due to exactOptionalPropertyTypes setting
      await session.handlePlayerMove(
        socket,
        move as Parameters<typeof session.handlePlayerMove>[1]
      );
    });
  }

  /**
   * Handle a canonical Move selection identified by Move.id.
   */
  private async handlePlayerMoveById(
    socket: AuthenticatedSocket,
    data: { gameId: string; moveId: string }
  ) {
    const { gameId, moveId } = data;

    if (!socket.gameId || socket.gameId !== gameId) {
      throw new Error('Not in game room');
    }

    // Wrap move processing in a lock to prevent race conditions
    await this.sessionManager.withGameLock(gameId, async () => {
      const session = await this.sessionManager.getOrCreateSession(gameId);
      await session.handlePlayerMoveById(socket, moveId);
    });
  }

  /**
   * HTTP harness entry point for applying a move via the same GameSession /
   * RulesBackendFacade pipeline as WebSocket moves. Used by
   * POST /api/games/:gameId/moves.
   */
  public async handlePlayerMoveFromHttp(
    gameId: string,
    userId: string,
    move: PlayerMovePayload['move']
  ): Promise<RulesResult> {
    return this.sessionManager.withGameLock(gameId, async () => {
      const session = await this.sessionManager.getOrCreateSession(gameId);
      // Type assertion needed: Zod-inferred types have subtle differences from
      // GameSession's PlayerMoveData due to exactOptionalPropertyTypes setting
      return session.handlePlayerMoveFromHttp(
        userId,
        move as Parameters<typeof session.handlePlayerMoveFromHttp>[1]
      );
    });
  }

  private async handleChatMessage(socket: AuthenticatedSocket, data: ChatMessagePayload) {
    const { gameId, text } = data;

    if (!gameId || !text) {
      throw new Error('Missing gameId or text');
    }

    if (!socket.userId) {
      throw new Error('User not authenticated');
    }

    // Verify user is in the game room
    if (!socket.rooms.has(gameId)) {
      throw new Error('User not in game room');
    }

    // Enforce a per-user, per-game chat rate limit to mitigate spam and simple
    // abuse without impacting normal play.
    const allowed = await checkChatRateLimit(socket, gameId);
    if (!allowed) {
      this.emitError(socket, 'RATE_LIMITED', 'Chat rate limit exceeded', 'chat_message');
      return;
    }

    // Persist the chat message to the database
    try {
      const chatService = getChatPersistenceService();
      const savedMessage = await chatService.saveMessage({
        gameId,
        userId: socket.userId,
        message: text,
      });

      // Broadcast persisted chat message to all players in the game
      this.io.to(gameId).emit('chat_message_persisted', chatPayload(savedMessage));

      // Also emit legacy chat_message for backward compatibility
      this.io.to(gameId).emit('chat_message', {
        id: savedMessage.id,
        sender: savedMessage.username,
        text: savedMessage.message,
        timestamp: savedMessage.createdAt.toISOString(),
      });

      logger.info('Chat message persisted and sent', {
        messageId: savedMessage.id,
        userId: socket.userId,
        gameId,
        socketId: socket.id,
        messageLength: text.length,
      });
    } catch (error) {
      // If persistence fails, still broadcast the message (graceful degradation)
      logger.error('Failed to persist chat message, broadcasting anyway', {
        userId: socket.userId,
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });

      this.io.to(gameId).emit('chat_message', {
        sender: socket.username || 'Unknown',
        text,
        timestamp: new Date().toISOString(),
      });
    }
  }

  private handleDisconnect(socket: AuthenticatedSocket) {
    // Decrement active connection gauge. This mirrors the single increment that
    // occurs in the 'connection' handler and should be called exactly once per
    // socket lifecycle.
    webSocketConnectionsGauge.dec();
    getMetricsService().decWebSocketConnections();
    // A restart must not cancel matchmaking tickets or start abandonment timers.
    if (this.draining) return;

    logger.info('WebSocket disconnected', {
      userId: socket.userId,
      username: socket.username,
      socketId: socket.id,
      connectionId: socket.id,
      gameId: socket.gameId,
    });

    // Remove from matchmaking queue if user was in queue (fire-and-forget)
    if (socket.userId) {
      this.matchmakingService
        .removeFromQueue(socket.userId, socket.id, 'cancelled_disconnect')
        .catch((err) => {
          logger.warn('Failed to remove from matchmaking queue on disconnect', {
            userId: socket.userId,
            error: err instanceof Error ? err.message : String(err),
          });
        });
    }

    // Remove from user socket mapping (re-added if they reconnect). A user
    // can have several tabs open: only drop the mapping when it points at
    // this socket, and hand it to another live socket of the same user.
    if (socket.userId && this.userSockets.get(socket.userId) === socket.id) {
      const otherSocketId = this.findLiveSocketIdForUser(socket.userId, socket.id);
      if (otherSocketId) {
        this.userSockets.set(socket.userId, otherSocketId);
      } else {
        this.userSockets.delete(socket.userId);
      }
    }

    // Remove from game room tracking
    if (socket.gameId) {
      const disconnectRoom = this.gameRooms.get(socket.gameId);
      if (disconnectRoom) {
        disconnectRoom.delete(socket.id);
        if (disconnectRoom.size === 0) {
          this.gameRooms.delete(socket.gameId);
        }
      }

      this.startWindowIfGone(socket, socket.gameId, socket.id);
    }
  }

  /** Start the time to return for a player who has just gone from a game. */
  private startWindowIfGone(
    socket: AuthenticatedSocket,
    gameId: string,
    closedSocketId = ''
  ): void {
    const userId = socket.userId;
    if (!userId) return;

    // The same user still has another tab open in this game: closing one
    // tab is not leaving the game, so no reconnection window starts.
    if (this.findLiveSocketIdForUser(userId, closedSocketId, gameId) !== undefined) return;

    const session = this.sessionManager.getSession(gameId);
    if (!session) return;
    const gameState = session.getGameState();
    const player = gameState.players.find((p) => p.id === userId);
    const isSpectator = gameState.spectators.includes(userId);
    const key = `${gameId}:${userId}`;

    // A player leaving the results screen cannot abandon a finished game.
    if (['completed', 'finished', 'abandoned'].includes(gameState.gameStatus)) {
      this.playerConnectionStates.delete(key);
      return;
    }

    // Spectators do not participate in the reconnection timeout / abandonment
    // flow. Clear their diagnostics entry (if any) without a window.
    if (!player && isSpectator) {
      if (this.playerConnectionStates.delete(key)) {
        logger.info('Spectator disconnected without reconnection window', { userId, gameId });
      }
      return;
    }

    // A beaten player is only watching: nobody waits for them to return.
    if (player && isBeatenSeat(gameState, player.playerNumber)) {
      this.playerConnectionStates.delete(key);
      return;
    }

    // Only set up reconnection window for actual players, not spectators
    if (player && !isSpectator) {
      this.startReconnectionWindow(
        gameId,
        { ...player, username: player.username ?? socket.username ?? '' },
        socket.to(gameId)
      );
    }
  }

  /** Give an absent player time to come back, and tell the room until when. */
  private startReconnectionWindow(
    gameId: string,
    player: { id: string; username: string; playerNumber: number },
    room: Pick<ReturnType<AuthenticatedSocket['to']>, 'emit'>
  ): void {
    const { id: userId, username, playerNumber } = player;
    const timeoutMs = config.server.wsReconnectionTimeoutMs;
    const key = `${gameId}:${userId}`;

    // Clear any existing timeout for this user/game combo
    const existing = this.pendingReconnections.get(key);
    if (existing) clearTimeout(existing.timeout);

    const timeout = setTimeout(() => {
      // A subsequent disconnect can install a newer window for this player.
      if (this.pendingReconnections.get(key)?.timeout === timeout)
        this.handleReconnectionTimeout(gameId, userId, playerNumber);
    }, timeoutMs);
    this.pendingReconnections.set(key, { timeout, playerNumber, gameId, userId });

    // Update connection state diagnostics to reflect a pending reconnect window.
    this.playerConnectionStates.set(
      key,
      markDisconnectedPendingReconnect(
        this.playerConnectionStates.get(key),
        gameId,
        userId,
        playerNumber,
        timeoutMs
      )
    );

    room.emit('player_disconnected', {
      type: 'player_disconnected',
      data: {
        gameId,
        player: withDisplayName({ id: userId, username }),
        reconnectionWindowMs: timeoutMs,
      },
      timestamp: new Date().toISOString(),
    });

    logger.info('Reconnection window started', { userId, gameId, playerNumber, timeoutMs });
  }

  /**
   * The people still playing against this user: not beaten, and not already
   * leaving. Computer players and spectators do not count.
   */
  private humanOpponents(gameId: string, state: GameState, userId: string) {
    const session = this.sessionManager.getSession(gameId);
    return state.players.filter(
      (p) =>
        p.type === 'human' &&
        p.id !== userId &&
        !isBeatenSeat(state, p.playerNumber) &&
        !session?.isLeaving(p.playerNumber)
    );
  }

  /**
   * Someone is back in a game where nobody was connected. Those still missing get
   * a new window, also if their old one has not quite ended: after a fault on our
   * side, whoever happens to return first must not win at once. If an opponent was
   * there all along, windows that are still running are left alone. The returning
   * player hears of them from sendPendingAbsences.
   *
   * After a restart the server has no record of who was there. In a game that it
   * interrupted, everyone who has not come back is missing too. A player who has
   * yet to arrive in a new game is not. With several hosts, a player without a
   * record here may be connected to another one, so there it is left to the clock.
   */
  private renewReconnectionWindows(
    socket: AuthenticatedSocket,
    gameId: string,
    state: GameState,
    wasAway: boolean
  ): void {
    if (state.gameStatus !== 'active') return;
    const seat = state.players.find((p) => p.id === socket.userId && p.type === 'human');
    if (!seat || isBeatenSeat(state, seat.playerNumber)) return;
    const opponents = this.humanOpponents(gameId, state, seat.id);
    const nobodyWasHere =
      wasAway &&
      opponents.every((p) => this.findLiveSocketIdForUser(p.id, '', gameId) === undefined);
    for (const player of opponents) {
      const key = `${gameId}:${player.id}`;
      const kind = this.playerConnectionStates.get(key)?.kind;
      if (kind === 'connected') continue;
      if (!kind) {
        const missingSinceRestart =
          config.app.topology === 'single' &&
          this.findLiveSocketIdForUser(player.id, '', gameId) === undefined &&
          this.sessionManager.wasInterrupted(gameId);
        if (!missingSinceRestart) continue;
      }
      // Still running, or ended and waiting for the game lock.
      if (this.pendingReconnections.has(key) && !nobodyWasHere) continue;
      this.startReconnectionWindow(gameId, player, socket.to(gameId));
    }
  }

  /**
   * A connected socket of this user other than `excludeSocketId`, optionally
   * one that is in the given game's room.
   */
  private findLiveSocketIdForUser(
    userId: string,
    excludeSocketId: string,
    gameId?: string
  ): string | undefined {
    const candidates = gameId
      ? Array.from(this.io.sockets.adapter.rooms.get(gameId) ?? [])
      : Array.from(this.io.sockets.sockets.keys());
    for (const socketId of candidates) {
      if (socketId === excludeSocketId) continue;
      const other = this.io.sockets.sockets.get(socketId) as AuthenticatedSocket | undefined;
      if (other && other.connected !== false && other.userId === userId) {
        return socketId;
      }
    }
    return undefined;
  }

  private handleReconnectionTimeout(gameId: string, userId: string, playerNumber: number): void {
    const reconnectionKey = `${gameId}:${userId}`;
    let pending = this.pendingReconnections.get(reconnectionKey);

    // The player came back on another socket that never sent join_game
    // again (or the window was started by a second tab): not abandoned.
    if (this.findLiveSocketIdForUser(userId, '', gameId) !== undefined) {
      this.pendingReconnections.delete(reconnectionKey);
      this.playerConnectionStates.set(
        reconnectionKey,
        markConnected(
          gameId,
          userId,
          playerNumber,
          this.playerConnectionStates.get(reconnectionKey)
        )
      );
      logger.info('Reconnection window expired but player has a live socket in the room', {
        userId,
        gameId,
        playerNumber,
      });
      return;
    }

    // Update connection state diagnostics to reflect an expired reconnection window.
    const key = `${gameId}:${userId}`;
    const previous = this.playerConnectionStates.get(key);
    const nextState = markDisconnectedExpired(previous, gameId, userId, playerNumber);
    this.playerConnectionStates.set(key, nextState);

    // A queued timeout belongs to this absence only. Recheck ownership
    // under the lock, including on a second attempt after contention.
    const stillExpired = () =>
      !this.draining &&
      this.playerConnectionStates.get(key) === nextState &&
      this.pendingReconnections.get(key) === pending;
    let entered = false;
    const expire = () =>
      this.sessionManager.withGameLock(gameId, async () => {
        entered = true;
        if (!stillExpired()) return;
        this.pendingReconnections.delete(key);
        if (this.findLiveSocketIdForUser(userId, '', gameId) !== undefined) {
          this.playerConnectionStates.set(
            key,
            markConnected(gameId, userId, playerNumber, nextState)
          );
          return;
        }
        if (pending && this.renewForWaitingPlayer(pending)) return;
        const lockedSession = this.sessionManager.getSession(gameId);
        if (!lockedSession) return;
        const state = lockedSession.getGameState();
        const humanPlayers = state.players.filter((p) => p.type === 'human');
        const disconnectingPlayer = humanPlayers.find(
          (p) => p.playerNumber === playerNumber && p.id === userId
        );
        if (!disconnectingPlayer) return;
        getMetricsService().recordWebsocketReconnection('timeout');
        lockedSession.getInteractionHandler().cancelAllChoicesForPlayer(playerNumber);
        if (state.gameStatus !== 'active') return;

        // The seat may have been beaten while its reconnect window was open.
        if (isBeatenSeat(state, playerNumber)) return;
        // A missing player loses to somebody who is really there. A player who is
        // still within their own window is missing too: after a fault on our side,
        // whoever happened to drop last must not win for that.
        const opponentConnected = this.humanOpponents(gameId, state, userId).some(
          (p) => this.findLiveSocketIdForUser(p.id, '', gameId) !== undefined
        );

        // Nobody is waiting on this player: keep the game open so that people can
        // return (a closed laptop lid or locked phone used to end a game against
        // computers after 30 s). The clock keeps running, so if nobody returns the
        // player to move runs out of time. See renewReconnectionWindows for a return.
        if (!opponentConnected) {
          logger.info('Reconnection window expired with no opponent connected; game kept open', {
            userId,
            gameId,
            playerNumber,
          });
          return;
        }

        // Unrated games of three or four that were started before the others could
        // play on keep the ending without a winner that they were given.
        const shouldAwardWin =
          state.isRated || state.players.length === 2 || playsOnAfterDeparture(state);

        await lockedSession.handleAbandonmentForDisconnectedPlayer(playerNumber, shouldAwardWin);
      });

    void expire()
      .catch((err) => {
        // The first wait may expire behind a long move. Retire the fired
        // timer so a late join cannot claim an in-window return. Queue only
        // once more, and never repeat cancellation or persistence.
        if (entered || !pending || !stillExpired()) throw err;
        if (this.renewForWaitingPlayer(pending)) return;
        this.pendingReconnections.delete(key);
        pending = undefined;
        return expire();
      })
      .catch((err) => {
        logger.error('Failed to handle reconnection timeout', {
          gameId,
          userId,
          playerNumber,
          error: err instanceof Error ? err.message : String(err),
        });
      });
  }

  /**
   * See GameSessionManager.refreshSeatsAfterJoin. Returns the live session's
   * game status afterwards, or undefined when no session is open.
   */
  public async refreshSeatsAfterJoin(gameId: string): Promise<string | undefined> {
    const session = await this.sessionManager.refreshSeatsAfterJoin(gameId);
    return session?.getGameState().gameStatus;
  }

  /** Revoke a departed seat's live room subscriptions before refreshing
   * the waiting roster. HTTP leave can come from another tab. */
  public async refreshSeatsAfterLeave(
    gameId: string,
    userId: string,
    empty: boolean
  ): Promise<void> {
    await this.sessionManager.refreshSeatsAfterJoin(gameId, empty, async () => {
      for (const id of [...(this.gameRooms.get(gameId) ?? [])]) {
        const socket = this.io.sockets.sockets.get(id) as AuthenticatedSocket | undefined;
        if (socket?.userId === userId) await this.handleLeaveGame(socket, gameId);
      }
      const key = gameId + ':' + userId;
      this.playerConnectionStates.delete(key);
      const pending = this.pendingReconnections.get(key);
      if (pending) clearTimeout(pending.timeout);
      this.pendingReconnections.delete(key);
    });
  }

  /** A clean resignation goes through the same host and lock as a move. */
  public async handlePlayerResignFromHttp(gameId: string, userId: string): Promise<boolean> {
    return this.sessionManager.withGameLock(gameId, async () => {
      const session = await this.sessionManager.getOrCreateSession(gameId);
      return Boolean(await session.handlePlayerResignationByUserId(userId));
    });
  }

  public hasLiveSocket(userId: string, socketId: string): boolean {
    const socket = this.io.sockets.sockets.get(socketId) as AuthenticatedSocket | undefined;
    return !!socket && socket.connected !== false && socket.userId === userId;
  }

  // Public methods for external use
  public sendToUser<E extends DefinedServerEvent>(
    userId: string,
    event: E,
    data: Parameters<ServerToClientEvents[E]>[0],
    targetSocketId?: string
  ) {
    if (targetSocketId !== undefined && !this.hasLiveSocket(userId, targetSocketId)) return;
    const socketId = targetSocketId ?? this.userSockets.get(userId);
    if (socketId) {
      // Type assertion needed due to socket.io's complex DecorateAcknowledgements type
      (this.io.to(socketId) as { emit: (ev: E, d: typeof data) => void }).emit(event, data);
    }
  }

  /**
   * Terminate all WebSocket connections for a given user.
   * Used when a user's account is deleted or their sessions need to be forcibly ended.
   * The connection is closed with a custom close code (4001) and reason message.
   *
   * @param userId - The ID of the user whose sessions should be terminated
   * @param reason - Optional reason string sent to the client (default: 'Session terminated')
   * @returns The number of connections that were terminated
   */
  public terminateUserSessions(userId: string, reason: string = 'Session terminated'): number {
    // Best-effort cleanup of any in-memory GameSession instances associated
    // with this user so that session-scoped cancellation (AI turns, decision
    // timers) runs alongside socket teardown.
    const activeMultiplayerGames = new Set<string>();
    const terminateSessionsForUser = (sockets: Iterable<AuthenticatedSocket> = []) => {
      const gameIds = new Set<string>();

      for (const s of sockets) {
        if (s.gameId) {
          gameIds.add(s.gameId);
        }
      }

      // Also scan connection state diagnostics for any games where this user
      // has a recorded connection snapshot.
      const suffix = `:${userId}`;
      for (const key of this.playerConnectionStates.keys()) {
        if (key.endsWith(suffix)) {
          const gameId = key.slice(0, -suffix.length);
          if (gameId) {
            gameIds.add(gameId);
          }
        }
      }

      for (const gameId of gameIds) {
        const session = this.sessionManager.getSession(gameId);
        if (!session) continue;
        try {
          // A room or diagnostic entry can also belong to a spectator or former
          // player. Cancelling a session stops decisions and AI for every seat.
          const { players, gameStatus } = session.getGameState();
          if (!players.some((player) => player.id === userId && player.type === 'human')) continue;
          if (
            gameStatus === 'active' &&
            players.some((player) => player.type === 'human' && player.id !== userId)
          ) {
            activeMultiplayerGames.add(gameId);
          }
          session.terminate('session_cleanup');
        } catch (err) {
          logger.warn('Failed to terminate GameSession during WebSocket session termination', {
            userId,
            gameId,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      }
    };

    // Collect every live socket belonging to this user (multi-tab aware),
    // not just the single most recent entry in userSockets.
    const targetSockets = new Map<string, AuthenticatedSocket>();
    const mappedSocketId = this.userSockets.get(userId);
    if (mappedSocketId) {
      const mapped = this.io.sockets.sockets.get(mappedSocketId) as AuthenticatedSocket | undefined;
      if (mapped) {
        targetSockets.set(mapped.id, mapped);
      } else {
        this.userSockets.delete(userId);
      }
    }
    for (const candidate of this.io.sockets.sockets.values()) {
      const authSocket = candidate as AuthenticatedSocket;
      if (authSocket.userId === userId && authSocket.connected !== false) {
        targetSockets.set(authSocket.id, authSocket);
      }
    }

    if (targetSockets.size === 0) {
      // Even if there is no currently tracked socket, there may still be
      // in-memory sessions (for example after a prior disconnect). Attempt
      // session-level cleanup in a best-effort manner.
      terminateSessionsForUser();
      logger.info('No active WebSocket connections found for user', { userId, reason });
      return 0;
    }

    // Invoke GameSession termination before tearing down the transports so
    // that any session-scoped async work observes cancellation promptly.
    terminateSessionsForUser(targetSockets.values());

    // Emit an error event to inform each client before disconnecting.
    const payload: WebSocketErrorPayload = {
      type: 'error',
      code: 'ACCESS_DENIED',
      message: reason,
    };
    for (const socket of targetSockets.values()) {
      socket.emit('error', payload);
      // Disconnect the socket - the second parameter (true) forces immediate disconnection
      socket.disconnect(true);
      for (const [roomGameId, roomSockets] of this.gameRooms.entries()) {
        if (roomSockets.delete(socket.id) && roomSockets.size === 0) {
          this.gameRooms.delete(roomGameId);
        }
      }
    }

    // Clean up tracking maps
    this.userSockets.delete(userId);

    // disconnect() can synchronously start a window. Keep that deadline (or
    // one already running in another game) while a human opponent is waiting.
    // The normal timeout rechecks the seat and result policy under the game lock.
    for (const [key, pending] of this.pendingReconnections.entries()) {
      if (pending.userId === userId && !activeMultiplayerGames.has(pending.gameId)) {
        clearTimeout(pending.timeout);
        this.pendingReconnections.delete(key);
        logger.info('Cleared pending reconnection for terminated user', {
          userId,
          gameId: pending.gameId,
        });
      }
    }

    const terminatedCount = targetSockets.size;
    logger.info('WebSocket session terminated', {
      userId,
      socketIds: Array.from(targetSockets.keys()),
      reason,
      terminatedCount,
    });

    return terminatedCount;
  }

  public sendToGame<E extends DefinedServerEvent>(
    gameId: string,
    event: E,
    data: Parameters<ServerToClientEvents[E]>[0]
  ) {
    // Type assertion needed due to socket.io's complex DecorateAcknowledgements type
    (this.io.to(gameId) as { emit: (ev: E, d: typeof data) => void }).emit(event, data);
  }

  public getConnectedUsers(): string[] {
    return Array.from(this.userSockets.keys());
  }

  public getSocketIdForUser(userId: string): string | undefined {
    return this.userSockets.get(userId);
  }

  public getGameRooms(): Map<string, Set<string>> {
    return this.gameRooms;
  }

  /**
   * Expose a snapshot of the last known PlayerConnectionState for a given
   * game/user pair. This is primarily used in tests.
   */
  public getPlayerConnectionStateSnapshotForTesting(
    gameId: string,
    userId: string
  ): PlayerConnectionState | undefined {
    const key = `${gameId}:${userId}`;
    return this.playerConnectionStates.get(key);
  }

  /**
   * Aggregate in-memory diagnostics for a given game, combining the
   * GameSession-derived projections (when available) with the current
   * connection state machine snapshots. This method is intentionally
   * loosely typed and uses the public testing/diagnostics accessors on
   * GameSession so that HTTP routes and incident tooling can consume a
   * compact view without tightening coupling.
   */
  public getGameDiagnosticsForGame(gameId: string): {
    sessionStatus: unknown;
    lastAIRequestState: unknown;
    aiDiagnostics: unknown;
    connections: Record<string, PlayerConnectionState>;
    hasInMemorySession: boolean;
  } {
    const session = this.sessionManager.getSession(gameId);

    const connections: Record<string, PlayerConnectionState> = {};
    const prefix = `${gameId}:`;
    for (const [key, state] of this.playerConnectionStates.entries()) {
      if (key.startsWith(prefix)) {
        const userId = key.slice(prefix.length);
        connections[userId] = state;
      }
    }

    if (!session) {
      return {
        sessionStatus: null,
        lastAIRequestState: null,
        aiDiagnostics: null,
        connections,
        hasInMemorySession: false,
      };
    }

    const sessionStatus =
      typeof session.getSessionStatusSnapshot === 'function'
        ? session.getSessionStatusSnapshot()
        : null;
    const lastAIRequestState =
      typeof session.getLastAIRequestStateForTesting === 'function'
        ? session.getLastAIRequestStateForTesting()
        : null;
    const aiDiagnostics =
      typeof session.getAIDiagnosticsSnapshotForTesting === 'function'
        ? session.getAIDiagnosticsSnapshotForTesting()
        : null;

    return {
      sessionStatus,
      lastAIRequestState,
      aiDiagnostics,
      connections,
      hasInMemorySession: true,
    };
  }

  // Lobby broadcast methods
  public notifyLobbyPlayers(userIds: string[]) {
    notifyPersonalLobbies(this.io, userIds);
  }

  public broadcastLobbyEvent<E extends DefinedServerEvent>(
    event: E,
    data: Parameters<ServerToClientEvents[E]>[0]
  ) {
    // Type assertion needed due to socket.io's complex DecorateAcknowledgements type
    (this.io.to(WebSocketServer.LOBBY_ROOM) as { emit: (ev: E, d: typeof data) => void }).emit(
      event,
      data
    );
    logger.debug('Broadcast lobby event', { event, lobbyRoom: WebSocketServer.LOBBY_ROOM });
  }

  /** Returns lightweight stats for the public /api/stats endpoint. */
  public getPublicStats(): { playersOnline: number; activeGames: number } {
    return {
      playersOnline: this.userSockets.size,
      activeGames: this.gameRooms.size,
    };
  }
}
