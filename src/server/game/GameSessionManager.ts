import { randomUUID } from 'crypto';
import { Server as SocketIOServer } from 'socket.io';
import { GameSession } from './GameSession';
import { GamePersistenceService } from '../services/GamePersistenceService';
import { PythonRulesClient } from '../services/PythonRulesClient';
import { getCacheService } from '../cache/redis';
import { logger } from '../utils/logger';
import { getMetricsService } from '../services/MetricsService';
import { globalAIEngine } from './ai/AIEngine';
import type { ClientToServerEvents, ServerToClientEvents } from '../../shared/types/websocket';

/**
 * Metadata tracked alongside each GameSession for lifecycle management.
 */
interface SessionEntry {
  session: GameSession;
  /** Timestamp when session was last accessed (created, move made, etc.) */
  lastActivityAt: number;
}

export class GameSessionManager {
  private draining = false;
  private readonly openedAt = Date.now();
  private sessions: Map<string, SessionEntry> = new Map();
  private pendingInitializations: Map<string, Promise<GameSession>> = new Map();
  private pythonRulesClient: PythonRulesClient;
  private cleanupIntervalHandle: NodeJS.Timeout | null = null;

  /** Max age in ms before a completed/abandoned session is evicted (24 hours) */
  private static readonly MAX_COMPLETED_SESSION_AGE_MS = 24 * 60 * 60 * 1000;
  /** Max age in ms before any inactive session is evicted (48 hours) */
  private static readonly MAX_SESSION_AGE_MS = 48 * 60 * 60 * 1000;
  /** Cleanup interval in ms (5 minutes) */
  private static readonly CLEANUP_INTERVAL_MS = 5 * 60 * 1000;

  constructor(
    private io: SocketIOServer<ClientToServerEvents, ServerToClientEvents>,
    private userSockets: Map<string, string>
  ) {
    this.pythonRulesClient = new PythonRulesClient();
    this.startCleanupInterval();
  }

  /**
   * Start periodic cleanup of stale sessions to prevent memory leaks.
   */
  private startCleanupInterval(): void {
    if (this.cleanupIntervalHandle) return;

    this.cleanupIntervalHandle = setInterval(() => {
      this.cleanupStaleSessions();
    }, GameSessionManager.CLEANUP_INTERVAL_MS);

    // Don't keep the process alive just for cleanup
    // Guard against Jest fake timers which don't support unref()
    if (this.cleanupIntervalHandle.unref) {
      this.cleanupIntervalHandle.unref();
    }

    logger.info('GameSessionManager cleanup interval started', {
      intervalMs: GameSessionManager.CLEANUP_INTERVAL_MS,
    });
  }

  /**
   * Stop the cleanup interval (for graceful shutdown).
   */
  public stopCleanupInterval(): void {
    if (this.cleanupIntervalHandle) {
      clearInterval(this.cleanupIntervalHandle);
      this.cleanupIntervalHandle = null;
      logger.info('GameSessionManager cleanup interval stopped');
    }
  }

  /**
   * Evict sessions that are stale based on age and completion status.
   * - Completed/abandoned sessions: evicted after 24 hours of inactivity
   * - Any session: evicted after 48 hours of inactivity
   */
  private cleanupStaleSessions(): void {
    const now = Date.now();
    let evictedCount = 0;

    for (const [gameId, entry] of this.sessions.entries()) {
      const age = now - entry.lastActivityAt;
      let snapshot: ReturnType<GameSession['getSessionStatusSnapshot']>;
      try {
        snapshot = entry.session.getSessionStatusSnapshot();
      } catch (err) {
        logger.warn('Failed to read session status snapshot during stale session cleanup', {
          gameId,
          error: err instanceof Error ? err.message : String(err),
        });
        continue;
      }
      const isTerminal = snapshot?.kind === 'completed' || snapshot?.kind === 'abandoned';

      // Evict completed/abandoned sessions after 24h, any session after 48h
      const maxAge = isTerminal
        ? GameSessionManager.MAX_COMPLETED_SESSION_AGE_MS
        : GameSessionManager.MAX_SESSION_AGE_MS;

      if (age > maxAge) {
        // Update metrics before removal
        if (snapshot?.kind) {
          getMetricsService().updateGameSessionStatusCurrent(snapshot.kind, null);
        }

        // Stop the session's watchdog, decision and clock timers; evicting
        // without this left them running and holding the session in memory.
        try {
          entry.session.terminate('session_cleanup');
        } catch (err) {
          logger.warn('Error terminating evicted session', {
            gameId,
            error: err instanceof Error ? err.message : String(err),
          });
        }
        this.sessions.delete(gameId);
        // AI seats are keyed by game id in the shared engine; drop them with
        // the session so they cannot accumulate.
        globalAIEngine.clearGame(gameId);
        evictedCount++;

        logger.info('Evicted stale game session', {
          gameId,
          ageHours: Math.round(age / (60 * 60 * 1000)),
          status: snapshot?.kind ?? 'unknown',
        });
      }
    }

    if (evictedCount > 0) {
      logger.info('Session cleanup completed', {
        evictedCount,
        remainingSessions: this.sessions.size,
      });
    }
  }

  /** Abort searches, then let active game writes finish and release Redis
   * locks while the database and cache are still connected. */
  public async shutdown(): Promise<void> {
    this.draining = true;
    this.stopCleanupInterval();
    const saves: Array<() => Promise<void>> = [];
    let failures = 0;
    for (const [gameId, { session }] of this.sessions.entries()) {
      try {
        const save = session.suspendForRestart();
        if (save) saves.push(save);
      } catch (error) {
        ++failures;
        logger.error('Failed to suspend game session during shutdown', { gameId, error });
      }
    }
    await Promise.all(this.localLockTails.values());
    for (const save of saves) {
      try {
        await save();
      } catch (error) {
        ++failures;
        logger.error('Failed to checkpoint a running clock', { error });
      }
    }
    this.sessions.clear();
    if (failures) throw new Error('Could not save ' + failures + ' active clock(s) at shutdown');
  }

  private assertRunning(): void {
    if (this.draining) throw new Error('Game server is shutting down');
  }

  public async getOrCreateSession(gameId: string): Promise<GameSession> {
    this.assertRunning();
    const existing = this.getSession(gameId);
    if (existing) return existing;

    const pendingInit = this.pendingInitializations.get(gameId);
    if (pendingInit) return pendingInit;

    // Create a bound lock function for this specific game
    const withLockForGame = <T>(operation: () => Promise<T>): Promise<T> => {
      return this.withGameLock(gameId, operation);
    };

    const session = new GameSession(
      gameId,
      this.io,
      this.pythonRulesClient,
      this.userSockets,
      withLockForGame
    );

    const initPromise = (async () => {
      await session.initialize();
      if (this.draining) {
        session.suspendForRestart();
        throw new Error('Game server is shutting down');
      }
      return session;
    })();

    this.pendingInitializations.set(gameId, initPromise);
    try {
      const initialized = await initPromise;
      if (this.pendingInitializations.get(gameId) === initPromise && !this.sessions.has(gameId)) {
        this.sessions.set(gameId, {
          session: initialized,
          lastActivityAt: Date.now(),
        });
      }
      return initialized;
    } finally {
      if (this.pendingInitializations.get(gameId) === initPromise) {
        this.pendingInitializations.delete(gameId);
      }
    }
  }

  /**
   * Load the games a restart interrupted that nobody has opened again, so that
   * their clocks run and they can finish. Games left alone for longer than a
   * session is kept are not touched. Returns how many could not be loaded.
   */
  public async resumeUnfinishedGames(): Promise<number> {
    const since = new Date(Date.now() - GameSessionManager.MAX_SESSION_AGE_MS);
    let resumed = 0;
    let failed = 0;
    for (const gameId of await GamePersistenceService.getActiveGames(since)) {
      if (this.draining) break;
      if (this.hasSession(gameId)) continue;
      try {
        await this.withGameLock(gameId, () => this.getOrCreateSession(gameId));
        resumed++;
      } catch (error) {
        failed++;
        logger.error('Could not resume an unfinished game', {
          gameId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
    if (resumed || failed) logger.info('Resumed unfinished games', { resumed, failed });
    return failed;
  }

  /**
   * Whether a restart interrupted this game, so that the server cannot know who
   * was there. Games left alone for longer than a session is kept do not count:
   * nobody may win a forgotten game by opening it. They stay with the clock.
   */
  public wasInterrupted(gameId: string): boolean {
    const session = this.getSession(gameId);
    return !!session?.wasUnderWay(this.openedAt, GameSessionManager.MAX_SESSION_AGE_MS);
  }

  /**
   * Re-read a waiting game's seats after a player joined over HTTP.
   *
   * The creator's page opens a session holding only player 1; the opponent
   * then takes a seat through the join route, but the cached session never
   * re-read seats, so the game stayed 'waiting' and every move failed with
   * "Game is not active". A waiting session is rebuilt from the database,
   * which starts the game once all seats are filled, and the new state is
   * sent to everyone already in the room. Sessions of started games are left
   * alone, unless the game was closed in the database.
   */
  public async refreshSeatsAfterJoin(
    gameId: string,
    closed = false,
    beforeRefresh?: () => Promise<void>
  ): Promise<GameSession | undefined> {
    return this.withGameLock(gameId, async () => {
      // A join already holding this lock must finish registering its socket
      // before HTTP leave revokes subscriptions and publishes the new seats.
      if (beforeRefresh) await beforeRefresh();
      const existing = this.sessions.get(gameId);
      if (!existing) {
        return undefined;
      }
      if (!closed && existing.session.getGameState().gameStatus !== 'waiting') {
        return existing.session;
      }
      existing.session.terminate('session_cleanup');
      this.removeSession(gameId);
      if (closed) return undefined;
      const fresh = await this.getOrCreateSession(gameId);
      await fresh.broadcastCurrentState();
      return fresh;
    });
  }

  public getSession(gameId: string): GameSession | undefined {
    const entry = this.sessions.get(gameId);
    // Failed writes leave a speculative board in the now-terminated engine.
    // Reload only through getOrCreateSession under the game lock.
    if (entry?.session.needsReload) {
      this.removeSession(gameId);
      return undefined;
    }
    if (entry) {
      // Update last activity time on access
      entry.lastActivityAt = Date.now();
      return entry.session;
    }
    return undefined;
  }

  /**
   * Whether a session exists, without counting as activity (getSession
   * refreshes lastActivityAt, so housekeeping that polled it kept every
   * session alive forever).
   */
  public hasSession(gameId: string): boolean {
    return this.sessions.has(gameId);
  }

  public removeSession(gameId: string): void {
    const entry = this.sessions.get(gameId);

    // Keep the ringrift_game_session_status_current gauge in sync when a
    // session is explicitly torn down. We decrement the gauge for the
    // session's last known derived status kind, if available.
    if (entry) {
      try {
        const snapshot = entry.session.getSessionStatusSnapshot();
        const currentKind = snapshot?.kind ?? null;
        if (currentKind) {
          getMetricsService().updateGameSessionStatusCurrent(currentKind, null);
        }
      } catch (err) {
        logger.warn('Failed to update session status gauge on removeSession', {
          gameId,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }

    this.pendingInitializations.delete(gameId);
    this.sessions.delete(gameId);
    globalAIEngine.clearGame(gameId);
  }

  /**
   * Get the current number of tracked sessions (for monitoring).
   */
  public getSessionCount(): number {
    return this.sessions.size;
  }

  /**
   * Touch a session to update its last activity timestamp.
   * Call this when significant activity occurs (moves, choices, etc.).
   */
  public touchSession(gameId: string): void {
    const entry = this.sessions.get(gameId);
    if (entry) {
      entry.lastActivityAt = Date.now();
    }
  }

  /** Per-game queue of holders in this process (works with or without Redis). */
  private readonly localLockTails = new Map<string, Promise<void>>();
  /** Redis lock TTL; a heartbeat keeps it alive while the holder runs. */
  public lockTtlSeconds = 15;
  /**
   * How long a caller waits for the lock before "Game is busy". Strong AI
   * turns run under the lock for up to ~90 s, so this has to outlast them
   * (it was ~6.75 s, so a resign or reconnect during a level-8+ AI turn
   * failed).
   */
  public lockMaxWaitMs = 120_000;

  /**
   * Execute an operation holding the game's lock.
   *
   * - In this process, holders of the same game run one at a time (a queue),
   *   also when Redis is absent (before: no lock at all).
   * - Across processes, a Redis lock with a per-holder token: released only
   *   by its holder, and extended by a heartbeat while the operation runs
   *   (before: a 15 s TTL that strong AI turns outlived, after which other
   *   operations ran concurrently, and an unconditional DEL that could free
   *   another holder's lock).
   *
   * Not re-entrant: a nested call for the same game waits (and, under Redis,
   * always did). The only in-session user is the decision-timeout timer,
   * which must queue behind a running holder, not slip past it.
   */
  public async withGameLock<T>(gameId: string, operation: () => Promise<T>): Promise<T> {
    this.assertRunning();
    const previous = this.localLockTails.get(gameId) ?? Promise.resolve();
    let releaseLocal!: () => void;
    const mine = new Promise<void>((resolve) => (releaseLocal = resolve));
    const tail = previous.then(() => mine);
    this.localLockTails.set(gameId, tail);

    try {
      await this.waitForLocalTurn(previous, gameId);
      this.assertRunning();
      return await this.withRedisLock(gameId, operation);
    } finally {
      releaseLocal();
      // Drop the queue entry only once everyone ahead has finished too: a
      // waiter that timed out must not let the next caller skip a holder
      // that is still running.
      void tail.then(() => {
        if (this.localLockTails.get(gameId) === tail) {
          this.localLockTails.delete(gameId);
        }
      });
    }
  }

  private async waitForLocalTurn(previous: Promise<void>, gameId: string): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        getMetricsService().recordLockAcquisition('failed');
        reject(new Error('Game is busy, please try again'));
      }, this.lockMaxWaitMs);
    });
    try {
      await Promise.race([previous, timeout]);
    } catch (err) {
      logger.warn('Timed out waiting for the game lock in this process', { gameId });
      throw err;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  private async withRedisLock<T>(gameId: string, operation: () => Promise<T>): Promise<T> {
    const cacheService = getCacheService();
    const metrics = getMetricsService();

    if (!cacheService) {
      // No Redis: the in-process queue above is the only lock.
      return operation();
    }

    const lockKey = `lock:game:${gameId}`;
    const ttlSeconds = this.lockTtlSeconds;
    const token = randomUUID();
    const deadline = Date.now() + this.lockMaxWaitMs;
    const retryDelayMs = 250;

    for (let i = 0; ; i++) {
      this.assertRunning();
      const acquired = await cacheService.acquireLock(lockKey, ttlSeconds, token);
      if (acquired) {
        // Record acquisition outcome: 'acquired' on first try, 'contention' if retries were needed
        metrics.recordLockAcquisition(i === 0 ? 'acquired' : 'contention');

        const heartbeat = setInterval(
          () => {
            void cacheService
              .extendLock(lockKey, token, ttlSeconds)
              .then((ok) => {
                if (!ok) {
                  logger.warn('Lost the game lock while holding it', { gameId });
                }
              })
              .catch((err) => {
                logger.warn('Failed to extend game lock heartbeat', {
                  gameId,
                  error: err instanceof Error ? err.message : String(err),
                });
              });
          },
          Math.max(10, (ttlSeconds * 1000) / 3)
        );
        const startTime = Date.now();
        try {
          this.assertRunning();
          return await operation();
        } finally {
          clearInterval(heartbeat);
          const elapsed = Date.now() - startTime;
          metrics.recordLockHoldDuration(elapsed);
          if (elapsed > ttlSeconds * 500) {
            logger.info('Long game lock hold (kept alive by heartbeat)', {
              gameId,
              elapsedMs: elapsed,
              ttlSeconds,
            });
          }
          try {
            await cacheService.releaseLock(lockKey, token);
          } catch (releaseErr) {
            logger.warn('Failed to release game lock', {
              gameId,
              lockKey,
              error: releaseErr instanceof Error ? releaseErr.message : String(releaseErr),
            });
          }
        }
      }

      // Record retry attempt (contention)
      metrics.recordLockContentionRetry();
      if (Date.now() >= deadline) {
        break;
      }
      const backoffDelay = retryDelayMs * Math.min(2 ** i, 4);
      await new Promise((resolve) => setTimeout(resolve, backoffDelay));
    }

    metrics.recordLockAcquisition('failed');
    throw new Error('Game is busy, please try again');
  }
}
