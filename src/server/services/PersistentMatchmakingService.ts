import { MatchmakingPreferences, MatchmakingStatus } from '../../shared/types/websocket';
import { BoardType as PrismaBoardType, GameStatus } from '@prisma/client';
import { getDatabaseClient } from '../database/connection';
import { serializableWrite } from '../database/serializableWrite';
import type { WebSocketServer } from '../websocket/server';
import { logger } from '../utils/logger';
import { v4 as uuidv4 } from 'uuid';
import crypto from 'crypto';
import os from 'os';
import { rulesForNewGame } from '../../shared/engine/standardRules';
import { generateGameSeed } from '../../shared/utils/rng';

type Cancellation = 'cancelled_user' | 'cancelled_disconnect' | 'expired';
interface Admission {
  socketId: string;
  cancel?: Cancellation;
}
class TicketChanged extends Error {}

interface QueueEntry {
  id: string;
  ticketId: string;
  userId: string;
  socketId: string;
  preferences: MatchmakingPreferences;
  rating: number;
  joinedAt: Date;
  joinOrder: number;
  matchCreationInProgress?: boolean;
}

/**
 * Persistent Matchmaking Service
 *
 * Extends the basic MatchmakingService with database persistence:
 * - Ticket history survives restarts. A live search belongs to one connected socket.
 * - Multi-instance support via heartbeats
 * - Analytics tracking for match quality
 */
export class PersistentMatchmakingService {
  private localQueue: Map<string, QueueEntry> = new Map(); // userId -> entry
  private nextJoinOrder = 0;
  private matchCheckInterval: NodeJS.Timeout | null = null;
  private heartbeatInterval: NodeJS.Timeout | null = null;
  private matchCheckInFlight = false;
  private heartbeatInFlight = false;
  private readonly MATCH_CHECK_INTERVAL_MS = 5000;
  private readonly HEARTBEAT_INTERVAL_MS = 10000;
  private readonly RATING_EXPANSION_RATE = 50;
  private readonly MAX_WAIT_TIME_MS = 60000;
  private readonly serverId: string;
  private readonly initialized: Promise<void>;
  private readonly admissions = new Map<string, Admission>();
  private stopped = false;

  constructor(private wsServer: WebSocketServer) {
    this.serverId = `${os.hostname()}-${process.pid}`;
    this.initialized = this.initialize();
  }

  private async initialize() {
    await this.retireOrphans();
    if (this.stopped) return;
    this.startMatchmakingLoop();
    this.startHeartbeatLoop();

    logger.info('PersistentMatchmakingService initialized', {
      serverId: this.serverId,
      localQueueSize: this.localQueue.size,
    });
  }

  /** A new tab for a signed-in account did not request a rated game.
   * Retire tickets from dead hosts only after three missed heartbeats.
   * Recheck the observed owner and timestamp inside the cancellation. */
  private async retireOrphans() {
    const db = getDatabaseClient();
    if (!db) return;
    try {
      const staleThreshold = new Date(Date.now() - this.HEARTBEAT_INTERVAL_MS * 3);
      const stale = await db.matchmakingQueue.findMany({
        where: { status: 'searching', lastHeartbeat: { lt: staleThreshold } },
        select: {
          id: true,
          userId: true,
          ticketId: true,
          joinedAt: true,
          lastHeartbeat: true,
          serverId: true,
        },
        orderBy: { lastHeartbeat: 'asc' },
        take: 100,
      });
      for (const entry of stale) {
        if (this.stopped) break;
        if (this.localQueue.get(entry.userId)?.id === entry.id) continue;
        await this.cancelQueueEntry(entry, 'cancelled_disconnect', entry);
      }
    } catch (error) {
      logger.warn('Matchmaking recovery failed', { error });
    }
  }

  public async addToQueue(
    userId: string,
    socketId: string,
    preferences: MatchmakingPreferences,
    rating: number
  ): Promise<string | undefined> {
    if (this.admissions.has(userId)) throw new Error('A search is already starting');
    const pending: Admission = { socketId };
    this.admissions.set(userId, pending);
    try {
      await this.initialized;
      if (pending.cancel || this.stopped || !this.wsServer.hasLiveSocket(userId, socketId)) return;
      const current = this.localQueue.get(userId);
      if (current) {
        if (current.socketId !== socketId) throw new Error('Already searching in another tab');
        this.emitStatus(current);
        return current.ticketId;
      }
      const db = getDatabaseClient();
      if (!db) throw new Error('Matchmaking database unavailable');
      const ticketId = uuidv4();
      const joinedAt = new Date();
      // Writes can finish in reverse order, even for tickets in the same millisecond.
      const joinOrder = this.nextJoinOrder++;
      const stored = await serializableWrite(db, async (tx) => {
        const row = await tx.matchmakingQueue.create({
          data: {
            ticketId,
            userId,
            boardType: preferences.boardType as PrismaBoardType,
            ratingRangeMin: preferences.ratingRange.min,
            ratingRangeMax: preferences.ratingRange.max,
            timeControlMin: preferences.timeControl.min,
            timeControlMax: preferences.timeControl.max,
            rating,
            joinedAt,
            serverId: this.serverId,
            status: 'searching',
          },
        });
        await tx.matchmakingMetrics.create({
          data: {
            ticketId,
            userId,
            boardType: row.boardType,
            rating,
            joinedAt,
            outcome: null,
            queueSizeAtJoin: this.localQueue.size,
          },
        });
        return row;
      });
      if (pending.cancel || this.stopped || !this.wsServer.hasLiveSocket(userId, socketId)) {
        await this.cancelQueueEntry(stored, pending.cancel ?? 'cancelled_disconnect');
        return;
      }
      const entry: QueueEntry = {
        id: stored.id,
        ticketId,
        userId,
        socketId,
        preferences,
        rating,
        joinedAt,
        joinOrder,
      };
      if (this.hasExpired(entry, Date.now())) {
        await this.expireEntry(entry);
        return;
      }
      this.localQueue.set(userId, entry);
      this.admissions.delete(userId);
      this.emitStatus(entry);
      await this.findMatch(entry);
      return ticketId;
    } finally {
      if (this.admissions.get(userId) === pending) this.admissions.delete(userId);
    }
  }

  public async removeFromQueue(
    userId: string,
    socketId?: string,
    outcome: Cancellation = 'cancelled_user'
  ): Promise<void> {
    const pending = this.admissions.get(userId);
    if (pending && (!socketId || pending.socketId === socketId)) pending.cancel = outcome;
    const entry = this.localQueue.get(userId);
    if (!entry || (socketId && entry.socketId !== socketId)) return;
    this.localQueue.delete(userId);
    if (outcome === 'expired') return this.expireEntry(entry);
    await this.cancelQueueEntry(entry, outcome);
  }

  private async expireEntry(entry: QueueEntry) {
    // No ticket ID goes over the wire. End the local search before an await
    // lets a new search (or even a match) reach this socket first.
    try {
      this.emitStatus(entry, false);
    } finally {
      await this.cancelQueueEntry(entry, 'expired');
    }
  }

  private async cancelQueueEntry(
    entry: Pick<QueueEntry, 'id' | 'ticketId' | 'joinedAt'>,
    outcome: Cancellation,
    observed?: { serverId: string | null; lastHeartbeat: Date }
  ) {
    const db = getDatabaseClient();
    if (!db) throw new Error('Matchmaking database unavailable');
    const now = new Date();
    await serializableWrite(db, async (tx) => {
      const updated = await tx.matchmakingQueue.updateMany({
        where: {
          id: entry.id,
          status: 'searching',
          ...(observed
            ? { serverId: observed.serverId, lastHeartbeat: observed.lastHeartbeat }
            : { serverId: this.serverId }),
        },
        data: { status: outcome === 'expired' ? 'expired' : 'cancelled', cancelledAt: now },
      });
      if (!updated.count) return;
      await tx.matchmakingMetrics.updateMany({
        where: { ticketId: entry.ticketId },
        data: { outcome, waitTimeMs: Math.max(0, now.getTime() - entry.joinedAt.getTime()) },
      });
    });
  }

  private startMatchmakingLoop() {
    if (this.matchCheckInterval) return;

    this.matchCheckInterval = setInterval(() => {
      if (this.matchCheckInFlight) return;
      this.matchCheckInFlight = true;
      void this.processQueue()
        .catch((error) => logger.warn('Matchmaking tick failed', { error }))
        .finally(() => {
          this.matchCheckInFlight = false;
        });
    }, this.MATCH_CHECK_INTERVAL_MS);
    this.matchCheckInterval.unref?.();
  }

  private startHeartbeatLoop() {
    if (this.heartbeatInterval) return;

    this.heartbeatInterval = setInterval(() => {
      if (this.heartbeatInFlight) return;
      this.heartbeatInFlight = true;
      void (async () => {
        await this.updateHeartbeat();
        if (!this.stopped) await this.retireOrphans();
      })()
        .catch((error) => logger.warn('Matchmaking heartbeat tick failed', { error }))
        .finally(() => {
          this.heartbeatInFlight = false;
        });
    }, this.HEARTBEAT_INTERVAL_MS);
    this.heartbeatInterval.unref?.();
  }

  private async updateHeartbeat() {
    const prisma = getDatabaseClient();
    if (!prisma) return;

    try {
      const ids = Array.from(this.localQueue.values(), (p) => p.id);
      if (ids.length === 0) return;

      await prisma.matchmakingQueue.updateMany({
        where: {
          id: { in: ids },
          serverId: this.serverId,
          status: 'searching',
        },
        data: {
          lastHeartbeat: new Date(),
        },
      });
    } catch (err) {
      logger.warn('Failed to update heartbeat', {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private async processQueue() {
    await this.cleanupStaleEntries();

    const entries = Array.from(this.localQueue.values()).sort((a, b) => a.joinOrder - b.joinOrder);

    const matchedUserIds = new Set<string>();

    for (const entry of entries) {
      if (this.stopped) return;
      if (matchedUserIds.has(entry.userId)) continue;
      if (entry.matchCreationInProgress) continue;

      const match = await this.findMatch(entry);
      if (match) {
        matchedUserIds.add(entry.userId);
        matchedUserIds.add(match.userId);
      } else {
        if (this.isCurrent(entry)) this.emitStatus(entry);
      }
    }
  }

  private hasExpired(entry: QueueEntry, now: number): boolean {
    return now - entry.joinedAt.getTime() > this.MAX_WAIT_TIME_MS * 2;
  }

  private async cleanupStaleEntries(): Promise<void> {
    for (const entry of [...this.localQueue.values()]) {
      // Closing sockets during a restart is not a player cancellation.
      if (this.stopped) return;
      if (this.localQueue.get(entry.userId) !== entry) continue;
      const connected = this.isCurrent(entry);
      // A direct join can still be awaiting a committed match when the expiry timer fires.
      if (connected && entry.matchCreationInProgress) continue;
      if (connected && !this.hasExpired(entry, Date.now())) continue;
      await this.removeFromQueue(
        entry.userId,
        entry.socketId,
        connected ? 'expired' : 'cancelled_disconnect'
      );
    }
  }

  private acceptsRating(entry: QueueEntry, rating: number, now: number): boolean {
    const wait = Math.min(this.MAX_WAIT_TIME_MS, Math.max(0, now - entry.joinedAt.getTime()));
    const buffer = this.RATING_EXPANSION_RATE * Math.floor(wait / this.MATCH_CHECK_INTERVAL_MS);
    const { min, max } = entry.preferences.ratingRange;
    return rating >= min - buffer && rating <= max + buffer;
  }

  private async findMatch(player: QueueEntry): Promise<QueueEntry | null> {
    const now = Date.now();
    if (!this.isCurrent(player) || player.matchCreationInProgress || this.hasExpired(player, now))
      return null;

    let opponent: QueueEntry | null = null;

    for (const other of this.localQueue.values()) {
      if (other.userId === player.userId || this.hasExpired(other, now)) continue;
      if (opponent && opponent.joinOrder < other.joinOrder) continue;
      if (other.matchCreationInProgress || !this.isCurrent(other)) continue;
      if (other.preferences.boardType !== player.preferences.boardType) continue;

      // Check time control range overlap (both players' ranges must intersect)
      const tcOverlap =
        player.preferences.timeControl.min <= other.preferences.timeControl.max &&
        other.preferences.timeControl.min <= player.preferences.timeControl.max;
      if (!tcOverlap) continue;

      if (
        this.acceptsRating(player, other.rating, now) &&
        this.acceptsRating(other, player.rating, now)
      ) {
        opponent = other;
      }
    }

    if (opponent) {
      return (await this.createMatch(player, opponent)) ? opponent : null;
    }

    return null;
  }

  private isCurrent(entry: QueueEntry): boolean {
    return (
      !this.stopped &&
      this.localQueue.get(entry.userId) === entry &&
      this.wsServer.hasLiveSocket(entry.userId, entry.socketId)
    );
  }

  private async createMatch(player1: QueueEntry, player2: QueueEntry): Promise<boolean> {
    const db = getDatabaseClient();
    if (
      !db ||
      !this.isCurrent(player1) ||
      !this.isCurrent(player2) ||
      player1.matchCreationInProgress ||
      player2.matchCreationInProgress
    )
      return false;
    player1.matchCreationInProgress = true;
    player2.matchCreationInProgress = true;
    const pair = [player1, player2];
    const ids = pair.map((p) => p.id);
    const initialTime = Math.max(
      player1.preferences.timeControl.min,
      player2.preferences.timeControl.min
    );
    const ratingDiff = Math.abs(player1.rating - player2.rating);
    const matchQualityScore = Math.max(0, 1 - ratingDiff / (this.RATING_EXPANSION_RATE * 12));
    let gameId: string;
    try {
      gameId = await serializableWrite(db, async (tx) => {
        // A retry can start after shutdown even when the first claim began earlier.
        if (this.stopped) throw new TicketChanged();
        const claimed = await tx.matchmakingQueue.updateMany({
          where: { id: { in: ids }, status: 'searching', serverId: this.serverId },
          data: { status: 'matching' },
        });
        if (claimed.count !== 2 || !pair.every((p) => this.isCurrent(p))) throw new TicketChanged();
        const now = new Date();
        const game = await tx.game.create({
          data: {
            boardType: player1.preferences.boardType as PrismaBoardType,
            maxPlayers: 2,
            timeControl: { type: 'rapid', initialTime, increment: 0 },
            isRated: true,
            allowSpectators: true,
            player1Id: player1.userId,
            player2Id: player2.userId,
            status: GameStatus.active,
            startedAt: now,
            gameState: {
              rulesOptions: { ...rulesForNewGame(player1.preferences.boardType, 2) },
            },
            rngSeed: generateGameSeed(),
            inviteCode: crypto.randomBytes(6).toString('base64url').slice(0, 8),
          },
          select: { id: true },
        });
        for (const player of pair) {
          await tx.matchmakingQueue.update({
            where: { id: player.id, status: 'matching', serverId: this.serverId },
            data: {
              status: 'matched',
              matchedAt: now,
              gameId: game.id,
              matchedWithId: player === player1 ? player2.id : player1.id,
            },
          });
          await tx.matchmakingMetrics.updateMany({
            where: { ticketId: player.ticketId },
            data: {
              outcome: 'matched',
              matchedAt: now,
              waitTimeMs: Math.max(0, now.getTime() - player.joinedAt.getTime()),
              ratingDiff,
              matchQualityScore,
              queueSizeAtMatch: this.localQueue.size,
            },
          });
        }
        if (!pair.every((p) => this.isCurrent(p))) throw new TicketChanged();
        return game.id;
      });
    } catch (error) {
      // Throwing inside the callback rolled back this pair. Leave the tickets
      // to normal heartbeat expiry instead of starting a recovery read.
      if (this.stopped && error instanceof TicketChanged) return false;
      // A lost acknowledgement can follow a successful commit. Only retain
      // tickets that are still searching here. Never undo a committed match.
      if (!(error instanceof TicketChanged))
        logger.warn('Match transaction failed', {
          error: error instanceof Error ? error.message : String(error),
        });
      try {
        const stored = await db.matchmakingQueue.findMany({
          where: { id: { in: ids } },
          select: { id: true, status: true, serverId: true, gameId: true },
        });
        for (const p of pair) {
          const row = stored.find((r) => r.id === p.id);
          if (this.localQueue.get(p.userId) !== p) continue;
          if (row?.status === 'searching' && row.serverId === this.serverId) continue;
          this.localQueue.delete(p.userId);
          if (row?.status === 'matched' && row.gameId) this.notifyMatch(p, row.gameId);
          else this.emitStatus(p, false);
        }
      } catch (recoveryError) {
        logger.warn('Match transaction recovery lookup failed', {
          error: recoveryError instanceof Error ? recoveryError.message : String(recoveryError),
        });
      }
      return false;
    } finally {
      player1.matchCreationInProgress = false;
      player2.matchCreationInProgress = false;
    }
    // Transport errors must never turn a committed match back into two searches.
    for (const player of pair) {
      if (this.localQueue.get(player.userId) === player) this.localQueue.delete(player.userId);
      this.notifyMatch(player, gameId);
    }
    return true;
  }

  private notifyMatch(player: QueueEntry, gameId: string) {
    try {
      this.wsServer.sendToUser(player.userId, 'match-found', { gameId }, player.socketId);
    } catch (error) {
      logger.warn('Match committed but notice failed', {
        gameId,
        userId: player.userId,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  private emitStatus(entry: QueueEntry, inQueue = true) {
    const now = Date.now();
    const waitTime = Math.max(0, now - entry.joinedAt.getTime());
    let position = 0;
    if (inQueue) {
      position = 1;
      for (const other of this.localQueue.values()) {
        if (other.joinOrder < entry.joinOrder && !this.hasExpired(other, now)) position++;
      }
    }

    const baseEstimate = 30000;
    const estimatedWaitTime = Math.max(5000, baseEstimate - waitTime);

    const status: MatchmakingStatus = {
      inQueue,
      estimatedWaitTime,
      queuePosition: position,
      searchCriteria: entry.preferences,
    };

    this.wsServer.sendToUser(entry.userId, 'matchmaking-status', status, entry.socketId);
  }

  /**
   * Get current queue statistics
   */
  public getQueueStats(): {
    queueSize: number;
    byBoardType: Record<string, number>;
    avgWaitTime: number;
  } {
    const entries = Array.from(this.localQueue.values());
    const now = Date.now();

    const byBoardType: Record<string, number> = {};
    let totalWaitTime = 0;

    for (const entry of entries) {
      const key = entry.preferences.boardType;
      byBoardType[key] =
        (Object.prototype.hasOwnProperty.call(byBoardType, key) ? byBoardType[key] : 0) + 1;
      totalWaitTime += Math.max(0, now - entry.joinedAt.getTime());
    }

    return {
      queueSize: entries.length,
      byBoardType,
      avgWaitTime: entries.length > 0 ? totalWaitTime / entries.length : 0,
    };
  }

  /**
   * Clean up on shutdown
   */
  public async shutdown() {
    this.stopped = true;
    await this.initialized;
    if (this.matchCheckInterval) {
      clearInterval(this.matchCheckInterval);
      this.matchCheckInterval = null;
    }
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }

    // Remaining tickets expire after missed heartbeats on a running instance.
    logger.info('PersistentMatchmakingService shutdown', {
      serverId: this.serverId,
      queueSize: this.localQueue.size,
    });
  }
}
