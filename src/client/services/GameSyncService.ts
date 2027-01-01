/**
 * GameSyncService - Automatically syncs locally-stored games to server when available.
 *
 * Features:
 * - Periodic sync attempts (every 30 seconds when pending games exist)
 * - Syncs immediately when online event fires
 * - Exponential backoff on repeated failures
 * - Cleans up old synced games
 */

import {
  getUnsyncedGames,
  retryAccountUpload,
  markGameSynced,
  deleteGame,
  getPendingCount,
  cleanupSyncedGames,
  type LocalGameRecord,
} from './LocalGameStorage';
import { getReplayService } from './ReplayService';
import type { Move } from '../../shared/types/game';

const SYNC_INTERVAL_MS = 30_000; // 30 seconds
const MAX_BACKOFF_MS = 300_000; // 5 minutes max
const CLEANUP_INTERVAL_MS = 3600_000; // 1 hour

export type SyncStatus = 'idle' | 'syncing' | 'error' | 'offline';

export interface SyncState {
  status: SyncStatus;
  pendingCount: number;
  lastSyncAttempt: Date | null;
  lastSuccessfulSync: Date | null;
  consecutiveFailures: number;
  /** Earliest manual retry, in epoch milliseconds. The periodic timer may run later. */
  nextRetryAt: number | null;
}

function syncRetryAt({ consecutiveFailures, lastSyncAttempt }: SyncState): number | null {
  if (consecutiveFailures <= 0 || !lastSyncAttempt) return null;
  return (
    lastSyncAttempt.getTime() +
    Math.min(SYNC_INTERVAL_MS * Math.pow(2, consecutiveFailures - 1), MAX_BACKOFF_MS)
  );
}

type SyncListener = (state: SyncState) => void;

class GameSyncServiceImpl {
  private state: SyncState = {
    status: 'idle',
    pendingCount: 0,
    lastSyncAttempt: null,
    lastSuccessfulSync: null,
    consecutiveFailures: 0,
    nextRetryAt: null,
  };

  private listeners: Set<SyncListener> = new Set();
  private syncIntervalId: ReturnType<typeof setInterval> | null = null;
  private cleanupIntervalId: ReturnType<typeof setInterval> | null = null;
  private syncing: { session: symbol; accountId: string | undefined } | null = null;
  private interrupted = false;
  private session = Symbol();
  private accountId?: string;
  private nextCountRead = 0;
  private publishedCountRead = 0;

  /**
   * Start the sync service.
   */
  start(accountId?: string): void {
    if (this.accountId !== accountId) {
      this.stop();
      this.accountId = accountId;
      this.updateState({
        pendingCount: 0,
        lastSyncAttempt: null,
        lastSuccessfulSync: null,
        consecutiveFailures: 0,
        status: 'idle',
      });
    }
    if (this.syncIntervalId !== null) return;
    // Initial pending count check
    void this.refreshPendingCount();

    // Listen for online/offline events
    window.addEventListener('online', this.handleOnline);
    window.addEventListener('offline', this.handleOffline);

    // Start periodic sync
    this.syncIntervalId = setInterval(() => {
      this.attemptSync();
    }, SYNC_INTERVAL_MS);

    // Start periodic cleanup
    this.cleanupIntervalId = setInterval(() => {
      this.cleanupOldGames();
    }, CLEANUP_INTERVAL_MS);

    // A reconnect while stopped had no listener. Reset backoff only if
    // we saw the outage, never just because the sandbox remounted.
    if (!navigator.onLine) {
      this.handleOffline();
    } else if (this.state.status === 'offline') {
      this.handleOnline();
    } else {
      this.attemptSync();
    }
  }

  /**
   * Stop the sync service.
   */
  stop(): void {
    // Invalidate old reads, but let a dispatched upload commit its receipt.
    this.session = Symbol();
    window.removeEventListener('online', this.handleOnline);
    window.removeEventListener('offline', this.handleOffline);

    if (this.syncIntervalId !== null) {
      clearInterval(this.syncIntervalId);
      this.syncIntervalId = null;
    }

    if (this.cleanupIntervalId !== null) {
      clearInterval(this.cleanupIntervalId);
      this.cleanupIntervalId = null;
    }
    if (this.state.status === 'syncing') {
      this.updateState({ status: 'idle' });
    }
  }

  /**
   * Subscribe to state changes.
   */
  subscribe(listener: SyncListener): () => void {
    this.listeners.add(listener);
    // Immediately notify with current state
    listener(this.state);
    return () => this.listeners.delete(listener);
  }

  /**
   * Get current state.
   */
  getState(): SyncState {
    return { ...this.state };
  }

  /**
   * Manually trigger a sync attempt.
   */
  async triggerSync(): Promise<void> {
    await this.attemptSync();
  }

  private handleOnline = (): void => {
    // Network came back online - reset failure count and trigger sync
    const sameAccountSyncing = this.syncing !== null && this.syncing.accountId === this.accountId;
    this.updateState({
      status: sameAccountSyncing ? 'syncing' : 'idle',
      consecutiveFailures: 0,
    });
    this.attemptSync();
  };

  private handleOffline = (): void => {
    if (this.syncing?.session === this.session) this.interrupted = true;
    this.updateState({ status: 'offline' });
  };

  // A reconnect during an upload waits for its receipt and a fresh queue.
  private get interruptedStatus(): SyncStatus | undefined {
    if (!navigator.onLine) return 'offline';
    return this.interrupted ? 'syncing' : undefined;
  }

  // A local save, queue scan and post-upload recount can finish out of order.
  // Only order successful snapshots. A failed read should not discard a useful count.
  private pendingSnapshot(read: number, pendingCount: number) {
    if (read < this.publishedCountRead) return undefined;
    this.publishedCountRead = read;
    return { pendingCount };
  }

  /** Refresh after a local save without triggering uploads or resetting backoff. */
  async refreshPendingCount(expectedAccountId?: string): Promise<void> {
    if (
      expectedAccountId !== undefined &&
      (this.syncIntervalId === null || this.accountId !== expectedAccountId)
    ) {
      return;
    }
    const session = this.session;
    const read = ++this.nextCountRead;
    try {
      const count = await getPendingCount(this.accountId);
      if (session !== this.session) return;
      const snapshot = this.pendingSnapshot(read, count);
      if (snapshot) this.updateState(snapshot);
    } catch (err) {
      console.error('[GameSyncService] Failed to get pending count:', err);
    }
  }

  private async attemptSync(): Promise<void> {
    // Skip if offline, already syncing, or no pending games
    if (this.accountId && this.syncIntervalId === null) return;
    if (!navigator.onLine || this.syncing !== null) {
      return;
    }

    // Get replay service instance and check if it's configured
    const replayService = getReplayService();

    // Skip sync if replay service is not configured (production without AI service URL)
    // This prevents CSP errors from trying to connect to localhost:8001
    if (!replayService.isConfigured()) {
      return;
    }

    const retryAt = syncRetryAt(this.state);
    if (retryAt !== null && Date.now() < retryAt) return;

    // Multiple online, manual and timer triggers can race the same IndexedDB read.
    const session = this.session;
    this.syncing = { session, accountId: this.accountId };
    try {
      await this.syncPendingGames(replayService, session);
    } finally {
      // A restart or reconnect was serialized behind this pass. Coalesce
      // both into one fresh read, after the previous receipt has settled.
      const abandoned = session !== this.session;
      const resume = abandoned || this.interrupted;
      this.syncing = null;
      this.interrupted = false;
      if (resume && this.syncIntervalId !== null) {
        const nextRetry = syncRetryAt(this.state);
        if (
          navigator.onLine &&
          getReplayService().isConfigured() &&
          (nextRetry === null || Date.now() >= nextRetry)
        ) {
          void this.attemptSync();
        } else if (abandoned) {
          if (this.state.status === 'syncing') {
            this.updateState({ status: navigator.onLine ? 'idle' : 'offline' });
          }
          // A lock released by the abandoned pass may now expose queued games.
          void this.refreshPendingCount();
        }
      }
    }
  }

  private async syncPendingGames(
    replayService: ReturnType<typeof getReplayService>,
    session: symbol
  ): Promise<void> {
    const queueRead = ++this.nextCountRead;
    let pendingGames: LocalGameRecord[];
    try {
      pendingGames = await getUnsyncedGames(this.accountId);
    } catch (err) {
      if (session !== this.session) return;
      const paused = this.interruptedStatus;
      if (paused) {
        this.updateState({ status: paused });
        return;
      }
      console.error('[GameSyncService] Failed to get unsynced games:', err);
      this.updateState({
        status: 'error',
        lastSyncAttempt: new Date(),
        consecutiveFailures: this.state.consecutiveFailures + 1,
      });
      return;
    }

    if (session !== this.session) return;
    const queueCount = this.pendingSnapshot(queueRead, pendingGames.length);
    const paused = this.interruptedStatus;
    if (paused) {
      this.updateState({ status: paused, ...queueCount });
      return;
    }
    if (pendingGames.length === 0) {
      this.updateState({ ...queueCount, status: 'idle', consecutiveFailures: 0 });
      return;
    }

    this.updateState({
      status: 'syncing',
      ...queueCount,
      lastSyncAttempt: new Date(),
    });

    const upload = async (game: LocalGameRecord): Promise<boolean | null> => {
      if (session !== this.session || this.interruptedStatus) return null;
      // A receipt for one identity cannot justify deleting a different recording.
      // Older saves may omit IDs, but every ID they do provide must agree.
      const ids = [game.metadata.gameId, game.finalState.id, game.initialState.id].filter(
        (id) => id != null && id !== ''
      );
      const [recordedId] = ids;
      if (ids.some((id) => typeof id !== 'string' || id.trim() !== id || id !== recordedId)) {
        console.warn(
          '[GameSyncService] Inconsistent recording identity, keeping local copy:',
          game.id
        );
        return false;
      }

      // The local key is stable across retries and unique even for old sandbox-local records.
      const legacy = !recordedId || recordedId === 'sandbox-local';
      const gameId = legacy ? game.id : recordedId;
      const result = await replayService.storeGame({
        gameId,
        initialState:
          game.initialState.id === gameId
            ? game.initialState
            : { ...game.initialState, id: gameId },
        finalState:
          game.finalState.id === gameId ? game.finalState : { ...game.finalState, id: gameId },
        moves: game.moves as Move[],
        metadata: {
          ...game.metadata,
          gameId,
        },
      });

      return result.success;
    };

    let syncedCount = 0;
    let failedCount = 0;

    for (const game of pendingGames) {
      if (session !== this.session) return;
      if (this.interruptedStatus) break;
      try {
        if (game.accountId !== undefined) {
          if (!this.accountId || this.accountId !== game.accountId) continue;
          const sent = await retryAccountUpload(game.id, this.accountId, upload);
          if (sent === null) continue;
          if (sent) syncedCount++;
          else failedCount++;
        } else if ((await upload(game)) && (await markGameSynced(game.id))) {
          // Legacy queue records have no owner. Cleanup can retry deletion.
          await deleteGame(game.id);
          syncedCount++;
        } else {
          failedCount++;
        }
      } catch (err) {
        console.error('[GameSyncService] Failed to sync game:', game.id, err);
        failedCount++;
      }
    }

    if (session !== this.session) return;
    const recountRead = ++this.nextCountRead;
    let newPendingCount: number;
    let recountFailed = false;
    try {
      newPendingCount = await getPendingCount(this.accountId);
    } catch (err) {
      if (session !== this.session) return;
      // Account for durable receipts without claiming a successful queue refresh.
      console.error('[GameSyncService] Failed to recount pending games:', err);
      newPendingCount = pendingGames.length - syncedCount;
      recountFailed = true;
    }

    if (session !== this.session) return;
    const interrupted = this.interruptedStatus;
    const failed = recountFailed || (syncedCount === 0 && failedCount > 0);
    if (!interrupted && !recountFailed && failedCount > 0) {
      console.warn(
        syncedCount > 0
          ? `[GameSyncService] Partial sync: ${syncedCount} synced, ${failedCount} failed`
          : `[GameSyncService] Sync failed: ${failedCount} games could not be synced`
      );
    }
    this.updateState({
      status: interrupted ?? (failed ? 'error' : 'idle'),
      // A failed recount only gives an estimate based on the original queue.
      ...this.pendingSnapshot(recountFailed ? queueRead : recountRead, newPendingCount),
      lastSuccessfulSync: syncedCount > 0 ? new Date() : this.state.lastSuccessfulSync,
      consecutiveFailures: interrupted
        ? this.state.consecutiveFailures
        : failed
          ? this.state.consecutiveFailures + 1
          : 0,
    });
  }

  private async cleanupOldGames(): Promise<void> {
    try {
      // Clean games synced more than 7 days ago to save local storage
      await cleanupSyncedGames(7, this.accountId);
    } catch (err) {
      console.error('[GameSyncService] Failed to cleanup old games:', err);
    }
  }

  private updateState(partial: Partial<SyncState>): void {
    const next = { ...this.state, ...partial };
    this.state = { ...next, nextRetryAt: syncRetryAt(next) };
    this.notifyListeners();
  }

  private notifyListeners(): void {
    for (const listener of this.listeners) {
      try {
        listener(this.state);
      } catch (err) {
        console.error('[GameSyncService] Listener error:', err);
      }
    }
  }
}

// Singleton instance
export const GameSyncService = new GameSyncServiceImpl();

/**
 * React hook for using the sync service.
 */
export function useGameSync(): SyncState & { triggerSync: () => Promise<void> } {
  // This would need React imports, so we'll provide a simple subscription-based API
  // The actual hook will be in the component
  return {
    ...GameSyncService.getState(),
    triggerSync: () => GameSyncService.triggerSync(),
  };
}
