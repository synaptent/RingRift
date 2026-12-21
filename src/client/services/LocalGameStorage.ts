/**
 * LocalGameStorage - IndexedDB fallback for game recording when AI service is unavailable.
 *
 * Stores completed games locally in the browser, with the ability to sync
 * to the server when the AI service becomes available again.
 */

import type { GameState } from '../../shared/types/game';

const DB_NAME = 'RingRiftGameStorage';
const DB_VERSION = 1;
const STORE_NAME = 'pendingGames';

export interface LocalGameRecord {
  id: string;
  initialState: GameState;
  finalState: GameState;
  moves: unknown[];
  metadata: {
    source: string;
    boardType: string;
    numPlayers: number;
    playerTypes: string[];
    victoryReason?: string;
    winnerPlayerNumber?: number | null;
    gameId?: string;
    submittedForTraining?: boolean;
    localOnly?: boolean;
    skipServerSync?: boolean;
    syncPolicy?: 'sync_when_available' | 'local_only';
    [key: string]: unknown;
  };
  createdAt: string;
  synced: boolean;
}

/**
 * Open the IndexedDB database.
 */
function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onerror = () => {
      reject(new Error('Failed to open IndexedDB'));
    };

    request.onsuccess = () => {
      resolve(request.result);
    };

    request.onupgradeneeded = (event) => {
      const db = (event.target as IDBOpenDBRequest).result;

      // Create the pending games store
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        store.createIndex('synced', 'synced', { unique: false });
        store.createIndex('createdAt', 'createdAt', { unique: false });
      }
    };
  });
}

/**
 * Generate a unique ID for a local game record.
 */
function generateId(): string {
  return `local-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
}

// Old clients used synced=true to suppress uploads of private recordings.
// Only a receipt for an uploadable game makes the local copy disposable.
function allowsSync(metadata: LocalGameRecord['metadata']): boolean {
  // IndexedDB rows are untyped at runtime. Older account saves omit the
  // optional flags, but an unknown policy must never permit upload or deletion.
  return (
    !!metadata &&
    typeof metadata === 'object' &&
    !Array.isArray(metadata) &&
    typeof metadata.source === 'string' &&
    metadata.source.trim().length > 0 &&
    (metadata.localOnly === undefined || metadata.localOnly === false) &&
    (metadata.skipServerSync === undefined || metadata.skipServerSync === false) &&
    (metadata.syncPolicy === undefined || metadata.syncPolicy === 'sync_when_available')
  );
}

// IndexedDB can still abort (for instance at quota) after a successful request.
// Read the result only when the entire transaction has committed.
async function withStore<T>(
  mode: IDBTransactionMode,
  run: (store: IDBObjectStore) => () => T
): Promise<T> {
  const db = await openDatabase();
  try {
    const result = await new Promise<() => T>((resolve, reject) => {
      const tx = db.transaction([STORE_NAME], mode);
      tx.onabort = () => reject(tx.error ?? new Error('Game storage transaction aborted'));
      const read = run(tx.objectStore(STORE_NAME));
      tx.oncomplete = () => resolve(read);
    });
    return result();
  } finally {
    db.close();
  }
}

/**
 * Store a game locally in IndexedDB.
 */
export async function storeGameLocally(
  initialState: GameState,
  finalState: GameState,
  moves: unknown[],
  metadata: LocalGameRecord['metadata']
): Promise<{ success: boolean; id: string }> {
  try {
    const record: LocalGameRecord = {
      id: generateId(),
      initialState,
      finalState,
      moves,
      metadata,
      createdAt: new Date().toISOString(),
      synced: false,
    };

    return await withStore('readwrite', (store) => {
      store.add(record);
      return () => ({ success: true, id: record.id });
    });
  } catch (error) {
    console.error('[LocalGameStorage] Failed to store game:', error);
    return { success: false, id: '' };
  }
}

export type GuestGameSummary = Pick<LocalGameRecord, 'id' | 'createdAt'> & {
  boardType: string;
  numPlayers: number;
  totalMoves: number;
};

function guestSave(record: LocalGameRecord): boolean {
  const data = record.metadata;
  return !!data && (data.localOnly === true || data.syncPolicy === 'local_only');
}

// Read one page of summaries on explicit request only. Never expose a queued
// account upload to a guest, including after that account signs out.
export function listGuestGames(offset = 0, limit = 8): Promise<GuestGameSummary[]> {
  return withStore('readonly', (store) => {
    const page: GuestGameSummary[] = [];
    const request = store.index('createdAt').openCursor(null, 'prev');
    let seen = 0;
    request.onsuccess = () => {
      const cursor = request.result;
      if (!cursor) return;
      const record = cursor.value as LocalGameRecord;
      if (guestSave(record) && seen++ >= offset) {
        page.push({
          id: record.id,
          createdAt: record.createdAt,
          boardType: record.metadata.boardType,
          numPlayers: record.metadata.numPlayers,
          totalMoves: record.moves?.length ?? 0,
        });
      }
      if (page.length < limit) cursor.continue();
    };
    return () => page;
  });
}

export function getGuestGame(id: string): Promise<LocalGameRecord | null> {
  return withStore('readonly', (store) => {
    const request = store.get(id);
    return () => {
      const row = request.result as LocalGameRecord | undefined;
      return row && guestSave(row) ? row : null;
    };
  });
}

/**
 * Get queued games. Reject on read failure so callers can distinguish an
 * inaccessible queue from a successfully verified empty queue.
 */
export async function getUnsyncedGames(): Promise<LocalGameRecord[]> {
  return withStore('readonly', (store) => {
    const request = store.getAll();
    return () =>
      (request.result as LocalGameRecord[]).filter(
        (record) => record.synced === false && allowsSync(record.metadata)
      );
  });
}

/**
 * Mark a game as synced (after successfully uploading to server).
 */
export async function markGameSynced(id: string): Promise<boolean> {
  try {
    return await withStore('readwrite', (store) => {
      const request = store.get(id);
      let found = false;
      request.onsuccess = () => {
        const record = request.result as LocalGameRecord | undefined;
        if (record && allowsSync(record.metadata)) {
          store.put({ ...record, synced: true });
          found = true;
        }
      };
      return () => found;
    });
  } catch (error) {
    console.error('[LocalGameStorage] Failed to mark game synced:', error);
    return false;
  }
}

/**
 * Delete a synced game from local storage.
 */
export async function deleteGame(id: string): Promise<boolean> {
  try {
    return await withStore('readwrite', (store) => {
      store.delete(id);
      return () => true;
    });
  } catch (error) {
    console.error('[LocalGameStorage] Failed to delete game:', error);
    return false;
  }
}

/**
 * Get the count of pending (unsynced) games.
 */
export async function getPendingCount(): Promise<number> {
  return (await getUnsyncedGames()).length;
}

/**
 * Clear all synced games older than the specified number of days.
 */
export async function cleanupSyncedGames(daysOld = 7): Promise<number> {
  try {
    const cutoffDate = new Date();
    cutoffDate.setDate(cutoffDate.getDate() - daysOld);
    const cutoffIso = cutoffDate.toISOString();

    return await withStore('readwrite', (store) => {
      const request = store.openCursor();

      let deletedCount = 0;

      request.onsuccess = (event) => {
        const cursor = (event.target as IDBRequest<IDBCursorWithValue>).result;
        if (cursor) {
          const record = cursor.value as LocalGameRecord;
          if (
            record.synced === true &&
            allowsSync(record.metadata) &&
            record.createdAt < cutoffIso
          ) {
            cursor.delete();
            deletedCount++;
          }
          cursor.continue();
        }
      };

      return () => deletedCount;
    });
  } catch (error) {
    console.error('[LocalGameStorage] Failed to cleanup synced games:', error);
    return 0;
  }
}
