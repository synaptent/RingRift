/**
 * LocalGameStorage - IndexedDB fallback for game recording when AI service is unavailable.
 *
 * Stores completed games locally in the browser, with the ability to sync
 * to the server when the AI service becomes available again.
 */

import type { GameState } from '../../shared/types/game';

const DB_NAME = 'RingRiftGameStorage';
const DB_VERSION = 1;
const OPEN_TIMEOUT_MS = 5_000;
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

    let abandoned = false;
    const timer = setTimeout(() => fail('Opening IndexedDB timed out'), OPEN_TIMEOUT_MS);

    function fail(message: string) {
      if (abandoned) return;
      abandoned = true;
      clearTimeout(timer);
      reject(new Error(message));
    }

    request.onblocked = () => fail('Opening IndexedDB was blocked by another tab');
    request.onerror = () => fail('Failed to open IndexedDB');

    request.onsuccess = () => {
      clearTimeout(timer);
      // The browser cannot cancel an open request. A late connection must not
      // start a transaction for a save we already reported as unsuccessful.
      if (abandoned) {
        request.result.close();
        return;
      }
      resolve(request.result);
    };

    request.onupgradeneeded = (event) => {
      if (abandoned) {
        request.transaction?.abort();
        return;
      }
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
  // Older guest recordings may have only one marker. A conflicting or
  // unknown setting leaves ownership ambiguous, even when sync is blocked.
  return (
    !!data &&
    typeof data === 'object' &&
    !Array.isArray(data) &&
    (data.localOnly === true || data.syncPolicy === 'local_only') &&
    (data.localOnly === undefined || data.localOnly === true) &&
    (data.syncPolicy === undefined || data.syncPolicy === 'local_only') &&
    (data.skipServerSync === undefined || data.skipServerSync === true)
  );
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

// Avoid a single getAll result holding every replay on the device. The
// boolean synced field cannot serve as an IndexedDB index key.
function forEachPending(visit: (record: LocalGameRecord) => void): Promise<void> {
  return withStore('readonly', (store) => {
    const request = store.openCursor();
    request.onsuccess = () => {
      const cursor = request.result;
      if (!cursor) return;
      const record = cursor.value as LocalGameRecord;
      if (record.synced === false && allowsSync(record.metadata)) visit(record);
      cursor.continue();
    };
    return () => undefined;
  });
}

/**
 * Get queued games. Reject on read failure so callers can distinguish an
 * inaccessible queue from a successfully verified empty queue.
 */
export async function getUnsyncedGames(): Promise<LocalGameRecord[]> {
  const games: LocalGameRecord[] = [];
  await forEachPending((record) => games.push(record));
  return games;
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
  let count = 0;
  await forEachPending(() => {
    count++;
  });
  return count;
}

// IndexedDB can contain older or corrupt rows. Never infer an age from a
// partial date, an implicit local timezone or a value coerced to a string.
function isOlderThan(createdAt: unknown, cutoff: number): boolean {
  if (
    typeof createdAt !== 'string' ||
    !/^\d{4}-\d{2}-\d{2}T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})$/.test(
      createdAt
    )
  )
    return false;

  // Date.parse can normalize an impossible date like February 30 into March.
  // Check the calendar day before applying the timestamp's zone offset.
  const day = createdAt.slice(0, 10);
  const calendar = new Date(day);
  return (
    Number.isFinite(calendar.getTime()) &&
    calendar.toISOString().startsWith(day) &&
    Date.parse(createdAt) < cutoff
  );
}

/**
 * Clear synced games older than a nonnegative whole number of calendar days.
 */
export async function cleanupSyncedGames(daysOld = 7): Promise<number> {
  if (!Number.isSafeInteger(daysOld) || daysOld < 0) return 0;

  try {
    const cutoffDate = new Date();
    const cutoff = cutoffDate.setDate(cutoffDate.getDate() - daysOld);
    if (!Number.isFinite(cutoff)) return 0;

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
            isOlderThan(record.createdAt, cutoff)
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
