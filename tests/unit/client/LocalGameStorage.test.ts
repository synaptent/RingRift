/**
 * LocalGameStorage tests
 *
 * These tests install a lightweight in-memory IndexedDB stub so that
 * LocalGameStorage can be exercised in a jsdom environment without
 * external polyfills.
 */

import { act, renderHook, waitFor } from '@testing-library/react';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import {
  continueRecording,
  useSandboxPersistence,
} from '../../../src/client/hooks/useSandboxPersistence';
import { GameSyncService } from '../../../src/client/services/GameSyncService';
import { createTestGameState, createTestMove } from '../../utils/fixtures';
import type { LocalGameRecord } from '../../../src/client/services/LocalGameStorage';

// ─────────────────────────────────────────────────────────────────────────────
// Minimal IndexedDB stub
// ─────────────────────────────────────────────────────────────────────────────

type AnyRequest = {
  result?: unknown;
  onsuccess: ((ev: { target: AnyRequest }) => void) | null;
  onerror: (() => void) | null;
};

let abortNextWrite = false;
let holdNextAdd: ((done: () => void) => void) | undefined;
let abortNextDelete = false;
let abortNextPut = false;
let holdNextDelete: ((done: () => void) => void) | undefined;
let deleteAttempts = 0;
let abortNextRead = false;
let abortAfterFirstRow = false;
let readStats = { bulk: 0, cursors: 0, maxBatch: 0 };
const storeData = new Map<string, LocalGameRecord>();

function createRequest(initialResult?: unknown): AnyRequest {
  return {
    result: initialResult,
    onsuccess: null,
    onerror: null,
  };
}

// IDBKeyRange.only stub used by LocalGameStorage
(globalThis as any).IDBKeyRange = {
  only(value: unknown) {
    return { value };
  },
};

// Basic IndexedDB stub sufficient for LocalGameStorage use-cases.
(globalThis as any).indexedDB = {
  open(_name: string, _version: number) {
    const db = {
      objectStoreNames: {
        contains(storeName: string) {
          // We create the store lazily; from the LocalGameStorage perspective
          // this simply needs to be false on first open so createObjectStore
          // is invoked.
          return storeName === 'pendingGames' && storeData.size > 0;
        },
      },
      createObjectStore(_storeName: string, _options: { keyPath: string }) {
        return {
          // Index creation is a no-op in this stub; indices are inferred at
          // query time from the stored records.
          createIndex: () => {},
        };
      },
      transaction(_stores: string[], _mode: 'readonly' | 'readwrite') {
        let putQueued = false;
        let aborted = false;
        const transaction: {
          objectStore: () => {
            add: (record: LocalGameRecord) => AnyRequest;
            get: (id: string) => AnyRequest;
            put: (record: LocalGameRecord) => AnyRequest;
            delete: (id: string) => AnyRequest;
            getAll: () => AnyRequest;
            openCursor: () => AnyRequest;
            index: (name: string) => {
              getAll: (range: { value: unknown }) => AnyRequest;
              count: (range: { value: unknown }) => AnyRequest;
              openCursor: (range: { value: unknown }) => AnyRequest;
            };
          };
          abort: () => void;
          onabort?: () => void;
          oncomplete: ((ev: unknown) => void) | null;
        } = {
          abort() {
            aborted = true;
          },
          objectStore() {
            return {
              add(record: LocalGameRecord) {
                storeData.set(record.id, { ...record });
                const req = createRequest();
                const finish = () => {
                  if (aborted || abortNextWrite) {
                    abortNextWrite = false;
                    storeData.delete(record.id);
                    transaction.onabort?.();
                  } else {
                    req.onsuccess?.({ target: req });
                    transaction.oncomplete?.({});
                  }
                };
                if (holdNextAdd) {
                  const hold = holdNextAdd;
                  holdNextAdd = undefined;
                  hold(finish);
                } else setTimeout(finish, 0);
                return req;
              },
              get(id: string) {
                const record = storeData.get(id);
                const req = createRequest(record ? { ...record } : undefined);
                setTimeout(() => {
                  req.onsuccess?.({ target: req });
                  // A read that finds a protected game can finish without a put.
                  if (!putQueued) transaction.oncomplete?.({});
                }, 0);
                return req;
              },
              put(record: LocalGameRecord) {
                putQueued = true;
                if (abortNextPut) {
                  abortNextPut = false;
                  setTimeout(() => transaction.onabort?.(), 0);
                  return createRequest();
                }
                storeData.set(record.id, { ...record });
                const req = createRequest();
                setTimeout(() => {
                  req.onsuccess?.({ target: req });
                  transaction.oncomplete?.({});
                }, 0);
                return req;
              },
              delete(id: string) {
                putQueued = true;
                deleteAttempts++;
                const req = createRequest();
                if (abortNextDelete) {
                  abortNextDelete = false;
                  setTimeout(() => transaction.onabort?.(), 0);
                  return req;
                }
                const complete = () => {
                  storeData.delete(id);
                  req.onsuccess?.({ target: req });
                  transaction.oncomplete?.({});
                };
                if (holdNextDelete) {
                  const hold = holdNextDelete;
                  holdNextDelete = undefined;
                  hold(complete);
                } else setTimeout(complete, 0);
                return req;
              },
              getAll() {
                readStats.bulk++;
                const req = createRequest();
                setTimeout(() => {
                  readStats.maxBatch = Math.max(readStats.maxBatch, storeData.size);
                  req.result = [...storeData.values()];
                  req.onsuccess?.({ target: req });
                  if (abortNextRead) {
                    abortNextRead = false;
                    transaction.onabort?.();
                  } else transaction.oncomplete?.({});
                }, 0);
                return req;
              },
              openCursor() {
                readStats.cursors++;
                const req = createRequest();
                const rows = storeData.values();
                setTimeout(() => {
                  const advance = () => {
                    const next = rows.next();
                    if (next.done) {
                      req.result = null;
                      req.onsuccess?.({ target: req });
                      if (abortNextRead) {
                        abortNextRead = false;
                        transaction.onabort?.();
                      } else transaction.oncomplete?.({});
                      return;
                    }
                    readStats.maxBatch = Math.max(readStats.maxBatch, 1);
                    const record = next.value;
                    req.result = {
                      value: record,
                      delete() {
                        storeData.delete(record.id);
                      },
                      continue() {
                        if (abortAfterFirstRow) {
                          abortAfterFirstRow = false;
                          transaction.onabort?.();
                          return;
                        }
                        advance();
                      },
                    };
                    req.onsuccess?.({ target: req });
                  };

                  advance();
                }, 0);

                return req;
              },
              index(name: string) {
                return {
                  getAll(range: { value: unknown }) {
                    const req = createRequest();
                    setTimeout(() => {
                      let results: LocalGameRecord[] = [];
                      if (name === 'synced') {
                        results = [...storeData.values()].filter(
                          (r) => r.synced === (range.value as boolean)
                        );
                      } else if (name === 'createdAt') {
                        results = [...storeData.values()].filter(
                          (r) => r.createdAt >= (range.value as string)
                        );
                      }
                      req.result = results;
                      req.onsuccess?.({ target: req });
                    }, 0);
                    return req;
                  },
                  count(range: { value: unknown }) {
                    const req = createRequest();
                    setTimeout(() => {
                      const count = [...storeData.values()].filter(
                        (r) => r.synced === (range.value as boolean)
                      ).length;
                      req.result = count;
                      req.onsuccess?.({ target: req });
                    }, 0);
                    return req;
                  },
                  openCursor(range: { value: unknown } | null) {
                    const req = createRequest();
                    const records = [...storeData.values()];
                    const matching =
                      name === 'createdAt' && range === null
                        ? records.sort((a, b) => b.createdAt.localeCompare(a.createdAt))
                        : records.filter((r) => r.synced === range?.value);

                    setTimeout(() => {
                      let index = 0;
                      const advance = () => {
                        if (index >= matching.length) {
                          // Signal completion with null cursor
                          req.result = null;
                          req.onsuccess?.({ target: req });
                          // Notify transaction completion so callers that
                          // await transaction.oncomplete (e.g. cleanup) can
                          // resolve their Promises.
                          transaction.oncomplete?.({});
                          return;
                        }
                        const record = matching[index];
                        const cursor = {
                          value: record,
                          delete() {
                            storeData.delete(record.id);
                          },
                          continue() {
                            index += 1;
                            advance();
                          },
                        };
                        req.result = cursor;
                        req.onsuccess?.({ target: req });
                      };

                      advance();
                    }, 0);

                    return req;
                  },
                };
              },
            };
          },
          oncomplete: null,
        };
        return transaction;
      },
      close() {
        // No-op for in-memory implementation
      },
    };

    const openRequest: AnyRequest & {
      onupgradeneeded: ((ev: { target: AnyRequest }) => void) | null;
    } = {
      ...createRequest(db),
      onupgradeneeded: null,
    };

    // Simulate upgrade + success in the next tick.
    setTimeout(() => {
      openRequest.onupgradeneeded?.({ target: openRequest });
      openRequest.onsuccess?.({ target: openRequest });
    }, 0);

    return openRequest;
  },
};

// ─────────────────────────────────────────────────────────────────────────────
// Dynamic import of LocalGameStorage after installing the stub
// ─────────────────────────────────────────────────────────────────────────────

let storeGameLocally: typeof import('../../../src/client/services/LocalGameStorage').storeGameLocally;
let getUnsyncedGames: typeof import('../../../src/client/services/LocalGameStorage').getUnsyncedGames;
let markGameSynced: typeof import('../../../src/client/services/LocalGameStorage').markGameSynced;
let deleteGame: typeof import('../../../src/client/services/LocalGameStorage').deleteGame;
let getPendingCount: typeof import('../../../src/client/services/LocalGameStorage').getPendingCount;
let cleanupSyncedGames: typeof import('../../../src/client/services/LocalGameStorage').cleanupSyncedGames;

beforeAll(async () => {
  const mod = await import('../../../src/client/services/LocalGameStorage');
  storeGameLocally = mod.storeGameLocally;
  getUnsyncedGames = mod.getUnsyncedGames;
  markGameSynced = mod.markGameSynced;
  deleteGame = mod.deleteGame;
  getPendingCount = mod.getPendingCount;
  cleanupSyncedGames = mod.cleanupSyncedGames;
});

beforeEach(() => {
  storeData.clear();
  holdNextAdd = undefined;
  abortNextWrite = false;
  abortNextDelete = false;
  deleteAttempts = 0;
  abortNextPut = false;
  holdNextDelete = undefined;
  abortNextRead = false;
  abortAfterFirstRow = false;
  readStats = { bulk: 0, cursors: 0, maxBatch: 0 };
});

describe('LocalGameStorage with in-memory IndexedDB stub', () => {
  const state = { id: 'sandbox-test' } as LocalGameRecord['initialState'];
  const metadata = {
    source: 'sandbox',
    boardType: 'square8',
    numPlayers: 2,
    playerTypes: ['human', 'ai'],
  };
  describe('queue cursor', () => {
    function seed(mixed: boolean) {
      // Insert in primary key order, with eligible rows interleaved.
      for (let i = 0; i < 64; i++) {
        const id = 'row-' + String(i).padStart(2, '0');
        const eligible = mixed && (i === 0 || i === 23 || i === 63);
        const flags = [
          { localOnly: true },
          { skipServerSync: true },
          { syncPolicy: 'local_only' as const },
          {},
        ];
        storeData.set(id, {
          id,
          initialState: state,
          finalState: state,
          moves: [i],
          createdAt: '2026-01-01T00:00:00Z',
          metadata: eligible ? metadata : { ...metadata, ...flags[i % 4] },
          synced: !eligible && i % 4 === 3,
        });
      }
    }

    it.each(['none', 'excluded', 'mixed'])(
      'counts %s without loading the archive into an array',
      async (kind) => {
        if (kind !== 'none') seed(kind === 'mixed');
        await expect(getPendingCount()).resolves.toBe(kind === 'mixed' ? 3 : 0);
        expect(readStats).toEqual({ bulk: 0, cursors: 1, maxBatch: kind === 'none' ? 0 : 1 });
      }
    );

    it('loads only eligible records into the result in storage order', async () => {
      seed(true);
      const ids = ['row-00', 'row-23', 'row-63'];
      await expect(getUnsyncedGames()).resolves.toEqual(ids.map((id) => storeData.get(id)));
      expect(readStats).toEqual({ bulk: 0, cursors: 1, maxBatch: 1 });
      expect(storeData.size).toBe(64);
    });

    it('rejects partial counts and recordings on an interrupted cursor', async () => {
      seed(true);
      abortAfterFirstRow = true;
      await expect(getPendingCount()).rejects.toThrow('transaction aborted');
      abortAfterFirstRow = true;
      await expect(getUnsyncedGames()).rejects.toThrow('transaction aborted');
      await expect(getPendingCount()).resolves.toBe(3);
    });
  });

  describe('database opening', () => {
    beforeEach(() => {
      jest.useFakeTimers();
      jest.spyOn(console, 'error').mockImplementation(() => {});
    });
    afterEach(() => {
      jest.restoreAllMocks();
      jest.useRealTimers();
    });

    function stallOpen() {
      const handle = { close: jest.fn(), transaction: jest.fn() };
      const request: AnyRequest & {
        onblocked: (() => void) | null;
        onupgradeneeded: ((event: { target: AnyRequest }) => void) | null;
        transaction: { abort: jest.Mock };
      } = {
        ...createRequest(handle),
        onblocked: null,
        onupgradeneeded: null,
        transaction: { abort: jest.fn() },
      };
      jest.spyOn(indexedDB, 'open').mockReturnValueOnce(request as unknown as IDBOpenDBRequest);
      return { handle, request };
    }

    it('fails a stalled save only at the deadline and closes a late handle without writing', async () => {
      const { handle, request } = stallOpen();
      const result = jest.fn();
      const save = storeGameLocally(state, state, [], metadata).then(result);
      await jest.advanceTimersByTimeAsync(4_999);
      expect(result).not.toHaveBeenCalled();
      await jest.advanceTimersByTimeAsync(1);
      expect(result).toHaveBeenCalledWith({ success: false, id: '' });
      request.onsuccess?.({ target: request });
      await save;
      expect(handle.close).toHaveBeenCalledTimes(1);
      expect(handle.transaction).not.toHaveBeenCalled();
      expect(storeData.size).toBe(0);
    });

    it('surfaces a timed out count and permits an immediate save and read', async () => {
      stallOpen();
      const failure = jest.fn();
      void getPendingCount().catch(failure);
      await jest.advanceTimersByTimeAsync(5_000);
      expect(failure).toHaveBeenCalledWith(
        expect.objectContaining({ message: expect.stringMatching(/timed out/i) })
      );
      const save = storeGameLocally(state, state, [], metadata);
      await jest.advanceTimersByTimeAsync(10);
      const saved = await save;
      expect(saved.success).toBe(true);
      const read = getUnsyncedGames();
      await jest.advanceTimersByTimeAsync(10);
      expect((await read).map((record) => record.id)).toEqual([saved.id]);
      expect(jest.getTimerCount()).toBe(0);
    });

    it('returns a blocked read immediately and discards its eventual connection', async () => {
      const { handle, request } = stallOpen();
      const failure = jest.fn();
      void getUnsyncedGames().catch(failure);
      request.onblocked?.();
      await jest.advanceTimersByTimeAsync(0);
      expect(failure).toHaveBeenCalledWith(
        expect.objectContaining({ message: expect.stringMatching(/blocked/i) })
      );
      expect(jest.getTimerCount()).toBe(0);
      request.onsuccess?.({ target: request });
      expect(handle.close).toHaveBeenCalledTimes(1);
      expect(handle.transaction).not.toHaveBeenCalled();
    });

    it('declines a late database upgrade after giving up the open request', async () => {
      const { request } = stallOpen();
      const failure = jest.fn();
      void getPendingCount().catch(failure);
      await jest.advanceTimersByTimeAsync(5_000);
      expect(failure).toHaveBeenCalledTimes(1);
      request.onupgradeneeded?.({ target: request });
      expect(request.transaction.abort).toHaveBeenCalledTimes(1);
      request.onerror?.();
      expect(failure).toHaveBeenCalledTimes(1);
    });

    it('clears the open deadline when the database reports a failure', async () => {
      const { request } = stallOpen();
      const count = getPendingCount();
      request.onerror?.();
      await expect(count).rejects.toThrow('Failed to open IndexedDB');
      expect(jest.getTimerCount()).toBe(0);
    });
  });

  it.each([{ localOnly: true }, { skipServerSync: true }, { syncPolicy: 'local_only' as const }])(
    'never queues or ages out the only private copy with %j',
    async (flag) => {
      const result = await storeGameLocally(state, state, [], { ...metadata, ...flag });
      const saved = storeData.get(result.id)!;
      saved.createdAt = '2000-01-01T00:00:00Z';
      saved.synced = false;
      expect(await getPendingCount()).toBe(0);
      expect(await getUnsyncedGames()).toEqual([]);
      saved.synced = true; // Older clients used this to suppress sync.
      expect(await cleanupSyncedGames()).toBe(0);
      expect(storeData.has(result.id)).toBe(true);
    }
  );

  describe('safe recording retention', () => {
    function seed(id: string, createdAt: unknown) {
      storeData.set(id, {
        id,
        initialState: state,
        finalState: state,
        metadata,
        moves: [],
        synced: true,
        createdAt: createdAt as string,
      });
    }

    beforeEach(() => {
      jest.useFakeTimers({ now: new Date('2026-01-15T12:00:00Z'), doNotFake: ['setTimeout'] });
      seed('old', '2026-01-08T11:59:59.999Z');
    });

    afterEach(() => {
      jest.useRealTimers();
    });

    it('preserves ambiguous, corrupt and impossible dates while removing verified old rows', async () => {
      const ambiguous = [
        '',
        'not-a-date',
        null,
        undefined,
        0,
        ['2001'],
        '2026-01-08',
        '2020-01-01T00:00:00',
        '2025-02-29T01:00:00Z',
        '2025-01-01T24:00:00Z',
      ];
      ambiguous.forEach((value, index) => seed(String(index), value));
      expect(await cleanupSyncedGames()).toBe(1);
      expect([...storeData.keys()]).toEqual(ambiguous.map((_, index) => String(index)));
    });

    it('compares real instants across offsets and retains the exact cutoff', async () => {
      seed('early', '2026-01-08T13:00:00+02:00');
      seed('late', '2026-01-08T10:00:00-03:00');
      seed('same', '2026-01-08T04:00:00-08:00');
      seed('cutoff', '2026-01-08T12:00:00.000Z');
      expect(await cleanupSyncedGames()).toBe(2);
      expect([...storeData.keys()]).toEqual(['late', 'same', 'cutoff']);
    });

    it.each([-1, 0.5, NaN, Infinity, '0', null])(
      'ignores an invalid day count of %p before opening storage',
      async (days) => {
        const open = jest.spyOn(indexedDB, 'open');
        try {
          expect(await cleanupSyncedGames(days as number)).toBe(0);
          expect(open).not.toHaveBeenCalled();
          expect(storeData.has('old')).toBe(true);
        } finally {
          open.mockRestore();
        }
      }
    );

    it('allows zero days but retains a recording made at the cutoff', async () => {
      seed('now', '2026-01-15T12:00:00.000Z');
      expect(await cleanupSyncedGames(0)).toBe(1);
      expect([...storeData.keys()]).toEqual(['now']);
    });
  });

  describe('unknown sync policy', () => {
    function seed(raw: unknown) {
      const id = 'old';
      storeData.set(id, {
        id,
        initialState: state,
        finalState: state,
        moves: [],
        synced: false,
        createdAt: '2000-01-01T00:00:00Z',
        metadata: raw as LocalGameRecord['metadata'],
      });
      return id;
    }

    it.each([
      { ...metadata, localOnly: 'true' },
      { ...metadata, localOnly: 0 },
      { ...metadata, skipServerSync: 1 },
      { ...metadata, skipServerSync: 'false', syncPolicy: 'sync_when_available' },
      { ...metadata, syncPolicy: 'local_only_v2' },
      { ...metadata, syncPolicy: 'LOCAL_ONLY' },
      { ...metadata, syncPolicy: null },
      { ...metadata, syncPolicy: 42 },
      {},
      { source: '  ' },
      [],
      'invalid',
      null,
    ])('leaves an ambiguous recording untouched for %j', async (raw) => {
      const id = seed(raw);
      const queued = await getUnsyncedGames();
      const pending = await getPendingCount();
      const marked = await markGameSynced(id);
      const row = storeData.get(id);
      if (!row) throw new Error('Missing local save');
      const synced = row.synced;
      // Legacy clients also marked local-only saves as synced.
      row.synced = true;
      const removed = await cleanupSyncedGames();
      expect({ queued, pending, marked, synced, removed, kept: storeData.has(id) }).toEqual({
        queued: [],
        pending: 0,
        marked: false,
        synced: false,
        removed: 0,
        kept: true,
      });
    });

    it.each([{}, { localOnly: false, skipServerSync: false, syncPolicy: 'sync_when_available' }])(
      'still uploads and cleans up a supported recording with %j',
      async (fields) => {
        const id = seed({ ...metadata, ...fields });
        expect(await getPendingCount()).toBe(1);
        expect(await markGameSynced(id)).toBe(true);
        expect(await cleanupSyncedGames()).toBe(1);
        expect(storeData.has(id)).toBe(false);
      }
    );

    describe('guest review flags', () => {
      it.each([
        { localOnly: true, syncPolicy: 'sync_when_available' },
        { localOnly: false, syncPolicy: 'local_only' },
        { skipServerSync: false, localOnly: true },
        { skipServerSync: false, syncPolicy: 'local_only' },
        { localOnly: true, syncPolicy: 'unknown' },
        { localOnly: 1, syncPolicy: 'local_only' },
        { localOnly: true, skipServerSync: 'true' },
        { localOnly: true, syncPolicy: null },
        { localOnly: 'true' },
        { skipServerSync: true },
      ])('excludes %j from both guest reads without uploading or deleting', async (flags) => {
        const { listGuestGames, getGuestGame } =
          await import('../../../src/client/services/LocalGameStorage');
        const id = seed({ ...metadata, ...flags });
        const row = storeData.get(id);
        if (!row) throw new Error('missing fixture');
        const before = JSON.stringify(row);
        const page = await listGuestGames();
        const found = await getGuestGame(id);
        expect(await getUnsyncedGames()).toEqual([]);
        expect(await cleanupSyncedGames(0)).toBe(0);
        expect(JSON.stringify(storeData.get(id))).toBe(before);
        expect({ page, found }).toEqual({ page: [], found: null });
      });

      it.each(
        [undefined, null, 'broken', Object.assign([], { localOnly: true })].map((value) => ({
          value,
        }))
      )('refuses invalid metadata case %#', async ({ value }) => {
        const { listGuestGames, getGuestGame } =
          await import('../../../src/client/services/LocalGameStorage');
        const id = seed(value);
        expect([await listGuestGames(), await getGuestGame(id)]).toEqual([[], null]);
      });

      it.each([
        { localOnly: true },
        { syncPolicy: 'local_only' },
        { localOnly: true, skipServerSync: true, syncPolicy: 'local_only' },
      ])('preserves guest access to legacy saves with %j', async (flags) => {
        const { listGuestGames, getGuestGame } =
          await import('../../../src/client/services/LocalGameStorage');
        const id = seed({ ...metadata, ...flags });
        const row = storeData.get(id);
        if (!row) throw new Error('missing fixture');
        row.synced = true;
        expect(await listGuestGames()).toEqual([expect.objectContaining({ id })]);
        expect(await getGuestGame(id)).toEqual(row);
        expect(await cleanupSyncedGames(0)).toBe(0);
      });

      it('counts only guest rows when resuming a page', async () => {
        const { listGuestGames } = await import('../../../src/client/services/LocalGameStorage');
        const id = seed({ ...metadata, localOnly: true });
        const row = storeData.get(id);
        if (!row) throw new Error('missing fixture');
        storeData.set('middle', {
          ...row,
          id: 'middle',
          createdAt: '2001-01-01',
          metadata: { ...metadata, localOnly: true, skipServerSync: false },
        });
        storeData.set('new', { ...row, id: 'new', createdAt: '2002-01-01' });
        expect((await listGuestGames(1)).map((item) => item.id)).toEqual([id]);
      });
    });

    it('preserves guest review and explicit deletion for a local-only save', async () => {
      const { listGuestGames, getGuestGame } =
        await import('../../../src/client/services/LocalGameStorage');
      const id = seed({ ...metadata, localOnly: true, syncPolicy: 'local_only' });
      expect(await listGuestGames()).toEqual([expect.objectContaining({ id })]);
      expect(await getGuestGame(id)).toEqual(storeData.get(id));
      expect(await getUnsyncedGames()).toEqual([]);
      expect(await markGameSynced(id)).toBe(false);
      expect(await deleteGame(id)).toBe(true);
      expect(storeData.has(id)).toBe(false);
    });
  });

  it('distinguishes a queue read failure from an empty list or zero count', async () => {
    const { id } = await storeGameLocally(state, state, [], metadata);
    abortNextRead = true;
    await expect(getUnsyncedGames()).rejects.toThrow('transaction aborted');
    abortNextRead = true;
    await expect(getPendingCount()).rejects.toThrow('transaction aborted');
    expect(storeData.get(id)?.synced).toBe(false);
    await expect(getPendingCount()).resolves.toBe(1);
  });

  it('reports an aborted transaction even when the add request succeeded', async () => {
    abortNextWrite = true;
    await expect(storeGameLocally(state, state, [], metadata)).resolves.toEqual({
      success: false,
      id: '',
    });
    expect(storeData.size).toBe(0);
  });

  it('stores games locally and lists them as unsynced', async () => {
    const initialState: any = { id: 'game-1', moveHistory: [] };
    const finalState: any = { id: 'game-1', moveHistory: [] };
    const metadata: LocalGameRecord['metadata'] = {
      source: 'sandbox',
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai'],
    };

    const result = await storeGameLocally(initialState, finalState, [], metadata);
    expect(result.success).toBe(true);
    expect(result.id).toMatch(/^local-/);

    const unsynced = await getUnsyncedGames();
    expect(unsynced).toHaveLength(1);
    expect(unsynced[0].id).toBe(result.id);

    const pendingCount = await getPendingCount();
    expect(pendingCount).toBe(1);
  });

  it('stores local-only games without queueing them for sync', async () => {
    const initialState: any = { id: 'game-local-only', moveHistory: [] };
    const finalState: any = { id: 'game-local-only', moveHistory: [] };
    const metadata: LocalGameRecord['metadata'] = {
      source: 'human_vs_ai',
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai'],
      localOnly: true,
      skipServerSync: true,
      syncPolicy: 'local_only',
    };

    const result = await storeGameLocally(initialState, finalState, [], metadata);
    expect(result.success).toBe(true);

    const unsynced = await getUnsyncedGames();
    expect(unsynced).toHaveLength(0);

    const pendingCount = await getPendingCount();
    expect(pendingCount).toBe(0);
  });

  it('marks a game as synced and removes it from unsynced queries', async () => {
    const initialState: any = { id: 'game-2', moveHistory: [] };
    const finalState: any = { id: 'game-2', moveHistory: [] };
    const metadata: LocalGameRecord['metadata'] = {
      source: 'sandbox',
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai'],
    };

    const { id } = await storeGameLocally(initialState, finalState, [], metadata);
    const marked = await markGameSynced(id);
    expect(marked).toBe(true);

    const unsynced = await getUnsyncedGames();
    expect(unsynced).toHaveLength(0);

    const pendingCount = await getPendingCount();
    expect(pendingCount).toBe(0);
  });

  it('deletes a game and returns true when deletion succeeds', async () => {
    const initialState: any = { id: 'game-3', moveHistory: [] };
    const finalState: any = { id: 'game-3', moveHistory: [] };
    const metadata: LocalGameRecord['metadata'] = {
      source: 'sandbox',
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai'],
    };

    const { id } = await storeGameLocally(initialState, finalState, [], metadata);
    expect(storeData.has(id)).toBe(true);

    const deleted = await deleteGame(id);
    expect(deleted).toBe(true);
    expect(storeData.has(id)).toBe(false);
  });

  it('cleans up synced games older than the cutoff and returns deleted count', async () => {
    // Create two records and mark both as synced; adjust createdAt so that
    // only one falls before the cutoff date.
    const initialState: any = { id: 'game-4', moveHistory: [] };
    const finalState: any = { id: 'game-4', moveHistory: [] };
    const metadata: LocalGameRecord['metadata'] = {
      source: 'sandbox',
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai'],
    };

    const rec1 = await storeGameLocally(initialState, finalState, [], metadata);
    const rec2 = await storeGameLocally(initialState, finalState, [], metadata);

    // Mark both as synced.
    await markGameSynced(rec1.id);
    await markGameSynced(rec2.id);

    // Manually adjust createdAt so that rec1 is far in the past and rec2 is
    // in the future relative to the cutoff.
    const oldDate = new Date('2020-01-01T00:00:00.000Z').toISOString();
    const futureDate = new Date('2030-01-01T00:00:00.000Z').toISOString();

    const record1 = storeData.get(rec1.id);
    const record2 = storeData.get(rec2.id);
    if (!record1 || !record2) {
      throw new Error('Expected test records to exist in storeData');
    }
    record1.createdAt = oldDate;
    record2.createdAt = futureDate;
    storeData.set(rec1.id, record1);
    storeData.set(rec2.id, record2);

    // Use daysOld = 0 so the cutoff is "now"; only the old record should be
    // eligible for deletion.
    const deletedCount = await cleanupSyncedGames(0);
    expect(typeof deletedCount).toBe('number');
    expect(deletedCount).toBe(1);

    // The older record should have been removed; the newer should remain.
    expect(storeData.has(rec1.id)).toBe(false);
    expect(storeData.has(rec2.id)).toBe(true);
  });
});

jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));
describe('account recording recovery', () => {
  const owner = 'original-player';
  const held = new Set<string>();
  const send = jest.fn();
  const locks = {
    async request(
      name: string,
      options: { ifAvailable?: boolean },
      work: (lock: unknown) => Promise<unknown>
    ) {
      if (held.has(name)) {
        expect(options.ifAvailable).toBe(true);
        return work(null);
      }
      held.add(name);
      try {
        return await work({ name });
      } finally {
        held.delete(name);
      }
    },
    async query() {
      return { held: [...held].map((name) => ({ name })) };
    },
  };
  const original = Object.getOwnPropertyDescriptor(navigator, 'locks');
  const oldFetch = globalThis.fetch;
  const response = () => ({
    ok: true,
    json: async () => ({ success: true, gameId: 'recorded', totalMoves: 1 }),
  });
  beforeEach(() => {
    Object.defineProperty(navigator, 'locks', { value: locks, configurable: true });
    held.clear();
    send.mockReset();
    globalThis.fetch = send;
  });
  afterEach(() => {
    globalThis.fetch = oldFetch;
    if (original) Object.defineProperty(navigator, 'locks', original);
    else Reflect.deleteProperty(navigator, 'locks');
    GameSyncService.stop();
    jest.restoreAllMocks();
  });
  async function play(accountId = owner, finishAs = accountId) {
    const initial = createTestGameState({ id: 'recorded' });
    const final = {
      ...initial,
      gameStatus: 'completed',
      winner: 1,
      moveHistory: [createTestMove(1, { id: 'move-one' })],
    };
    let won = false;
    const engine = {
      getGameState: () => (won ? final : initial),
      getVictoryResult: () => (won ? { winner: 1, reason: 'timeout' } : null),
    } as unknown as ClientSandboxEngine;
    const view = renderHook(
      (account: string | undefined) =>
        useSandboxPersistence({
          engine,
          playerTypes: ['human', 'human'],
          numPlayers: 2,
          serverPersistenceEnabled: Boolean(account),
          accountId: account,
        }),
      { initialProps: accountId }
    );
    await act(async () => {
      await getPendingCount();
    });
    won = true;
    view.rerender(finishAs);
    return view;
  }
  it('keeps the original account queue out of a different account at victory', async () => {
    const view = await play(owner, 'another');
    await waitFor(() => {
      expect(storeData.size).toBe(1);
      expect(held.size).toBe(0);
    });
    expect(view.result.current.gameSaveStatus).toBe('idle');
    await act(async () => {
      expect(await getPendingCount(owner)).toBe(1);
      expect(await getPendingCount('another')).toBe(0);
    });
    expect(held.size).toBe(0);
    expect(send).not.toHaveBeenCalled();
    expect(view.result.current.pendingLocalGames).toBe(0);
    expect(view.result.current.syncState?.pendingCount).toBe(0);

    send.mockResolvedValue(response());
    view.rerender(owner);
    expect(view.result.current.gameSaveStatus).toBe('saved-local');
    await waitFor(() => expect(storeData.size).toBe(0));
    expect(send).toHaveBeenCalledTimes(1);
  });

  it('refreshes the original account count when a delayed save fails after A -> B -> A return', async () => {
    let failInitial!: (err: Error) => void;
    send
      .mockImplementationOnce(
        () =>
          new Promise((_, reject) => {
            failInitial = reject;
          })
      )
      .mockResolvedValueOnce(response());
    const view = await play(owner, owner);
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
    expect(held.size).toBe(1);

    // Direct switch to empty B while A's initial upload still holds the lock.
    await act(async () => {
      view.rerender('another');
      await getPendingCount('another');
      await GameSyncService.triggerSync();
    });
    expect(view.result.current.pendingLocalGames).toBe(0);
    expect(view.result.current.syncState?.pendingCount).toBe(0);
    expect(send).toHaveBeenCalledTimes(1);

    // Return to A before A's delayed upload settles: lock still hides the row.
    await act(async () => {
      view.rerender(owner);
      await getPendingCount(owner);
    });
    expect(view.result.current.pendingLocalGames).toBe(0);
    expect(send).toHaveBeenCalledTimes(1);

    // Delayed upload fails and releases the lock: active owner A must immediately see count 1.
    await act(async () => failInitial(new Error('network timeout')));
    await waitFor(() => expect(view.result.current.gameSaveStatus).toBe('saved-local'));
    await waitFor(() => expect(view.result.current.pendingLocalGames).toBe(1));
    expect(view.result.current.syncState?.pendingCount).toBe(1);
    expect(held.size).toBe(0);
    expect(await getPendingCount('another')).toBe(0);

    // Reconnect/sync uploads A's single copy once with identical payload.
    await act(async () => GameSyncService.triggerSync());
    await waitFor(() => expect(storeData.size).toBe(0));
    expect(view.result.current.pendingLocalGames).toBe(0);
    expect(send).toHaveBeenCalledTimes(2);
    expect(JSON.parse(send.mock.calls[1][1].body)).toEqual(JSON.parse(send.mock.calls[0][1].body));
  });

  it('recounts an unlocked pending game for A when an orphaned retry fails while offline after A -> B -> A', async () => {
    let failRetry!: (err: Error) => void;
    send.mockRejectedValueOnce(new Error('initial offline')).mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          failRetry = reject;
        })
    );
    const onLineDesc = Object.getOwnPropertyDescriptor(navigator, 'onLine');
    try {
      const view = await play(owner, owner);
      await waitFor(() => expect(view.result.current.gameSaveStatus).toBe('saved-local'));
      expect(storeData.size).toBe(1);

      // Start retry for A so GameSyncService holds the Web Lock.
      void GameSyncService.triggerSync();
      await waitFor(() => expect(send).toHaveBeenCalledTimes(2));
      expect(held.size).toBe(1);

      // Switch A -> empty B -> A while retry still holds the lock.
      await act(async () => {
        view.rerender('another');
        await getPendingCount('another');
      });
      expect(view.result.current.pendingLocalGames).toBe(0);
      await act(async () => {
        view.rerender(owner);
        await getPendingCount(owner);
      });
      expect(view.result.current.pendingLocalGames).toBe(0);

      // Drop offline and fail the orphaned retry (releasing the lock).
      Object.defineProperty(navigator, 'onLine', { value: false, configurable: true });
      act(() => {
        window.dispatchEvent(new Event('offline'));
      });
      await act(async () => failRetry(new Error('offline')));
      await waitFor(() => expect(view.result.current.pendingLocalGames).toBe(1));
      expect(view.result.current.syncState).toMatchObject({
        status: 'offline',
        pendingCount: 1,
      });

      // Negative control: empty B remains at 0 while offline.
      await act(async () => {
        view.rerender('another');
        await getPendingCount('another');
      });
      expect(view.result.current.pendingLocalGames).toBe(0);
      expect(view.result.current.syncState?.pendingCount).toBe(0);
    } finally {
      if (onLineDesc) Object.defineProperty(navigator, 'onLine', onLineDesc);
      else Object.defineProperty(navigator, 'onLine', { value: true, configurable: true });
    }
  });

  it('commits before dispatch, isolates a held row and retires it on receipt', async () => {
    let resolve!: (x: unknown) => void;
    send.mockImplementationOnce(
      () =>
        new Promise((done) => {
          resolve = done;
        })
    );
    const v = await play();
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
    expect(storeData.size).toBe(1);
    const [row] = [...storeData.values()];
    if (!row) throw new Error('Missing row');
    expect(row.accountId).toBe(owner);
    expect(held.size).toBe(1);
    expect(JSON.stringify(send.mock.calls)).not.toContain(owner);
    expect(await getPendingCount(owner)).toBe(0);
    expect(await getUnsyncedGames(owner)).toEqual([]);
    expect(await getUnsyncedGames('another')).toEqual([]);
    expect(await getUnsyncedGames()).toEqual([]);
    const db = await import('../../../src/client/services/LocalGameStorage');
    expect(await db.listGuestGames()).toEqual([]);
    expect(await db.getGuestGame(row.id)).toBeNull();
    expect(await cleanupSyncedGames(0)).toBe(0);
    await act(async () => GameSyncService.triggerSync());
    expect(send).toHaveBeenCalledTimes(1);
    await act(async () => resolve(response()));
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved'));
    expect(storeData.size).toBe(0);
    expect(held.size).toBe(0);
  });
  it('keeps one original receipt candidate through a failed response and a change of account', async () => {
    send.mockRejectedValueOnce(new Error('lost')).mockResolvedValue(response());
    const v = await play();
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
    expect(storeData.size).toBe(1);
    expect(await getPendingCount('another')).toBe(0);
    expect(await getPendingCount(owner)).toBe(1);
    v.rerender('another');
    await act(async () => {
      await getPendingCount();
      await GameSyncService.triggerSync();
    });
    expect(send).toHaveBeenCalledTimes(1);
    v.rerender(owner);
    await waitFor(() => expect(storeData.size).toBe(0));
    expect(send).toHaveBeenCalledTimes(2);
    expect(JSON.parse(send.mock.calls[1][1].body)).toEqual(JSON.parse(send.mock.calls[0][1].body));
  });
  it('removes a held copy on opt-out before an outstanding request resolves', async () => {
    let reject!: (x: Error) => void;
    send.mockImplementationOnce(
      () =>
        new Promise((_, fail) => {
          reject = fail;
        })
    );
    const v = await play();
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
    expect(storeData.size).toBe(1);
    act(() => v.result.current.setAutoSaveGames(false));
    await waitFor(() => expect(storeData.size).toBe(0));
    await act(async () => reject(new Error('lost')));
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('idle'));
    expect(storeData.size).toBe(0);
    expect(send).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])(
    'retains exactly one original-account fallback when recording resumes mid-upload (delete abort %s)',
    async (abort) => {
      let fail!: () => void;
      send
        .mockImplementationOnce(
          () =>
            new Promise((_, reject) => {
              fail = () => reject(new Error('lost'));
            })
        )
        .mockResolvedValue(response());
      const v = await play();
      await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
      abortNextDelete = abort;
      act(() => v.result.current.setAutoSaveGames(false));
      await waitFor(() => expect(deleteAttempts).toBe(1));
      expect(storeData.size).toBe(abort ? 1 : 0);
      act(() => v.result.current.setAutoSaveGames(true));
      await act(async () => fail());
      await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
      expect(storeData.size).toBe(1);
      expect(await getPendingCount(owner)).toBe(1);
      expect(await getPendingCount('another')).toBe(0);
      expect(await getPendingCount()).toBe(0);
      await act(async () => GameSyncService.triggerSync());
      expect(send).toHaveBeenCalledTimes(2);
      expect(JSON.parse(send.mock.calls[1][1].body)).toEqual(
        JSON.parse(send.mock.calls[0][1].body)
      );
      expect(storeData.size).toBe(0);
    }
  );

  it.each(['initial', 'retry', 'no-lock retry'])(
    'retains a durable %s receipt if IndexedDB rejects cleanup',
    async (stage) => {
      if (stage === 'no-lock retry') Reflect.deleteProperty(navigator, 'locks');
      if (stage !== 'initial') send.mockRejectedValueOnce(new Error('lost'));
      send.mockResolvedValue(response());
      abortNextDelete = true;
      const v = await play();
      if (stage === 'initial') {
        await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved'));
      } else {
        await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
        await act(async () => GameSyncService.triggerSync());
      }
      expect(deleteAttempts).toBe(1);
      const [row] = [...storeData.values()];
      expect(row).toMatchObject({ accountId: owner, synced: true });
      if (!row) throw new Error('Receipt missing');
      expect(await getPendingCount(owner)).toBe(0);
      await act(async () => GameSyncService.triggerSync());
      expect(send).toHaveBeenCalledTimes(stage === 'initial' ? 1 : 2);
      row.createdAt = '2000-01-01T00:00:00.000Z';
      storeData.set('unknown', { ...row, id: 'unknown', accountId: '' });
      storeData.set('foreign', {
        ...row,
        id: 'foreign',
        metadata: { ...row.metadata, localOnly: true },
      });
      storeData.set('legacy', {
        ...row,
        id: 'legacy',
        metadata: { ...row.metadata, syncPolicy: undefined, skipServerSync: undefined },
      });
      expect(await cleanupSyncedGames()).toBe(0);
      expect(await cleanupSyncedGames(7, 'another')).toBe(0);
      expect(await cleanupSyncedGames(7, owner)).toBe(1);
      expect([...storeData.keys()]).toEqual(['unknown', 'foreign', 'legacy']);
    }
  );

  it.each(['receipt', 'two toggles', 'quota', 'off again'])(
    'settles a pending recording after off then on and %s',
    async (outcome) => {
      let finish!: () => void;
      send.mockImplementationOnce(
        () =>
          new Promise((resolve, reject) => {
            finish = () =>
              outcome === 'receipt' ? resolve(response()) : reject(new Error('offline'));
          })
      );
      const v = await play();
      await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
      act(() => v.result.current.setAutoSaveGames(false));
      await waitFor(() => expect(storeData.size).toBe(0));
      act(() => v.result.current.setAutoSaveGames(true));
      if (outcome === 'off again') act(() => v.result.current.setAutoSaveGames(false));
      if (outcome === 'quota') abortNextWrite = true;
      if (outcome === 'two toggles') {
        act(() => v.result.current.setAutoSaveGames(false));
        act(() => v.result.current.setAutoSaveGames(true));
      }
      await act(async () => finish());
      const status =
        outcome === 'receipt'
          ? 'saved'
          : outcome === 'quota'
            ? 'error'
            : outcome === 'off again'
              ? 'idle'
              : 'saved-local';
      await waitFor(() => expect(v.result.current.gameSaveStatus).toBe(status));
      expect(storeData.size).toBe(outcome === 'two toggles' ? 1 : 0);
      expect(send).toHaveBeenCalledTimes(1);
      expect(held.size).toBe(0);
    }
  );

  it.each([false, true])(
    'keeps the upload lock while an opt-out removal settles (re-enable %s)',
    async (resume) => {
      let reject!: () => void;
      send.mockImplementationOnce(
        () =>
          new Promise((_, fail) => {
            reject = () => fail(new Error('offline'));
          })
      );
      const v = await play();
      await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
      const key = [...storeData.keys()][0];
      let finish!: () => void;
      holdNextDelete = (done) => {
        finish = done;
      };
      act(() => v.result.current.setAutoSaveGames(false));
      await waitFor(() => expect(finish).toBeDefined());
      await act(async () => reject());
      expect(v.result.current.gameSaveStatus).toBe('saving');
      expect(held.size).toBe(1);
      if (resume) act(() => v.result.current.setAutoSaveGames(true));
      await act(async () => finish());
      await waitFor(() => expect(held.size).toBe(0));
      expect(v.result.current.gameSaveStatus).toBe(resume ? 'saved-local' : 'idle');
      expect([...storeData.keys()]).toEqual(resume ? [key] : []);
      expect(send).toHaveBeenCalledTimes(1);
    }
  );

  it.each([false, true])(
    'does not repeat a confirmed upload after a receipt-write abort (delete abort %s)',
    async (failDelete) => {
      abortNextPut = true;
      abortNextDelete = failDelete;
      send.mockResolvedValue(response());
      const v = await play();
      await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved'));
      expect(abortNextPut).toBe(false);
      expect(deleteAttempts).toBe(1);
      expect(storeData.size).toBe(failDelete ? 1 : 0);
      expect(await getPendingCount(owner)).toBe(0);
      await getUnsyncedGames('another');
      expect(storeData.size).toBe(failDelete ? 1 : 0);
      await act(async () => GameSyncService.triggerSync());
      expect(send).toHaveBeenCalledTimes(1);
      expect(storeData.size).toBe(0);
    }
  );

  it('suppresses another upload when removal fails throughout opt-out', async () => {
    let reject!: () => void;
    send.mockImplementationOnce(
      () =>
        new Promise((_, fail) => {
          reject = () => fail(new Error('offline'));
        })
    );
    const v = await play();
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
    abortNextDelete = true;
    act(() => v.result.current.setAutoSaveGames(false));
    await waitFor(() => expect(deleteAttempts).toBe(1));
    abortNextDelete = true;
    await act(async () => reject());
    await waitFor(() => expect(held.size).toBe(0));
    expect(v.result.current.gameSaveStatus).toBe('error');
    expect(storeData.size).toBe(1);
    expect(await getPendingCount(owner)).toBe(0);
    await act(async () => GameSyncService.triggerSync());
    expect(send).toHaveBeenCalledTimes(1);
    expect(storeData.size).toBe(0);
  });

  it('does not mark or delete a copy reassigned before an acknowledgement arrives', async () => {
    let finish!: () => void;
    send.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = () => resolve(response());
        })
    );
    const v = await play();
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
    const [row] = [...storeData.values()];
    if (!row) throw new Error('No upload');
    row.accountId = 'another';
    await act(async () => finish());
    await waitFor(() => expect(held.size).toBe(0));
    expect(v.result.current.gameSaveStatus).toBe('saved');
    expect(await getUnsyncedGames(owner)).toHaveLength(0);
    expect(await getUnsyncedGames('another')).toEqual([row]);
    expect(row.synced).toBe(false);
    expect(deleteAttempts).toBe(0);
  });

  it('stops manual sync on sign-out, including a late failure from the original account', async () => {
    let fail!: (x: Error) => void;
    send
      .mockImplementationOnce(
        () =>
          new Promise((_, reject) => {
            fail = reject;
          })
      )
      .mockResolvedValue(response());
    const v = await play();
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
    v.rerender('');
    await act(async () => fail(new Error('lost response')));
    await waitFor(() => expect(held.size).toBe(0));
    await act(async () => GameSyncService.triggerSync());
    expect(send).toHaveBeenCalledTimes(1);
    expect(await getPendingCount()).toBe(0);
    expect(await getPendingCount(owner)).toBe(1);
    v.rerender('another');
    await act(async () => {
      await getPendingCount();
      await GameSyncService.triggerSync();
    });
    expect(send).toHaveBeenCalledTimes(1);
    v.rerender(owner);
    await waitFor(() => expect(storeData.size).toBe(0));
    expect(send).toHaveBeenCalledTimes(2);
  });

  describe('guest writes across a change of board', () => {
    function game(id: string) {
      const opening = createTestGameState({ id });
      let finished = false;
      const engine = {
        getGameState: () =>
          finished
            ? { ...opening, gameStatus: 'completed', winner: 1, moveHistory: [createTestMove(1)] }
            : opening,
        getVictoryResult: () => (finished ? { winner: 1, reason: 'timeout' } : null),
      } as unknown as ClientSandboxEngine;
      return {
        engine,
        win: () => {
          finished = true;
        },
      };
    }

    function guest(engine: ClientSandboxEngine) {
      return renderHook(
        (active: ClientSandboxEngine | null) =>
          useSandboxPersistence({
            engine: active,
            playerTypes: ['human', 'human'],
            numPlayers: 2,
            serverPersistenceEnabled: false,
          }),
        { initialProps: engine as ClientSandboxEngine | null }
      );
    }

    async function delayWrite(view: ReturnType<typeof guest>, pending: ReturnType<typeof game>) {
      let finish!: () => void;
      holdNextAdd = (complete) => {
        finish = complete;
      };
      pending.win();
      view.rerender(pending.engine);
      await waitFor(() => expect(finish).toBeDefined());
      return finish;
    }

    it.each(['reset', 'undo', 'remount'])(
      'cancels the old guest save after %s, and a fresh opt-in saves only the new game',
      async (change) => {
        const old = game('older');
        const next = game('newer');
        let view = guest(old.engine);
        const finish = await delayWrite(view, old);
        if (change === 'undo') continueRecording(old.engine, next.engine, 'newer');
        if (change === 'remount') {
          view.unmount();
          view = guest(next.engine);
        } else {
          if (change === 'reset') view.rerender(null);
          view.rerender(next.engine);
        }
        act(() => view.result.current.setAutoSaveGames(false));
        act(() => view.result.current.setAutoSaveGames(true));
        await act(async () => finish());
        next.win();
        view.rerender(next.engine);
        await waitFor(() => expect(view.result.current.gameSaveStatus).toBe('saved-local'));
        expect([...storeData.values()].map((row) => row.finalState.id)).toEqual(['newer']);
        expect(deleteAttempts).toBe(0);
        expect(send).not.toHaveBeenCalled();
      }
    );

    it('cancels every outstanding guest transaction without deleting earlier saves', async () => {
      const saved = await play('');
      await waitFor(() => expect(saved.result.current.gameSaveStatus).toBe('saved-local'));
      const [savedId] = storeData.keys();
      saved.unmount();
      const first = game('first');
      const second = game('second');
      const view = guest(first.engine);
      const finishFirst = await delayWrite(view, first);
      view.rerender(second.engine);
      const finishSecond = await delayWrite(view, second);
      view.rerender(game('playing').engine);
      act(() => view.result.current.setAutoSaveGames(false));
      await act(async () => {
        finishSecond();
        finishFirst();
      });
      await act(async () => {
        await getPendingCount();
      });
      expect([...storeData.keys()]).toEqual([savedId]);
      expect(view.result.current.gameSaveStatus).toBe('idle');
      expect(deleteAttempts).toBe(0);
      expect(send).not.toHaveBeenCalled();
    });

    it('cancels a guest write while the previous board is being replaced', async () => {
      const old = game('old-board');
      const view = guest(old.engine);
      old.win();
      view.rerender(old.engine);
      expect(view.result.current.gameSaveStatus).toBe('saving');
      view.rerender(null);
      act(() => view.result.current.setAutoSaveGames(false));
      await act(async () => {
        await getPendingCount();
      });
      expect(storeData.size).toBe(0);
      expect(send).not.toHaveBeenCalled();
    });

    it('cancels an outstanding guest write when switching off and leaving together', async () => {
      const board = game('leaving');
      const view = guest(board.engine);
      const finish = await delayWrite(view, board);
      act(() => {
        view.result.current.setAutoSaveGames(false);
        view.unmount();
      });
      await act(async () => {
        finish();
        await getPendingCount();
      });
      expect(storeData.size).toBe(0);
      expect(deleteAttempts).toBe(0);
      expect(send).not.toHaveBeenCalled();
    });

    it('does not abort a separate account write when a guest opts out', async () => {
      let finish!: () => void;
      holdNextAdd = (complete) => {
        finish = complete;
      };
      send.mockResolvedValue(response());
      const account = await play();
      await waitFor(() => expect(finish).toBeDefined());
      const view = guest(game('guest').engine);
      act(() => view.result.current.setAutoSaveGames(false));
      await act(async () => finish());
      await waitFor(() => expect(account.result.current.gameSaveStatus).toBe('saved'));
      expect(send).toHaveBeenCalledTimes(1);
      expect(storeData.size).toBe(0);
    });

    it('allows a pending guest write to finish on reset when saving stays on', async () => {
      const old = game('older');
      const view = guest(old.engine);
      const finish = await delayWrite(view, old);
      view.rerender(game('newer').engine);
      await act(async () => finish());
      expect([...storeData.values()].map((row) => row.finalState.id)).toEqual(['older']);
      expect(view.result.current.gameSaveStatus).toBe('idle');
      expect(view.result.current.gameSavedRef.current).toBe(false);
      expect(send).not.toHaveBeenCalled();
    });
  });

  it('honors a guest opt-out before the database opens and permits a later explicit save', async () => {
    const v = await play('');
    expect(v.result.current.gameSaveStatus).toBe('saving');
    act(() => v.result.current.setAutoSaveGames(false));
    await waitFor(() => expect(v.result.current.gameSaveStatus).not.toBe('saving'));
    expect(storeData.size).toBe(0);
    expect(v.result.current.gameSaveStatus).toBe('idle');
    expect(v.result.current.gameSavedRef.current).toBe(false);

    act(() => v.result.current.setAutoSaveGames(true));
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
    expect(storeData.size).toBe(1);
    expect(send).not.toHaveBeenCalled();
  });

  it.each([false, true])(
    'rolls back only the pending guest transaction on opt-out (re-enable %s)',
    async (reenable) => {
      let finish!: () => void;
      holdNextAdd = (done) => {
        finish = done;
      };
      const v = await play('');
      await waitFor(() => expect(finish).toBeDefined());
      const [pendingId] = storeData.keys();
      act(() => v.result.current.setAutoSaveGames(false));
      if (reenable) act(() => v.result.current.setAutoSaveGames(true));
      await act(async () => finish());
      await waitFor(() => expect(v.result.current.gameSaveStatus).not.toBe('saving'));
      expect(storeData.has(pendingId)).toBe(false);
      expect(storeData.size).toBe(reenable ? 1 : 0);
      expect(v.result.current.gameSaveStatus).toBe(reenable ? 'saved-local' : 'idle');
      expect(v.result.current.gameSavedRef.current).toBe(reenable);
      expect(deleteAttempts).toBe(0);
      expect(send).not.toHaveBeenCalled();
    }
  );

  it('leaves a committed guest recording alone on later opt-out', async () => {
    const v = await play('');
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
    const [id] = storeData.keys();
    act(() => v.result.current.setAutoSaveGames(false));
    expect(storeData.get(id)?.metadata.syncPolicy).toBe('local_only');
    expect(v.result.current.gameSavedRef.current).toBe(true);
    expect(send).not.toHaveBeenCalled();
  });

  it('honors an opt-out while a pre-upload write is in progress', async () => {
    send.mockResolvedValue(response());
    const v = await play();
    expect(held.size).toBe(1);
    act(() => v.result.current.setAutoSaveGames(false));
    await waitFor(() => expect(held.size).toBe(0));
    expect(send).not.toHaveBeenCalled();
    expect(storeData.size).toBe(0);
    expect(v.result.current.gameSaveStatus).toBe('idle');
    act(() => v.result.current.setAutoSaveGames(true));
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved'));
    expect(send).toHaveBeenCalledTimes(1);
  });

  it.each(['missing locks', 'denied lock', 'quota'])(
    'still saves online when the browser has %s',
    async (problem) => {
      if (problem === 'missing locks') Reflect.deleteProperty(navigator, 'locks');
      if (problem === 'denied lock')
        jest.spyOn(locks, 'request').mockRejectedValueOnce(new Error('denied'));
      if (problem === 'quota') abortNextWrite = true;
      send.mockResolvedValue(response());
      const v = await play();
      await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved'));
      expect(send).toHaveBeenCalledTimes(1);
      expect(storeData.size).toBe(0);
    }
  );

  it('keeps a failed pre-write fallback restricted to the original account', async () => {
    abortNextWrite = true;
    send.mockRejectedValue(new Error('offline'));
    const v = await play();
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
    expect(storeData.size).toBe(1);
    expect(await getPendingCount('another')).toBe(0);
    expect(await getPendingCount(owner)).toBe(1);
  });

  it('rejects stale reads, a busy lock and an incomplete ownership marker', async () => {
    send.mockRejectedValue(new Error('offline'));
    const v = await play();
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
    const row = [...storeData.values()][0];
    if (!row) throw Error('Missing saved row');
    const { retryAccountUpload } = await import('../../../src/client/services/LocalGameStorage');
    const retry = jest.fn(async () => true);
    await locks.request('ringrift:replay:' + row.id, {}, async () => {
      expect(await retryAccountUpload(row.id, owner, retry)).toBeNull();
    });
    expect(await retryAccountUpload(row.id, 'another', retry)).toBeNull();
    delete row.accountId;
    expect(await getPendingCount(owner)).toBe(0);
    expect(await retryAccountUpload(row.id, owner, retry)).toBeNull();
    storeData.clear();
    expect(await retryAccountUpload(row.id, owner, retry)).toBeNull();
    expect(retry).not.toHaveBeenCalled();
  });

  it('keeps a game started by an account out of guest history when sign-out precedes victory', async () => {
    send.mockResolvedValue(response());
    const v = await play(owner, '');
    await waitFor(() => {
      expect(storeData.size).toBe(1);
      expect(held.size).toBe(0);
    });
    expect(v.result.current.gameSaveStatus).toBe('idle');
    const { listGuestGames } = await import('../../../src/client/services/LocalGameStorage');
    expect(await listGuestGames()).toEqual([]);
    expect(await getPendingCount(owner)).toBe(1);
    expect(send).not.toHaveBeenCalled();
    v.rerender(owner);
    expect(v.result.current.gameSaveStatus).toBe('saved-local');
    await waitFor(() => expect(storeData.size).toBe(0));
    expect(send).toHaveBeenCalledTimes(1);
  });
  it('keeps a fallback account-specific with no Web Locks and still retries it on reconnect', async () => {
    Reflect.deleteProperty(navigator, 'locks');
    send.mockRejectedValueOnce(new Error('lost')).mockResolvedValue(response());
    const v = await play();
    await waitFor(() => expect(v.result.current.gameSaveStatus).toBe('saved-local'));
    expect(await getPendingCount()).toBe(0);
    expect(await getPendingCount('another')).toBe(0);
    expect(await getPendingCount(owner)).toBe(1);
    await act(async () => {
      await GameSyncService.triggerSync();
    });
    expect(send).toHaveBeenCalledTimes(2);
    expect(storeData.size).toBe(0);
  });

  it.each([owner, 'another'])(
    'refreshes only the active owner after leaving a locked board (%s)',
    async (account) => {
      const online = Object.getOwnPropertyDescriptor(navigator, 'onLine');
      let rejectInitial!: (error: Error) => void;
      send.mockImplementationOnce(
        () =>
          new Promise((_, reject) => {
            rejectInitial = reject;
          })
      );
      const first = await play(owner);
      await waitFor(() => expect(send).toHaveBeenCalledTimes(1));
      expect(held.size).toBe(1);
      first.unmount();
      try {
        Object.defineProperty(navigator, 'onLine', { value: false, configurable: true });
        const opening = createTestGameState({ id: 'second-board', moveHistory: [] });
        const engine = {
          getGameState: () => opening,
          getVictoryResult: () => null,
        } as unknown as ClientSandboxEngine;
        const second = renderHook(() =>
          useSandboxPersistence({
            engine,
            accountId: account,
            serverPersistenceEnabled: true,
            numPlayers: 2,
            playerTypes: ['human', 'human'],
          })
        );
        await act(async () => {
          await GameSyncService.refreshPendingCount();
        });
        expect(second.result.current.pendingLocalGames).toBe(0);
        expect(await getPendingCount(owner)).toBe(0);
        await act(async () => rejectInitial(new Error('offline')));
        await waitFor(() => expect(held.size).toBe(0));
        expect(await getPendingCount(owner)).toBe(1);
        expect(await getPendingCount('another')).toBe(0);
        await waitFor(() =>
          expect(second.result.current.pendingLocalGames).toBe(account === owner ? 1 : 0)
        );
        expect(second.result.current.gameSaveStatus).toBe('idle');
        expect(send).toHaveBeenCalledTimes(1);
        second.unmount();
      } finally {
        if (online) Object.defineProperty(navigator, 'onLine', online);
        else Reflect.deleteProperty(navigator, 'onLine');
      }
    }
  );
});
