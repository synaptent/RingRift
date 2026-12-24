/**
 * Regression tests for PersistentMatchmakingService and SelfPlayGameService.
 */

import Database from 'better-sqlite3';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { PersistentMatchmakingService } from '../../../src/server/services/PersistentMatchmakingService';
import {
  SelfPlayGameService,
  SelfPlayRecordDamagedError,
  importSelfPlayGameAsGameRecord,
} from '../../../src/server/services/SelfPlayGameService';

const mockGetDatabaseClient = jest.fn();
const mockSerializableWrite = jest.fn();

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockGetDatabaseClient(),
}));

jest.mock('../../../src/server/database/serializableWrite', () => ({
  serializableWrite: (...args: unknown[]) => mockSerializableWrite(...args),
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

function createTempSelfPlayDb(
  withActiveGame = false,
  withDamagedRow = false
): {
  dir: string;
  dbPath: string;
} {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-selfplay-reg-'));
  const dbPath = path.join(dir, 'games.db');
  const db = new Database(dbPath);
  db.exec(`
    CREATE TABLE games (
      game_id TEXT PRIMARY KEY,
      board_type TEXT NOT NULL,
      num_players INTEGER NOT NULL,
      winner INTEGER,
      total_moves INTEGER NOT NULL,
      total_turns INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      completed_at TEXT,
      game_status TEXT,
      source TEXT,
      termination_reason TEXT,
      duration_ms INTEGER
    );
    CREATE TABLE game_initial_state (
      game_id TEXT PRIMARY KEY,
      initial_state_json BLOB,
      compressed INTEGER DEFAULT 0
    );
    CREATE TABLE game_moves (
      game_id TEXT NOT NULL,
      move_number INTEGER NOT NULL,
      turn_number INTEGER NOT NULL,
      player INTEGER NOT NULL,
      phase TEXT NOT NULL,
      move_type TEXT NOT NULL,
      move_json TEXT,
      think_time_ms INTEGER,
      engine_eval REAL
    );
    CREATE TABLE game_players (
      game_id TEXT NOT NULL,
      player_number INTEGER NOT NULL,
      player_type TEXT NOT NULL,
      ai_type TEXT,
      ai_difficulty INTEGER,
      ai_profile_id TEXT,
      final_eliminated_rings INTEGER,
      final_territory_spaces INTEGER
    );
  `);

  if (withActiveGame) {
    db.prepare(`INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
      'g-active',
      'square8',
      2,
      null,
      4,
      2,
      '2026-12-22T00:00:00Z',
      '2026-12-22T00:01:00Z',
      'active',
      'selfplay',
      null,
      1000
    );
  }
  if (withDamagedRow) {
    db.prepare(`INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
      'g-damaged',
      'square8',
      2,
      1,
      1,
      1,
      '2026-12-22T00:00:00Z',
      '2026-12-22T00:01:00Z',
      'completed',
      'selfplay',
      'ring_elimination',
      1000
    );
    db.prepare(`INSERT INTO game_initial_state VALUES (?, ?, ?)`).run('g-damaged', null, 0);
  }
  db.close();
  return { dir, dbPath };
}

describe('PersistentMatchmakingService and SelfPlayGameService regressions', () => {
  const tempDirs: string[] = [];

  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterEach(() => {
    jest.useRealTimers();
    for (const dir of tempDirs.splice(0)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  describe('SelfPlayGameService', () => {
    it('returns empty array for limit=0 and rejects negative limit/offset', () => {
      const { dir, dbPath } = createTempSelfPlayDb(true);
      tempDirs.push(dir);
      const svc = new SelfPlayGameService();
      try {
        expect(svc.listGames(dbPath, { limit: 0 })).toEqual([]);
        expect(() => svc.listGames(dbPath, { limit: -1 })).toThrow(RangeError);
        expect(() => svc.listGames(dbPath, { offset: -5 })).toThrow(RangeError);
      } finally {
        svc.closeAll();
      }
    });

    it('throws SelfPlayRecordDamagedError instead of TypeError when initial_state_json is NULL', () => {
      const { dir, dbPath } = createTempSelfPlayDb(false, true);
      tempDirs.push(dir);
      const svc = new SelfPlayGameService();
      try {
        expect(() => svc.getGame(dbPath, 'g-damaged')).toThrow(SelfPlayRecordDamagedError);
      } finally {
        svc.closeAll();
      }
    });

    it('returns numeric avgMoves=0 on an empty database instead of null', () => {
      const { dir, dbPath } = createTempSelfPlayDb(false, false);
      tempDirs.push(dir);
      const svc = new SelfPlayGameService();
      try {
        const stats = svc.getStats(dbPath);
        expect(stats.totalGames).toBe(0);
        expect(stats.avgMoves).toBe(0);
      } finally {
        svc.closeAll();
      }
    });

    it('rejects active games in importSelfPlayGameAsGameRecord even when completed_at is non-null', async () => {
      const { dir, dbPath } = createTempSelfPlayDb(true, false);
      tempDirs.push(dir);
      mockGetDatabaseClient.mockReturnValue({});
      const svc = new SelfPlayGameService();
      try {
        await expect(
          importSelfPlayGameAsGameRecord({ dbPath, gameId: 'g-active' }, svc)
        ).rejects.toThrow(/not completed/i);
      } finally {
        svc.closeAll();
      }
    });
  });

  describe('PersistentMatchmakingService', () => {
    it('clamps negative clock-skew waitTime so rating bounds never invert or shrink', async () => {
      const wsServer = {
        hasLiveSocket: jest.fn().mockReturnValue(true),
        sendToUser: jest.fn(),
      };
      mockGetDatabaseClient.mockReturnValue(null);
      const svc = new PersistentMatchmakingService(wsServer as never);
      await (svc as unknown as { initialized: Promise<void> }).initialized;

      const futureJoined = new Date(Date.now() + 60_000);
      const prefs = {
        boardType: 'square8' as const,
        ratingRange: { min: 1400, max: 1600 },
        timeControl: { min: 300, max: 600 },
      };
      const localQueue = (svc as unknown as { localQueue: Map<string, unknown> }).localQueue;
      localQueue.set('u1', {
        id: 'q1',
        ticketId: 't1',
        userId: 'u1',
        socketId: 's1',
        preferences: prefs,
        rating: 1500,
        joinedAt: futureJoined,
      });
      localQueue.set('u2', {
        id: 'q2',
        ticketId: 't2',
        userId: 'u2',
        socketId: 's2',
        preferences: prefs,
        rating: 1500,
        joinedAt: futureJoined,
      });

      const stats = svc.getQueueStats();
      expect(stats.avgWaitTime).toBe(0);

      const createMatchSpy = jest
        .spyOn(svc as unknown as { createMatch: () => Promise<boolean> }, 'createMatch')
        .mockResolvedValue(true);

      const matched = await (
        svc as unknown as { findMatch: (e: unknown) => Promise<unknown> }
      ).findMatch(localQueue.get('u1'));

      expect(matched).not.toBeNull();
      expect(createMatchSpy).toHaveBeenCalledTimes(1);
      await svc.shutdown();
    });

    it('handles recovery query failure inside createMatch catch block without throwing', async () => {
      const wsServer = {
        hasLiveSocket: jest.fn().mockReturnValue(true),
        sendToUser: jest.fn(),
      };
      const db = {
        matchmakingQueue: {
          findMany: jest.fn().mockRejectedValue(new Error('DB still offline')),
        },
      };
      mockGetDatabaseClient.mockReturnValue(db);
      mockSerializableWrite.mockRejectedValueOnce(new Error('Connection lost'));

      const svc = new PersistentMatchmakingService(wsServer as never);
      await (svc as unknown as { initialized: Promise<void> }).initialized;

      const entry1 = {
        id: 'q1',
        ticketId: 't1',
        userId: 'u1',
        socketId: 's1',
        preferences: {
          boardType: 'square8' as const,
          ratingRange: { min: 1400, max: 1600 },
          timeControl: { min: 300, max: 600 },
        },
        rating: 1500,
        joinedAt: new Date(),
      };
      const entry2 = { ...entry1, id: 'q2', ticketId: 't2', userId: 'u2', socketId: 's2' };
      const localQueue = (svc as unknown as { localQueue: Map<string, unknown> }).localQueue;
      localQueue.set('u1', entry1);
      localQueue.set('u2', entry2);

      const ok = await (
        svc as unknown as { createMatch: (a: unknown, b: unknown) => Promise<boolean> }
      ).createMatch(entry1, entry2);

      expect(ok).toBe(false);
      await svc.shutdown();
    });
  });
});
