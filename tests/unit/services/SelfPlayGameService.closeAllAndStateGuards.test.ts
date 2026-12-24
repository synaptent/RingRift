import Database from 'better-sqlite3';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {
  SelfPlayGameService,
  SelfPlayRecordDamagedError,
} from '../../../src/server/services/SelfPlayGameService';

describe('SelfPlayGameService closeAll fault isolation and initialState shape validation', () => {
  let tmpDir: string;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-selfplay-guard-'));
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('closeAll closes remaining cached handles and clears dbCache even when an earlier close throws', () => {
    const service = new SelfPlayGameService();
    const closed: string[] = [];
    const cache = (
      service as unknown as {
        dbCache: Map<string, { db: { close: () => void }; dev: bigint; ino: bigint }>;
      }
    ).dbCache;

    cache.set('/tmp/a.db', {
      db: {
        close: () => {
          closed.push('a');
          throw new Error('SQLITE_BUSY on close');
        },
      },
      dev: 1n,
      ino: 1n,
    });
    cache.set('/tmp/b.db', {
      db: {
        close: () => {
          closed.push('b');
        },
      },
      dev: 1n,
      ino: 2n,
    });

    expect(() => service.closeAll()).not.toThrow();
    expect(closed).toEqual(['a', 'b']);
    expect(cache.size).toBe(0);
  });

  it('getGame throws SelfPlayRecordDamagedError when initial_state_json parses to a non-object JSON value', () => {
    const dbPath = path.join(tmpDir, 'bad-initial.db');
    const db = new Database(dbPath);
    db.exec(`
      CREATE TABLE games (
        game_id TEXT PRIMARY KEY,
        board_type TEXT,
        num_players INTEGER,
        winner INTEGER,
        total_moves INTEGER,
        total_turns INTEGER,
        created_at TEXT,
        completed_at TEXT,
        game_status TEXT,
        source TEXT,
        termination_reason TEXT,
        duration_ms INTEGER
      );
      CREATE TABLE game_initial_state (
        game_id TEXT PRIMARY KEY,
        initial_state_json TEXT,
        compressed INTEGER
      );
      CREATE TABLE game_moves (
        game_id TEXT,
        move_number INTEGER,
        turn_number INTEGER,
        player INTEGER,
        phase TEXT,
        move_type TEXT,
        move_json TEXT,
        think_time_ms INTEGER,
        engine_eval REAL
      );
      CREATE TABLE game_players (
        game_id TEXT,
        player_number INTEGER,
        player_type TEXT,
        ai_type TEXT,
        ai_difficulty INTEGER,
        ai_profile_id TEXT,
        final_eliminated_rings INTEGER,
        final_territory_spaces INTEGER
      );
    `);
    db.prepare(
      `INSERT INTO games VALUES ('g-bad', 'square8', 2, 1, 0, 0, '2026-01-01T00:00:00Z', '2026-01-01T00:01:00Z', 'completed', 'selfplay', 'victory', 1000)`
    ).run();
    db.prepare(`INSERT INTO game_initial_state VALUES ('g-bad', '[]', 0)`).run();
    db.close();

    const service = new SelfPlayGameService();
    try {
      expect(() => service.getGame(dbPath, 'g-bad')).toThrow(SelfPlayRecordDamagedError);
    } finally {
      service.closeAll();
    }
  });
});
