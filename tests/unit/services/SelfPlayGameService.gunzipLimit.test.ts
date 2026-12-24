import Database from 'better-sqlite3';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { gzipSync } from 'zlib';
import {
  SelfPlayGameService,
  SelfPlayRecordDamagedError,
} from '../../../src/server/services/SelfPlayGameService';

describe('SelfPlayGameService bounded gzip decompression', () => {
  let tmpDir: string;
  let dbPath: string;
  let service: SelfPlayGameService;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-selfplay-gzip-'));
    dbPath = path.join(tmpDir, 'synthetic.db');
    service = new SelfPlayGameService();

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
        initial_state_json BLOB NOT NULL,
        compressed INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE game_moves (
        game_id TEXT NOT NULL,
        move_number INTEGER NOT NULL,
        turn_number INTEGER NOT NULL,
        player INTEGER NOT NULL,
        phase TEXT NOT NULL,
        move_type TEXT NOT NULL,
        move_json TEXT NOT NULL,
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

    // 18 MiB highly compressible JSON payload (> 16 MiB bound), compresses to ~20 KiB.
    const oversizedJson = `{"pad":"${'a'.repeat(18 * 1024 * 1024)}"}`;
    const bomb = gzipSync(Buffer.from(oversizedJson, 'utf8'));
    const valid = gzipSync(
      Buffer.from(JSON.stringify({ id: 'ok-game', boardType: 'square8' }), 'utf8')
    );

    db.prepare(
      `INSERT INTO games VALUES ('bomb-game', 'square8', 2, NULL, 0, 0, '2026-12-24T00:00:00Z', NULL, 'completed', 'selfplay', NULL, 10)`
    ).run();
    db.prepare(`INSERT INTO game_initial_state VALUES ('bomb-game', ?, 1)`).run(bomb);

    db.prepare(
      `INSERT INTO games VALUES ('ok-game', 'square8', 2, NULL, 0, 0, '2026-12-24T00:00:00Z', NULL, 'completed', 'selfplay', NULL, 10)`
    ).run();
    db.prepare(`INSERT INTO game_initial_state VALUES ('ok-game', ?, 1)`).run(valid);
    db.close();
  });

  afterEach(() => {
    service.closeAll();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('rejects oversized compressed initial_state_json with SelfPlayRecordDamagedError', () => {
    expect(() => service.getGame(dbPath, 'bomb-game')).toThrow(SelfPlayRecordDamagedError);
  });

  it('continues to decompress valid compressed initial_state_json normally', () => {
    const detail = service.getGame(dbPath, 'ok-game');
    expect(detail).not.toBeNull();
    expect(detail?.initialState).toEqual({ id: 'ok-game', boardType: 'square8' });
  });
});
