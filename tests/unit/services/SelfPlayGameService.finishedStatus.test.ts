import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import Database from 'better-sqlite3';
import { SelfPlayGameService } from '../../../src/server/services/SelfPlayGameService';

describe('SelfPlayGameService game_status="finished" completion parity (EXT24-RR-10)', () => {
  let tmpDir: string;
  let dbPath: string;
  let service: SelfPlayGameService;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-ext24-rr10-'));
    dbPath = path.join(tmpDir, 'games.db');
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
        game_status TEXT NOT NULL,
        source TEXT,
        termination_reason TEXT,
        duration_ms INTEGER
      );
      CREATE TABLE game_initial_state (
        game_id TEXT PRIMARY KEY,
        initial_state_json TEXT NOT NULL,
        compressed INTEGER DEFAULT 0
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
    db.prepare(
      `INSERT INTO games (game_id, board_type, num_players, winner, total_moves, total_turns, created_at, completed_at, game_status, source, termination_reason, duration_ms)
       VALUES (?, 'square8', 2, ?, 12, 6, '2026-03-01T00:00:00Z', ?, ?, 'self_play', ?, 5000)`
    ).run('g-finished-win', 1, '2026-03-01T00:05:00Z', 'finished', 'ring_elimination');
    db.prepare(
      `INSERT INTO games (game_id, board_type, num_players, winner, total_moves, total_turns, created_at, completed_at, game_status, source, termination_reason, duration_ms)
       VALUES (?, 'square8', 2, NULL, 20, 10, '2026-03-01T01:00:00Z', ?, ?, 'self_play', ?, 6000)`
    ).run('g-finished-draw', '2026-03-01T01:05:00Z', 'finished', 'draw');
    db.prepare(
      `INSERT INTO games (game_id, board_type, num_players, winner, total_moves, total_turns, created_at, completed_at, game_status, source, termination_reason, duration_ms)
       VALUES (?, 'square8', 2, NULL, 4, 2, '2026-03-01T02:00:00Z', '2026-03-01T02:01:00Z', 'active', 'self_play', NULL, 1000)`
    ).run('g-active');
    db.close();
    service = new SelfPlayGameService();
  });

  afterEach(() => {
    service.closeAll();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('reports completed=true for game_status="finished" in listGames and getGame while keeping active false', () => {
    const listed = Object.fromEntries(service.listGames(dbPath).map((g) => [g.gameId, g]));
    expect(listed['g-finished-win']?.completed).toBe(true);
    expect(listed['g-finished-draw']?.completed).toBe(true);
    expect(listed['g-active']?.completed).toBe(false);

    expect(service.getGame(dbPath, 'g-finished-win')?.completed).toBe(true);
    expect(service.getGame(dbPath, 'g-finished-draw')?.completed).toBe(true);
    expect(service.getGame(dbPath, 'g-active')?.completed).toBe(false);
  });

  it('buckets finished draws as "draw" (not "unfinished") in getStats', () => {
    const stats = service.getStats(dbPath);
    expect(stats.byWinner).toEqual({
      p1: 1,
      draw: 1,
      unfinished: 1,
    });
  });
});
