import * as path from 'path';
import * as fs from 'fs';
import Database from 'better-sqlite3';
import { tmpdir } from 'os';
import { gzipSync } from 'zlib';

import { selfPlayFixture } from '../../utils/selfPlayDetail';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { verifiedSelfPlayRecord } from '../../../src/server/services/verifiedSelfPlayRecord';
import {
  SelfPlayGameService,
  getSelfPlayGameService,
} from '../../../src/server/services/SelfPlayGameService';

describe('SelfPlayGameService', () => {
  let service: SelfPlayGameService;
  let testDbPath: string;

  beforeAll(() => {
    // Create a temporary test database
    testDbPath = path.join(tmpdir(), `ringrift-test-${Date.now()}.db`);
    const db = new Database(testDbPath);

    // Create the required tables matching the Python GameReplayDB schema
    db.exec(`
      CREATE TABLE IF NOT EXISTS games (
        game_id TEXT PRIMARY KEY,
        board_type TEXT NOT NULL,
        num_players INTEGER NOT NULL,
        winner INTEGER,
        total_moves INTEGER DEFAULT 0,
        total_turns INTEGER DEFAULT 0,
        created_at TEXT NOT NULL,
        completed_at TEXT,
        source TEXT,
        termination_reason TEXT,
        duration_ms INTEGER
      );

      CREATE TABLE IF NOT EXISTS game_initial_state (
        game_id TEXT PRIMARY KEY,
        initial_state_json TEXT NOT NULL,
        compressed INTEGER DEFAULT 0,
        FOREIGN KEY (game_id) REFERENCES games(game_id)
      );

      CREATE TABLE IF NOT EXISTS game_moves (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id TEXT NOT NULL,
        move_number INTEGER NOT NULL,
        turn_number INTEGER NOT NULL,
        player INTEGER NOT NULL,
        phase TEXT NOT NULL,
        move_type TEXT NOT NULL,
        move_json TEXT NOT NULL,
        think_time_ms INTEGER,
        engine_eval REAL,
        FOREIGN KEY (game_id) REFERENCES games(game_id)
      );

      CREATE TABLE IF NOT EXISTS game_players (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id TEXT NOT NULL,
        player_number INTEGER NOT NULL,
        player_type TEXT NOT NULL,
        ai_type TEXT,
        ai_difficulty INTEGER,
        ai_profile_id TEXT,
        final_eliminated_rings INTEGER,
        final_territory_spaces INTEGER,
        FOREIGN KEY (game_id) REFERENCES games(game_id)
      );

      CREATE TABLE IF NOT EXISTS game_state_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id TEXT NOT NULL,
        move_number INTEGER NOT NULL,
        state_json TEXT NOT NULL,
        compressed INTEGER DEFAULT 0,
        FOREIGN KEY (game_id) REFERENCES games(game_id)
      );
    `);

    // Insert test data
    const now = new Date().toISOString();
    const completedAt = new Date(Date.now() + 60000).toISOString();

    // Game 1: Completed with winner
    db.prepare(
      `
      INSERT INTO games (game_id, board_type, num_players, winner, total_moves, total_turns, created_at, completed_at, source, termination_reason, duration_ms)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run(
      'game-001',
      'square8',
      2,
      1,
      50,
      25,
      now,
      completedAt,
      'selfplay',
      'ring_elimination',
      60000
    );

    // Game 2: Completed draw
    db.prepare(
      `
      INSERT INTO games (game_id, board_type, num_players, winner, total_moves, total_turns, created_at, completed_at, source, termination_reason, duration_ms)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run('game-002', 'hexagonal', 3, null, 100, 50, now, completedAt, 'cmaes', 'timeout', 120000);

    // Game 3: In progress (no completed_at)
    db.prepare(
      `
      INSERT INTO games (game_id, board_type, num_players, winner, total_moves, total_turns, created_at, completed_at, source, termination_reason, duration_ms)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run('game-003', 'square8', 2, null, 10, 5, now, null, 'selfplay', null, null);

    // Insert initial state for game-001
    db.prepare(
      `
      INSERT INTO game_initial_state (game_id, initial_state_json, compressed)
      VALUES (?, ?, ?)
    `
    ).run(
      'game-001',
      JSON.stringify({ boardType: 'square8', players: [{ playerNumber: 1 }, { playerNumber: 2 }] }),
      0
    );

    // Insert moves for game-001
    db.prepare(
      `
      INSERT INTO game_moves (game_id, move_number, turn_number, player, phase, move_type, move_json, think_time_ms, engine_eval)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run(
      'game-001',
      1,
      1,
      1,
      'placement',
      'PLACE_RING',
      JSON.stringify({ type: 'PLACE_RING', position: 'a1' }),
      100,
      0.5
    );

    db.prepare(
      `
      INSERT INTO game_moves (game_id, move_number, turn_number, player, phase, move_type, move_json, think_time_ms, engine_eval)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run(
      'game-001',
      2,
      1,
      2,
      'placement',
      'PLACE_RING',
      JSON.stringify({ type: 'PLACE_RING', position: 'b2' }),
      150,
      -0.2
    );

    // Insert players for game-001
    db.prepare(
      `
      INSERT INTO game_players (game_id, player_number, player_type, ai_type, ai_difficulty, ai_profile_id, final_eliminated_rings, final_territory_spaces)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run('game-001', 1, 'ai', 'mcts', 5, null, 3, 10);

    db.prepare(
      `
      INSERT INTO game_players (game_id, player_number, player_type, ai_type, ai_difficulty, ai_profile_id, final_eliminated_rings, final_territory_spaces)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `
    ).run('game-001', 2, 'ai', 'mcts', 5, null, 5, 8);

    // Insert a snapshot for game-001
    db.prepare(
      `
      INSERT INTO game_state_snapshots (game_id, move_number, state_json, compressed)
      VALUES (?, ?, ?, ?)
    `
    ).run('game-001', 25, JSON.stringify({ moveNumber: 25, phase: 'movement' }), 0);

    db.close();
  });

  afterAll(() => {
    // Clean up test database
    if (fs.existsSync(testDbPath)) {
      fs.unlinkSync(testDbPath);
    }
  });

  beforeEach(() => {
    service = new SelfPlayGameService();
  });

  afterEach(() => {
    service.closeAll();
  });

  describe('archive discovery', () => {
    let root: string;
    let archive: string;

    beforeEach(() => {
      root = fs.mkdtempSync(path.join(tmpdir(), 'selfplay-list-'));
      const games = path.join(root, 'data', 'games');
      fs.mkdirSync(games, { recursive: true });
      archive = path.join(games, 'recordings.db');
      fs.copyFileSync(testDbPath, archive);
      const empty = new Database(path.join(games, 'empty.db'));
      try {
        empty.exec('CREATE TABLE games (created_at TEXT)');
      } finally {
        empty.close();
      }
      new Database(path.join(games, 'unrelated.db')).close();
      fs.writeFileSync(path.join(games, 'broken.db'), 'not a database');
    });

    afterEach(() => {
      service.closeAll();
      fs.rmSync(root, { recursive: true, force: true });
    });

    it.each([
      [
        'move',
        "UPDATE game_moves SET move_json = ? WHERE game_id = 'game-001' AND move_number = 2",
        '{"broken":',
      ],
      [
        'initial state',
        "UPDATE game_initial_state SET initial_state_json = ? WHERE game_id = 'game-001'",
        '{"board":',
      ],
      [
        'initial state',
        "UPDATE game_initial_state SET initial_state_json = ?, compressed = 1 WHERE game_id = 'game-001'",
        gzipSync('{}').subarray(0, 5),
      ],
    ] as const)(
      'reports unreadable %s data without losing the rest of the archive (case %#)',
      (part, sql, data) => {
        const db = new Database(archive);
        try {
          expect(db.prepare(sql).run(data).changes).toBe(1);
        } finally {
          db.close();
        }

        const failure = expect.objectContaining({
          name: 'SelfPlayRecordDamagedError',
          gameId: 'game-001',
          part,
        });
        expect(() => service.getGame(archive, 'game-001')).toThrow(failure);
        expect(() => service.getStateAtMove(archive, 'game-001', 1)).toThrow(failure);
        expect(service.getGame(archive, 'game-002')?.gameId).toBe('game-002');
      }
    );

    it.each([0, 1])('replays legacy move_json wrappers starting at row %i', (base) => {
      const { detail } = selfPlayFixture();
      const db = new Database(archive);
      try {
        db.prepare(
          "UPDATE games SET board_type = ?, total_moves = ? WHERE game_id = 'game-003'"
        ).run(detail.boardType, 3);
        db.prepare("INSERT INTO game_initial_state VALUES ('game-003', ?, 0)").run(
          JSON.stringify(detail.initialState)
        );
        const insert = db.prepare(`INSERT INTO game_moves
          (game_id, move_number, turn_number, player, phase, move_type, move_json)
          VALUES ('game-003', ?, ?, ?, ?, ?, ?)`);
        for (const [i, row] of detail.moves.slice(0, 3).entries()) {
          // Python's legacy reader accepts one nested JSON string or object.
          // A native action can also carry a move_json annotation. Leave it alone.
          const stored =
            i === 2
              ? { ...(row.move as object), move_json: 'annotation' }
              : {
                  player: row.player,
                  move_type: row.moveType,
                  move_number: base + i,
                  move_json: i === 0 ? JSON.stringify(row.move) : row.move,
                };
          insert.run(
            base + i,
            row.turnNumber,
            row.player,
            row.phase,
            row.moveType,
            JSON.stringify(stored)
          );
        }
      } finally {
        db.close();
      }
      const end = service.getStateAtMove(archive, 'game-003', 3);
      expect(end?.moveHistory.map((m) => m.moveNumber)).toEqual([1, 2, 3]);
      const moves = service.getGame(archive, 'game-003')?.moves;
      expect(moves?.slice(0, 2).map((row) => row.move)).toEqual(
        detail.moves.slice(0, 2).map((row) => row.move)
      );
      expect(moves?.[2].move).toMatchObject({
        move_json: 'annotation',
        type: detail.moves[2].moveType,
      });
    });

    it.each([
      { move_json: '{' },
      { move_json: null },
      { move_json: { move_json: { type: 'PLACE_RING', player: 1 } } },
      { player: 2 },
      { move_type: 'other' },
      { move_number: 2 },
      { move_json: { player: 2, type: 'PLACE_RING' } },
      { move_json: { player: 1, type: 'other' } },
    ])('reports a damaged move wrapper without losing other games (case %#)', (change) => {
      const stored = { move_json: { player: 1, type: 'PLACE_RING' }, ...change };
      const db = new Database(archive);
      try {
        db.prepare(
          "UPDATE game_moves SET move_json = ? WHERE game_id = 'game-001' AND move_number = 1"
        ).run(JSON.stringify(stored));
      } finally {
        db.close();
      }
      expect(() => service.getGame(archive, 'game-001')).toThrow(
        expect.objectContaining({
          name: 'SelfPlayRecordDamagedError',
          gameId: 'game-001',
          part: 'move',
        })
      );
      expect(service.getGame(archive, 'game-002')?.gameId).toBe('game-002');
    });

    it('still opens an intact compressed recording', () => {
      const db = new Database(archive);
      try {
        db.prepare(
          "UPDATE game_initial_state SET initial_state_json = ?, compressed = 1 WHERE game_id = 'game-001'"
        ).run(gzipSync(JSON.stringify({ boardType: 'square8' })));
      } finally {
        db.close();
      }
      expect(service.getGame(archive, 'game-001')?.initialState).toEqual({ boardType: 'square8' });
    });

    it('uses the recorded status even when completed_at is the last move time', () => {
      const db = new Database(archive);
      try {
        db.exec(`
          ALTER TABLE games ADD COLUMN game_status TEXT;
          UPDATE games SET game_status = 'completed';
          UPDATE games SET completed_at = NULL WHERE game_id = 'game-002';
          UPDATE games SET game_status = 'active', completed_at = created_at WHERE game_id = 'game-003';
          INSERT INTO games (game_id, board_type, num_players, winner, created_at, game_status)
            VALUES ('p2', 'square8', 2, 2, '2026-01-01', 'completed'),
                   ('waiting', 'square8', 2, NULL, '2026-01-01', 'waiting'),
                   ('paused', 'square8', 2, NULL, '2026-01-01', 'paused'),
                   ('abandoned', 'square8', 2, NULL, '2026-01-01', 'abandoned');
        `);
      } finally {
        db.close();
      }

      const stats = service.getStats(archive);
      expect(stats.byWinner).toEqual({ p1: 1, p2: 1, draw: 1, unfinished: 4 });
      expect(stats.totalGames).toBe(7);
    });

    it('reports the same completion flags on list and detail without altering stored times', () => {
      const db = new Database(archive);
      try {
        db.exec(`
          ALTER TABLE games ADD COLUMN game_status TEXT;
          UPDATE games SET game_status = 'completed', completed_at = NULL WHERE game_id = 'game-002';
          UPDATE games SET game_status = 'active', completed_at = '2026-01-01' WHERE game_id = 'game-003';
        `);
      } finally {
        db.close();
      }
      const games = service.listGames(archive);
      for (const row of [
        { gameId: 'game-001', completed: true },
        { gameId: 'game-002', completed: true, completedAt: null },
        { gameId: 'game-003', completed: false, completedAt: '2026-01-01' },
      ]) {
        expect(games.find((g) => g.gameId === row.gameId)).toMatchObject(row);
        expect(service.getGame(archive, row.gameId)).toMatchObject(row);
      }
    });

    it('keeps aggregate statistics available for old tables with no completion fields', () => {
      const db = new Database(archive);
      try {
        db.exec('ALTER TABLE games DROP COLUMN completed_at');
      } finally {
        db.close();
      }
      expect(service.getStats(archive).byWinner).toEqual({ p1: 1, draw: 2 });
      expect(service.listGames(archive)).toHaveLength(3);
      expect(service.getGame(archive, 'game-003')).toMatchObject({
        completed: null,
        completedAt: null,
      });
      expect(service.getGame(archive, 'game-001')).toMatchObject({
        completed: true,
        completedAt: null,
      });
    });

    describe('coherent replay reads', () => {
      // Commit on a second connection between two real SELECTs. No sleeps,
      // writes through the read-only handle or assumptions about relative speed.
      function duringRead<T>(before: RegExp, update: string, read: () => T) {
        const writer = new Database(archive);
        try {
          writer.pragma('journal_mode = WAL');
          const reader = service['getDb'](archive);
          const prepare = reader.prepare.bind(reader);
          let committed = false;
          const spy = jest.spyOn(reader, 'prepare').mockImplementation((sql) => {
            if (!committed && before.test(sql)) {
              writer.exec(update);
              committed = true;
            }
            return prepare(sql);
          });
          try {
            const result = read();
            expect(committed).toBe(true);
            expect(reader.inTransaction).toBe(false);
            return result;
          } finally {
            spy.mockRestore();
          }
        } finally {
          writer.close();
        }
      }

      it('keeps the move list together with the summary while a game grows', () => {
        const db = new Database(archive);
        try {
          db.exec("UPDATE games SET total_moves=0, total_turns=0 WHERE game_id='game-003'");
        } finally {
          db.close();
        }
        const read = () => service.getGame(archive, 'game-003');
        const before = duringRead(
          /FROM game_moves/i,
          `BEGIN;
           UPDATE games SET total_moves=1, total_turns=1 WHERE game_id='game-003';
           INSERT INTO game_moves (game_id,move_number,turn_number,player,phase,move_type,move_json)
           VALUES ('game-003',0,1,1,'ring_placement','place_ring','{"type":"place_ring","player":1}');
           COMMIT;`,
          read
        );
        expect(before).toMatchObject({ totalMoves: 0, moves: [] });
        expect(read()).toMatchObject({ totalMoves: 1, moves: [{ moveNumber: 0 }] });
      });

      it('counts games and outcomes in the same snapshot when a recording arrives', () => {
        const read = () => service.getStats(archive);
        const before = duringRead(
          /GROUP BY num_players/i,
          `INSERT INTO games (game_id,board_type,num_players,winner,total_moves,created_at,completed_at)
           VALUES ('new','square8',2,2,0,'2026-01-01','2026-01-02')`,
          read
        );
        expect(before).toMatchObject({ totalGames: 3, byNumPlayers: { 2: 2, 3: 1 } });
        expect(before.byWinner).toEqual({ p1: 1, draw: 1, unfinished: 1 });
        expect(read()).toMatchObject({
          totalGames: 4,
          byNumPlayers: { 2: 3 },
          byWinner: { p2: 1 },
        });
      });

      it.each(['active', 'paused', 'abandoned', 'waiting'])(
        'keeps a listed seat out of the win totals while status is %s',
        (status) => {
          const db = new Database(archive);
          try {
            db.exec('ALTER TABLE games ADD COLUMN game_status TEXT');
            db.prepare("UPDATE games SET game_status = ? WHERE game_id = 'game-001'").run(status);
          } finally {
            db.close();
          }
          expect(service.listGames(archive, { hasWinner: true })).toMatchObject([
            { gameId: 'game-001', completed: false, winner: 1 },
          ]);
          expect(service.getStats(archive).byWinner).toEqual({ draw: 1, unfinished: 2 });
        }
      );

      it('does not treat an empty completion time as a win in a timestamp-only archive', () => {
        const db = new Database(archive);
        try {
          db.exec("UPDATE games SET completed_at = '' WHERE game_id = 'game-001'");
        } finally {
          db.close();
        }
        expect(service.getGame(archive, 'game-001')).toMatchObject({ completed: false, winner: 1 });
        expect(service.getStats(archive).byWinner).toEqual({ draw: 1, unfinished: 2 });
      });
    });

    describe('playback cache', () => {
      function copies(count: number) {
        return Array.from({ length: count }, (_, i) => {
          const copy = path.join(path.dirname(archive), `game-${i}.db`);
          fs.copyFileSync(archive, copy);
          return copy;
        });
      }

      it('bounds open playback readers and reopens evicted archives transparently', () => {
        const paths = copies(20);
        const games = service.listGames(archive);
        const oldest = service['dbCache'].get(archive)?.db;
        const readers = paths.map((file) => {
          expect(service.getStats(file).totalGames).toBe(3);
          return service['dbCache'].get(file)?.db;
        });
        expect(service['dbCache'].size).toBe(16);
        expect(readers.filter((reader) => reader?.open)).toHaveLength(16);
        expect(oldest?.open).toBe(false);
        expect(service.listGames(archive)).toEqual(games);
        expect(service['dbCache'].get(archive)?.db).not.toBe(oldest);
        expect(service['dbCache'].size).toBe(16);
        service.closeAll();
        expect(readers.some((reader) => reader?.open)).toBe(false);
        expect(service['dbCache'].size).toBe(0);
      });

      it('protects recently viewed recordings and ignores discovery for eviction order', () => {
        const files = copies(16);
        service.listGames(archive);
        for (const file of files.slice(0, 15)) service.listGames(file);
        const cache = service['dbCache'];
        const hot = cache.get(archive)?.db;
        const cold = cache.get(files[0])?.db;
        expect(service.getGame(archive, 'game-002')?.gameId).toBe('game-002');
        const order = [...cache.keys()];
        expect(service.listDatabases(root)).toHaveLength(17);
        expect([...cache.keys()]).toEqual(order);
        service.listGames(files[15]);
        expect(hot?.open).toBe(true);
        expect(cold?.open).toBe(false);
        expect(cache.size).toBe(16);
      });
    });

    describe('archive replacement', () => {
      function replace() {
        const next = path.join(root, 'replacement.db');
        fs.copyFileSync(testDbPath, next);
        const db = new Database(next);
        try {
          db.exec(
            "DELETE FROM games WHERE game_id = 'game-002'; UPDATE games SET game_id = 'new-game-003' WHERE game_id = 'game-003'"
          );
        } finally {
          db.close();
        }
        fs.renameSync(next, archive);
      }

      it('reports new counts on discovery without pinning the replacement', () => {
        service.listGames(archive);
        const first = service['dbCache'].get(archive)?.db;
        expect(service.listDatabases(root)[0].gameCount).toBe(3);
        replace();
        expect(service.listDatabases(root)[0].gameCount).toBe(2);
        expect(first?.open).toBe(false);
        expect(service['dbCache'].size).toBe(0);
      });

      it('stops returning stale recordings when another file takes over the path', () => {
        expect(service.getGame(archive, 'game-002')).not.toBeNull();
        const first = service['dbCache'].get(archive)?.db;
        replace();
        expect(service.getGame(archive, 'game-002')).toBeNull();
        expect(service.getGame(archive, 'new-game-003')?.gameId).toBe('new-game-003');
        expect(service.listGames(archive).map((row) => row.gameId)).toEqual([
          'new-game-003',
          'game-001',
        ]);
        expect(service.getStats(archive).totalGames).toBe(2);
        expect(first?.open).toBe(false);
      });

      it('evicts a removed archive on the next attempted read', () => {
        service.listGames(archive);
        const first = service['dbCache'].get(archive)?.db;
        fs.unlinkSync(archive);
        expect(() => service.listGames(archive)).toThrow('Database not found');
        expect(first?.open).toBe(false);
        expect(service['dbCache'].has(archive)).toBe(false);
      });

      it('keeps the reader for an in-place update', () => {
        service.listGames(archive);
        const first = service['dbCache'].get(archive)?.db;
        const writer = new Database(archive);
        try {
          writer.exec("DELETE FROM games WHERE game_id = 'game-002'");
        } finally {
          writer.close();
        }
        expect(service.listGames(archive)).toHaveLength(2);
        expect(service['dbCache'].get(archive)?.db).toBe(first);
        expect(first?.open).toBe(true);
      });
    });

    it('releases readers after a match, an empty result or a query error', () => {
      const prepare = jest.spyOn(Database.prototype, 'prepare');
      try {
        expect(service.listDatabases(root)).toEqual([
          expect.objectContaining({ path: archive, gameCount: 3 }),
        ]);
        const readers = new Set(prepare.mock.contexts);
        expect(readers.size).toBeGreaterThanOrEqual(3);
        expect([...readers].filter((reader) => reader.open).map((reader) => reader.name)).toEqual(
          []
        );
        expect(service['dbCache'].size).toBe(0);
      } finally {
        prepare.mockRestore();
      }
    });

    it('leaves a reader already used by the player open across repeated scans', () => {
      const games = service.listGames(archive);
      const cached = service['dbCache'].get(archive)?.db;
      expect(cached?.open).toBe(true);
      expect(service.listDatabases(root)).toHaveLength(1);
      expect(service.listDatabases(root)).toHaveLength(1);
      expect(cached?.open).toBe(true);
      expect(service.listGames(archive)).toEqual(games);
      expect(service['dbCache'].get(archive)?.db).toBe(cached);
      expect(service['dbCache'].size).toBe(1);
    });
  });

  describe('listGames', () => {
    it('lists all games from the database', () => {
      const games = service.listGames(testDbPath);

      expect(games).toHaveLength(3);
      expect(games.map((g) => g.gameId).sort()).toEqual(['game-001', 'game-002', 'game-003']);
    });

    it('filters by board type', () => {
      const games = service.listGames(testDbPath, { boardType: 'square8' });

      expect(games).toHaveLength(2);
      games.forEach((g) => expect(g.boardType).toBe('square8'));
    });

    it('filters by numPlayers', () => {
      const games = service.listGames(testDbPath, { numPlayers: 3 });

      expect(games).toHaveLength(1);
      expect(games[0].numPlayers).toBe(3);
    });

    it('filters by source', () => {
      const games = service.listGames(testDbPath, { source: 'cmaes' });

      expect(games).toHaveLength(1);
      expect(games[0].source).toBe('cmaes');
    });

    it('filters by hasWinner = true', () => {
      const games = service.listGames(testDbPath, { hasWinner: true });

      expect(games).toHaveLength(1);
      expect(games[0].winner).toBe(1);
    });

    it('filters by hasWinner = false', () => {
      const games = service.listGames(testDbPath, { hasWinner: false });

      expect(games).toHaveLength(2);
      games.forEach((g) => expect(g.winner).toBeNull());
    });

    it('respects limit option', () => {
      const games = service.listGames(testDbPath, { limit: 2 });

      expect(games).toHaveLength(2);
    });

    it('respects offset option', () => {
      const allGames = service.listGames(testDbPath);
      const offsetGames = service.listGames(testDbPath, { offset: 1, limit: 10 });

      expect(offsetGames).toHaveLength(allGames.length - 1);
    });

    it('keeps pages stable for equal creation times when a timestamp index is added', () => {
      const dir = fs.mkdtempSync(path.join(tmpdir(), 'selfplay-pages-'));
      const archive = path.join(dir, 'games.db');
      try {
        fs.copyFileSync(testDbPath, archive);
        const db = new Database(archive);
        try {
          const insert = db.prepare(`
            INSERT INTO games (game_id, board_type, num_players, created_at)
            SELECT ?, board_type, num_players, created_at FROM games WHERE game_id = 'game-001'
          `);
          for (const id of ['game-005', 'game-007', 'game-004', 'game-006']) insert.run(id);
          const pages = () =>
            [0, 3, 6].map((offset) =>
              service.listGames(archive, { limit: 3, offset }).map((row) => row.gameId)
            );
          const before = pages();
          service.closeAll();
          db.exec('CREATE INDEX game_time ON games(created_at)');
          const after = pages();
          expect(after).toEqual(before);
          expect(before).toEqual([
            ['game-007', 'game-006', 'game-005'],
            ['game-004', 'game-003', 'game-002'],
            ['game-001'],
          ]);
        } finally {
          db.close();
        }
      } finally {
        service.closeAll();
        fs.rmSync(dir, { recursive: true, force: true });
      }
    });

    it('returns the remaining games for an offset without a limit', () => {
      const all = service.listGames(testDbPath);
      expect(service.listGames(testDbPath, { offset: 2 })).toEqual(all.slice(2));
    });

    it('combines multiple filters', () => {
      const games = service.listGames(testDbPath, {
        boardType: 'square8',
        hasWinner: true,
      });

      expect(games).toHaveLength(1);
      expect(games[0].gameId).toBe('game-001');
    });
  });

  describe('getGame', () => {
    it('returns full game details', () => {
      const game = service.getGame(testDbPath, 'game-001');

      expect(game).toMatchObject({
        gameId: 'game-001',
        boardType: 'square8',
        numPlayers: 2,
        winner: 1,
        totalMoves: 50,
        totalTurns: 25,
        terminationReason: 'ring_elimination',
      });
    });

    it('includes initial state', () => {
      const game = service.getGame(testDbPath, 'game-001');

      expect(game?.initialState).toMatchObject({ boardType: 'square8' });
    });

    it('includes parsed moves', () => {
      const game = service.getGame(testDbPath, 'game-001');

      expect(game?.moves).toHaveLength(2);
      expect(game?.moves[0]).toMatchObject({
        moveNumber: 1,
        player: 1,
        phase: 'placement',
        moveType: 'PLACE_RING',
        move: { type: 'PLACE_RING', position: 'a1' },
      });
    });

    it('includes player data', () => {
      const game = service.getGame(testDbPath, 'game-001');

      expect(game?.players).toHaveLength(2);
      expect(game?.players[0]).toMatchObject({
        playerNumber: 1,
        playerType: 'ai',
        aiType: 'mcts',
        aiDifficulty: 5,
        finalEliminatedRings: 3,
        finalTerritorySpaces: 10,
      });
    });

    it('returns null for non-existent game', () => {
      const game = service.getGame(testDbPath, 'non-existent');

      expect(game).toBeNull();
    });
  });

  describe('getStateAtMove', () => {
    it('rejects an exact stale snapshot or an earlier snapshot with missing moves', () => {
      expect(service.getStateAtMove(testDbPath, 'game-001', 25)).toBeNull();
      expect(service.getStateAtMove(testDbPath, 'game-001', 30)).toBeNull();
    });

    it('rejects an incomplete initial state even when move zero is requested', () => {
      expect(service.getStateAtMove(testDbPath, 'game-001', 0)).toBeNull();
    });

    it('returns null for move without snapshot or initial state', () => {
      // game-002 has no initial state or snapshots
      const state = service.getStateAtMove(testDbPath, 'game-002', 50);

      expect(state).toBeNull();
    });
  });

  describe('getStats', () => {
    it('returns aggregate statistics', () => {
      const stats = service.getStats(testDbPath);

      expect(stats.totalGames).toBe(3);
      expect(stats.byBoardType['square8']).toBe(2);
      expect(stats.byBoardType['hexagonal']).toBe(1);
      expect(stats.byNumPlayers[2]).toBe(2);
      expect(stats.byNumPlayers[3]).toBe(1);
      expect(stats.byWinner['p1']).toBe(1);
      expect(stats.byWinner['draw']).toBe(1);
      expect(stats.byWinner['unfinished']).toBe(1);
      expect(service.getGame(testDbPath, 'game-002')?.completed).toBe(true);
      expect(service.getGame(testDbPath, 'game-003')?.completed).toBe(false);
      expect(Object.values(stats.byWinner).reduce((total, count) => total + count, 0)).toBe(
        stats.totalGames
      );
      expect(typeof stats.avgMoves).toBe('number');
    });
  });

  describe('closeAll', () => {
    it('closes all cached database connections', () => {
      // Access the database to cache a connection
      service.listGames(testDbPath);

      // Close all connections
      service.closeAll();

      // Accessing again should work (re-opens connection)
      const games = service.listGames(testDbPath);
      expect(games).toHaveLength(3);
    });
  });

  describe('error handling', () => {
    it('throws when database does not exist', () => {
      expect(() => {
        service.listGames('/non/existent/path.db');
      }).toThrow('Database not found');
    });
  });

  describe('getSelfPlayGameService singleton', () => {
    it('returns a singleton instance', () => {
      const instance1 = getSelfPlayGameService();
      const instance2 = getSelfPlayGameService();

      expect(instance1).toBe(instance2);
    });
  });
});

describe('strict self-play import and fixture curation', () => {
  const { detail, final } = selfPlayFixture();
  it.each([
    [2, 'elimination', 'ring_elimination'],
    [2, 'status:completed:elimination', 'ring_elimination'],
    [2, 'status:completed:ring_elimination', 'ring_elimination'],
    [3, 'lps', 'last_player_standing'],
    [3, 'status:completed:lps', 'last_player_standing'],
    [4, 'status:completed:territory', 'territory_control'],
  ] as const)(
    'verifies a %ip replay labeled %s without rewriting its source',
    (n, label, outcome) => {
      const { detail } = selfPlayFixture(n);
      const source = { ...detail, completed: true, terminationReason: label };
      const service = new SelfPlayGameService();
      jest.spyOn(service, 'getGame').mockReturnValue(source);
      const state = service.getStateAtMove('test', source.gameId, source.totalMoves);
      const record = verifiedSelfPlayRecord(source, state);
      expect(record.outcome).toBe(outcome);
      expect(record.winner).toBe(source.winner);
      expect(record.metadata.eligibleForTraining).toBe(false);
      expect(source.terminationReason).toBe(label);
    }
  );

  it('refuses a detail from a different recording without rereading the file', () => {
    const service = new SelfPlayGameService();
    expect(service.getStateAtMove('synthetic.db', 'different', 0, detail)).toBeNull();
  });

  it('cannot curate an explicitly unfinished game even with a last-move timestamp', () => {
    expect(() => verifiedSelfPlayRecord({ ...detail, completed: false }, final)).toThrow(
      'terminal result'
    );
  });

  it.each([
    null,
    'unknown',
    'last_player_standing',
    'max_moves_reached',
    'timeout',
    'lps',
    'status:completed:lps',
    'status:completed:territory',
    'status:completed:timeout',
    'status:active:elimination',
    'status:completed:elimination:extra',
    'status:completed:stalemate',
  ])('refuses an unsupported or inconsistent reason %s', (terminationReason) => {
    expect(() => verifiedSelfPlayRecord({ ...detail, terminationReason }, final)).toThrow(
      'termination reason'
    );
  });

  it('rejects invalid source scores and mismatched winners', () => {
    const players = detail.players.map((p) => ({ ...p, finalEliminatedRings: 99 }));
    expect(() => verifiedSelfPlayRecord({ ...detail, players }, final)).toThrow('score');
    expect(() => verifiedSelfPlayRecord({ ...detail, winner: 2 }, final)).toThrow(
      'terminal result'
    );
    expect(() => verifiedSelfPlayRecord({ ...detail, players: [] }, final)).toThrow('player list');
  });
  it('derives missing scores from the replay and preserves nonzero remaining rings', () => {
    const players = detail.players.map((p) => ({
      ...p,
      finalEliminatedRings: null,
      finalTerritorySpaces: null,
    }));
    const record = verifiedSelfPlayRecord({ ...detail, players }, final);
    expect(record.finalScore.ringsRemaining).toEqual({ 1: 0, 2: 4 });
    expect(record.finalScore.ringsEliminated).toEqual({ 1: 20, 2: 12 });
    expect(record.metadata.eligibleForTraining).toBe(false);
    expect(record.moves[0].placementCount).toBe(1);
    expect(record.rngSeed).toBe(2000);
  });
  it('rejects mismatched board, player count and record length even with a valid prefix', () => {
    const service = new SelfPlayGameService();
    const get = jest.spyOn(service, 'getGame');
    for (const mismatched of [
      { boardType: 'square8' },
      { numPlayers: 3 },
      { totalMoves: detail.totalMoves - 1 },
    ]) {
      get.mockReturnValue({ ...detail, ...mismatched });
      expect(service.getStateAtMove('test', detail.gameId, detail.totalMoves)).toBeNull();
    }
  });
  it('replays an active midgame suffix but rejects a false terminal result', () => {
    const service = new SelfPlayGameService();
    const read = jest.spyOn(service, 'getGame').mockReturnValue(detail);
    const start = service.getStateAtMove('test', detail.gameId, 1);
    if (!start) throw new Error('Missing fixture start');
    const row = detail.moves[1];
    const suffix = {
      ...detail,
      initialState: serializeGameState(start),
      moves: [{ ...row, moveNumber: 1, move: { ...(row.move as object), moveNumber: 1 } }],
      totalMoves: 1,
      winner: null,
      completed: false,
    };
    read.mockReturnValue(suffix);
    const end = service.getStateAtMove('test', detail.gameId, 1);
    expect(end?.gameStatus).toBe('active');
    expect(end?.moveHistory).toHaveLength(1);
    read.mockReturnValue({ ...suffix, completed: true, completedAt: null });
    expect(service.getStateAtMove('test', detail.gameId, 1)).toBeNull();
    read.mockReturnValue({ ...suffix, winner: 1 });
    expect(service.getStateAtMove('test', detail.gameId, 1)).toBeNull();
  });

  it.each([2, 3, 4])('round trips a real %ip trajectory through the self-play reader', (n) => {
    const { detail } = selfPlayFixture(n);
    const service = new SelfPlayGameService();
    jest.spyOn(service, 'getGame').mockReturnValue(detail);
    const state = service.getStateAtMove('test', detail.gameId, detail.totalMoves);
    expect(state?.gameStatus).toBe('completed');
    if (detail.terminationReason === 'territory_control') detail.terminationReason = 'territory';
    const record = verifiedSelfPlayRecord(detail, state);
    expect(record.winner).toBe(detail.winner);
    if (n === 4) expect(record.outcome).toBe('territory_control');
    detail.moves[0].move = { ...(detail.moves[0].move as object), moveNumber: 2 };
    expect(service.getStateAtMove('test', detail.gameId, 1)).toBeNull();
  });
});
