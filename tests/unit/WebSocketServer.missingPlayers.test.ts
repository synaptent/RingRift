/**
 * Who wins when players lose their connection for good (RR-CANON-R185). The
 * server, sessions, rules, clocks and save code are real; the network and the
 * database are simulated.
 *
 * In jsdom every timer that fires under advanceTimersByTimeAsync costs a real
 * setTimeout, and these games fire thousands.
 *
 * @jest-environment node
 */
import type { Move as Row } from '@prisma/client';
import { config } from '../../src/server/config';
import { getDatabaseClient } from '../../src/server/database/connection';
import { GameSession } from '../../src/server/game/GameSession';
import { WebSocketInteractionHandler } from '../../src/server/game/WebSocketInteractionHandler';
import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { rememberDeletedUser } from '../../src/server/utils/deletedUsers';
import { WebSocketServer } from '../../src/server/websocket/server';
import { departureRulesForNewGame } from '../../src/shared/engine/departures';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));
jest.mock('../../src/server/services/RematchService', () => ({
  getRematchService: () => ({ getPendingRequest: jest.fn() }),
}));
// Clocks normally stand still under Jest.
jest.mock('../../src/server/game/managers/ClockManager', () => {
  const actual = jest.requireActual('../../src/server/game/managers/ClockManager');
  return {
    ...actual,
    ClockManager: class extends actual.ClockManager {
      constructor(options: object) {
        super({ ...options, disableTimers: false });
      }
    },
  };
});
// Taking the game lock over the network takes a moment, during which more
// players can drop out.
jest.mock('../../src/server/cache/redis', () => ({
  ...jest.requireActual('../../src/server/cache/redis'),
  getCacheService: () => ({
    acquireLock: () => new Promise((done) => setTimeout(() => done(true), 3)),
    releaseLock: async () => true,
    extendLock: async () => true,
    get: async () => null,
    set: async () => true,
    del: async () => true,
  }),
}));
jest.mock('../../src/server/services/MetricsService', () => {
  const metrics = new Proxy({} as Record<string, unknown>, {
    get: (known, name: string) => (known[name] ??= jest.fn()),
  });
  return { __esModule: true, getMetricsService: () => metrics };
});
jest.mock('socket.io', () => ({
  Server: class {
    use = jest.fn();
    on = jest.fn();
    emit = jest.fn();
    close = jest.fn(async (done: () => void) => done());
    sockets = { adapter: { rooms: new Map() }, sockets: new Map() };
    to = (room: string) => ({
      emit: (event: string, payload: unknown) => {
        for (const id of this.sockets.adapter.rooms.get(room) ?? [])
          this.sockets.sockets.get(id)?.emit(event, payload);
      },
    });
  },
}));
jest.mock('../../src/server/services/PythonRulesClient', () => ({
  PythonRulesClient: jest.fn().mockImplementation(() => ({
    evaluateMove: jest.fn(),
    healthCheck: jest.fn(),
  })),
}));

jest.mock('../../src/server/game/ai/AIEngine', () => ({
  globalAIEngine: {
    clearGame: jest.fn(),
    createAI: jest.fn(),
    createAIFromProfile: jest.fn(),
    getAIConfig: jest.fn(),
    getAIMove: jest.fn(),
    chooseLocalMoveFromCandidates: jest.fn(),
    getLocalFallbackMove: jest.fn(),
    getDiagnostics: jest.fn(() => ({
      serviceFailureCount: 0,
      localFallbackCount: 0,
    })),
  },
}));

jest.mock('../../src/server/services/AIUserService', () => ({
  getOrCreateAIUser: jest.fn(() => Promise.resolve({ id: 'ai-user-id' })),
}));

const GRACE = config.server.wsReconnectionTimeoutMs;
const CLOCK = 600_000;
const GAME = 'missing-players';

type Outcome = {
  status: string;
  winner: number | null;
  savedWinner: string | null;
  reason: string | null;
};

/** One saved game in memory. The server can be restarted on it. */
function setUp(options: { seats: number; ai?: number; rated?: boolean; oldRules?: boolean }) {
  const { seats, ai = 0, rated = false, oldRules = false } = options;
  const people = seats - ai;
  const users = [1, 2, 3, 4].map((n) => ({ id: `user-${n}`, username: `P${n}`, rating: 1500 }));
  const rows: Row[] = [];
  const saved: Record<string, any> = {
    id: GAME,
    boardType: 'square8',
    status: 'active',
    maxPlayers: seats,
    isRated: rated,
    allowSpectators: true,
    timeControl: { type: 'rapid', initialTime: CLOCK / 1000, increment: 0 },
    gameState: JSON.stringify({
      rulesOptions: oldRules ? {} : departureRulesForNewGame(seats),
      ...(ai && {
        aiOpponents: { count: ai, difficulty: Array(ai).fill(4), mode: 'service' },
      }),
    }),
    winnerId: null,
    createdAt: new Date(0),
    startedAt: new Date(),
    updatedAt: new Date(),
    rngSeed: 1234,
    ratingJob: null,
    moves: rows,
  };
  for (const n of [1, 2, 3, 4]) {
    const user = n <= people ? users[n - 1] : null;
    saved[`player${n}Id`] = user?.id ?? null;
    saved[`player${n}`] = user;
  }
  const ratingChanges: string[] = [];
  const tx = {
    user: {
      findMany: async ({ where }: any = {}) =>
        users
          .filter((u) => !where?.id?.in || where.id.in.includes(u.id))
          .map((u) => ({ ...u, gamesPlayed: 30 })),
      findUnique: async ({ where }: any) => users.find((u) => u.id === where.id) ?? null,
      update: async ({ where }: any) => ratingChanges.push(where.id),
    },
    ratingHistory: {
      count: async () => ratingChanges.length,
      create: async () => ({}),
    },
    gameRatingJob: {
      deleteMany: async () => {
        const count = saved.ratingJob ? 1 : 0;
        saved.ratingJob = null;
        return { count };
      },
    },
    chatMessage: { findMany: async () => [] },
    game: {
      findUniqueOrThrow: async () => saved,
      findUnique: async () => saved,
      findMany: async ({ where }: any) =>
        saved.status === where.status && saved.updatedAt >= where.updatedAt.gte ? [saved] : [],
      update: async ({ data }: any) => {
        const { ratingJob, winner, ...rest } = data;
        return Object.assign(
          saved,
          { updatedAt: new Date() },
          rest,
          winner && { winnerId: winner.connect.id },
          ratingJob && { ratingJob: { gameId: GAME } }
        );
      },
    },
    move: {
      findFirst: async () => rows[rows.length - 1] ?? null,
      findMany: async () => rows,
      createMany: async ({ data }: { data: Row[] }) => {
        for (const row of data) rows.push({ ...row, id: `row-${row.moveNumber}` });
        return { count: data.length };
      },
    },
    $queryRaw: async () => [],
  };
  (getDatabaseClient as jest.Mock).mockReturnValue({
    ...tx,
    $transaction: (run: (arg: typeof tx) => unknown) => run(tx),
  });
  jest.spyOn(GameSession.prototype, 'maybePerformAITurn').mockResolvedValue(undefined);

  const servers: any[] = [];
  let server: any;
  let sockets = 0;
  const start = () => {
    server = new WebSocketServer({} as never);
    server.io.sockets.adapter.rooms.set(GAME, new Set());
    servers.push(server);
  };
  start();
  const wait = (ms: number) => jest.advanceTimersByTimeAsync(ms);
  const present = new Map<number, any>();
  let asked = false;
  const arrive = (n: number) => {
    const { io } = server;
    const room: Set<string> = io.sockets.adapter.rooms.get(GAME);
    const id = `socket-${++sockets}`;
    const peer: any = {
      id,
      userId: `user-${n}`,
      username: `P${n}`,
      emit: jest.fn(),
      join: async () => room.add(id),
      leave: async () => room.delete(id),
      to: (name: string) => ({
        emit: (event: string, payload: unknown) => {
          for (const other of io.sockets.adapter.rooms.get(name) ?? [])
            if (other !== id) io.sockets.sockets.get(other)?.emit(event, payload);
        },
      }),
    };
    io.sockets.sockets.set(id, peer);
    return { peer, joining: server.handleJoinGame(peer, GAME) as Promise<void> };
  };
  const join = async (n: number) => {
    const { peer, joining } = arrive(n);
    await wait(50);
    // While a question is open, a join shows the board first and finishes later.
    if (!asked) await joining;
    present.set(n, peer);
    return peer;
  };
  return {
    saved,
    rows,
    ratingChanges,
    wait,
    join,
    joinAll: async () => {
      for (let n = 1; n <= people; n++) await join(n);
    },
    /** Ask for the game without waiting for an answer: it may be busy. */
    knock: (n: number) => {
      const { peer, joining } = arrive(n);
      present.set(n, peer);
      const visit = { peer, answer: 'none yet' };
      joining.then(
        () => (visit.answer = 'let in'),
        (error: Error) => (visit.answer = error.message)
      );
      return visit;
    },
    drop: (n: number, peer = present.get(n)) => {
      if (present.get(n) === peer) present.delete(n);
      Object.assign(peer, { connected: false, disconnected: true });
      server.io.sockets.adapter.rooms.get(GAME).delete(peer.id);
      server.io.sockets.sockets.delete(peer.id);
      server.handleDisconnect(peer);
    },
    /** Leave the game's page without closing the connection. */
    leave: async (n: number) => {
      const peer = present.get(n);
      present.delete(n);
      await server.leaveGame(peer, GAME);
    },
    /** Notices of a missing player that this browser received. */
    notices: (peer: any): string[] =>
      peer.emit.mock.calls
        .filter(([event]: [string]) => event === 'player_disconnected')
        .map(([, payload]: [string, any]) => payload.data.player.id),
    /** This player has to answer a question in the middle of a turn. */
    ask: async (n: number) => {
      const manager = server.sessionManager;
      const questions = manager.getSession(GAME).getInteractionHandler();
      void manager.withGameLock(GAME, () =>
        questions
          .requestChoice({
            id: 'question',
            gameId: GAME,
            playerNumber: n,
            type: 'ring_elimination',
            prompt: 'Which stack?',
            timeoutMs: GRACE * 4,
            options: [
              { stackPosition: { x: 0, y: 0 }, capHeight: 1, totalHeight: 1, moveId: 'move' },
            ],
          })
          .catch(() => undefined)
      );
      await wait(50);
      expect(questions.getPendingCount()).toBe(1);
      asked = true;
      return () => {
        asked = false;
        questions.cancelAllChoicesForPlayer(n);
      };
    },
    isLeaving: (n: number) => server.sessionManager.getSession(GAME).isLeaving(n) as boolean,
    /** Leaving has to wait: another player is in the middle of a turn. */
    midTurn: () => {
      const session = server.sessionManager.getSession(GAME);
      jest.spyOn(session.gameEngine, 'betweenTurns').mockReturnValue(false);
      jest.spyOn(GamePersistenceService, 'saveInternalState').mockResolvedValue(undefined as never);
    },
    /** Keep the game lock busy, as a long computer turn does. */
    busy: (ms: number) =>
      void server.sessionManager.withGameLock(
        GAME,
        () => new Promise<void>((done) => setTimeout(done, ms))
      ),
    restart: async (how: 'cleanly' | 'after a crash') => {
      if (how === 'cleanly') {
        const stopping = server.shutdown();
        await wait(100);
        await stopping;
      } else {
        // The process is gone: none of its timers may act any more. Clearing
        // them also sets the clock back to the start of the test.
        const now = Date.now();
        jest.clearAllTimers();
        jest.setSystemTime(now);
      }
      present.clear();
      start();
      server.scheduleUnfinishedGames();
    },
    failToLoad: (times: number) => {
      const load = server.sessionManager.getOrCreateSession.bind(server.sessionManager);
      let left = times;
      jest
        .spyOn(server.sessionManager, 'getOrCreateSession')
        .mockImplementation((id) =>
          left-- > 0 ? Promise.reject(new Error('Database is starting')) : load(id)
        );
    },
    isLoaded: () => server.sessionManager.hasSession(GAME) as boolean,
    departures: () =>
      rows.map((row) => `${row.playerId} ${(row.moveData as any)?.type ?? row.moveType}`),
    outcome: (): Outcome => {
      const session = server.sessionManager.getSession(GAME);
      return {
        status: saved.status,
        winner: session?.getGameState().winner ?? null,
        savedWinner: saved.winnerId,
        reason: JSON.parse(saved.gameState).result?.reason ?? null,
      };
    },
    close: () => {
      for (const s of servers) s.sessionManager.getSession(GAME)?.terminate();
    },
  };
}

const OPEN = { status: 'active', winner: null, savedWinner: null, reason: null };

describe('players who lose their connection for good', () => {
  let t: ReturnType<typeof setUp>;
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    t.close();
    jest.clearAllTimers();
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  describe('while an opponent is connected', () => {
    it.each([false, true])('two players: the one who stays wins (rated: %s)', async (rated) => {
      t = setUp({ seats: 2, rated });
      await t.joinAll();
      t.drop(1);
      await t.wait(GRACE - 100);
      expect(t.outcome()).toEqual(OPEN);
      await t.wait(200);
      expect(t.outcome()).toEqual({
        status: 'completed',
        winner: 2,
        savedWinner: 'user-2',
        reason: 'abandonment',
      });
      expect(t.ratingChanges).toEqual(rated ? ['user-1', 'user-2'] : []);
    });

    it.each([
      [3, false],
      [3, true],
      [4, false],
      [4, true],
    ])('%i players: the others play on (rated: %s)', async (seats, rated) => {
      t = setUp({ seats, rated });
      await t.joinAll();
      t.drop(1);
      await t.wait(GRACE + 100);
      expect(t.outcome()).toEqual(OPEN);
      expect(t.departures()).toEqual(['user-1 resign']);
      expect(t.ratingChanges).toEqual([]);
    });

    it('with a computer: the other person and the computer play on', async () => {
      t = setUp({ seats: 3, ai: 1 });
      await t.joinAll();
      t.drop(1);
      await t.wait(GRACE + 100);
      expect(t.outcome()).toEqual(OPEN);
      expect(t.departures()).toEqual(['user-1 resign']);
    });

    it('an unrated game of three from before others could play on keeps its ending', async () => {
      t = setUp({ seats: 3, oldRules: true });
      await t.joinAll();
      t.drop(1);
      await t.wait(GRACE + 100);
      expect(t.outcome()).toEqual({ ...OPEN, status: 'completed', reason: 'abandonment' });
    });
  });

  describe('while the game is too busy to let anyone in', () => {
    const LOST = {
      status: 'completed',
      winner: 2,
      savedWinner: 'user-2',
      reason: 'abandonment',
    };
    let other: any;
    beforeEach(async () => {
      t = setUp({ seats: 2, rated: true });
      await t.join(1);
      other = await t.join(2);
      t.drop(1);
      await t.wait(GRACE - 10_000);
    });

    // A request waits for two minutes: the player's until 10 seconds before the
    // end of the server's own first wait, which began when their time was up.
    it.each([
      ['just after refusing them', 125_000],
      ['during the second wait', 140_000],
    ])('a player who came back in time does not lose (free %s)', async (_name, busy) => {
      t.busy(busy);
      const visit = t.knock(1);
      await t.wait(busy + 1000);
      expect(visit.answer).toBe('Game is busy, please try again');
      expect(t.outcome()).toEqual(OPEN);
      // Nor while their page is still open and offers to try again.
      await t.wait(GRACE * 2);
      expect(t.outcome()).toEqual(OPEN);

      await t.join(1);
      expect(other.emit).toHaveBeenCalledWith('player_reconnected', expect.anything());
      await t.wait(GRACE + 1000);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('a request that waits behind the end of their time still lets them in', async () => {
      const cancel = jest.spyOn(WebSocketInteractionHandler.prototype, 'cancelAllChoicesForPlayer');
      t.busy(20_000);
      t.knock(1);
      await t.wait(12_000);
      // The page closes the old connection when it tries again.
      t.drop(1);
      const again = t.knock(1);
      await t.wait(10_000);
      expect(t.outcome()).toEqual(OPEN);
      expect(again.answer).toBe('let in');
      expect(cancel).not.toHaveBeenCalled();
      // That ended the new window too.
      await t.wait(GRACE + 1000);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('a player who was refused and then goes away loses once', async () => {
      const abandon = jest.spyOn(GameSession.prototype, 'handleAbandonmentForDisconnectedPlayer');
      t.busy(125_000);
      t.knock(1);
      await t.wait(127_000);
      expect(t.outcome()).toEqual(OPEN);
      t.drop(1);
      await t.wait(GRACE + 1000);
      expect(t.outcome()).toEqual(LOST);
      await t.wait(GRACE * 2);
      expect(abandon).toHaveBeenCalledTimes(1);
      expect(t.ratingChanges).toEqual(['user-1', 'user-2']);
    });

    it('with two connections, only the end of both counts as going away', async () => {
      t.busy(125_000);
      const first = t.knock(1);
      await t.wait(1000);
      const second = t.knock(1);
      await t.wait(126_000);
      expect(second.answer).toBe('Game is busy, please try again');
      expect(t.outcome()).toEqual(OPEN);
      t.drop(1, first.peer);
      await t.wait(GRACE + 1000);
      expect(t.outcome()).toEqual(OPEN);
      t.drop(1, second.peer);
      await t.wait(GRACE + 1000);
      expect(t.outcome()).toEqual(LOST);
    });

    it('a waiting request from somebody else does not protect them', async () => {
      t.busy(20_000);
      t.knock(2);
      await t.wait(21_000);
      expect(t.outcome()).toEqual(LOST);
    });

    it('a player who came back in time but went away again loses', async () => {
      t.busy(20_000);
      t.knock(1);
      await t.wait(1000);
      t.drop(1);
      await t.wait(20_000);
      expect(t.outcome()).toEqual(LOST);
    });

    it('a player who comes back too late loses', async () => {
      t.busy(20_000);
      await t.wait(11_000);
      t.knock(1);
      await t.wait(10_000);
      expect(t.outcome()).toEqual(LOST);
    });

    it('a player who never comes back loses, also after a second wait', async () => {
      t.busy(140_000);
      await t.wait(141_000);
      expect(t.outcome()).toEqual(LOST);
    });
  });

  describe('while nobody is connected', () => {
    const tables = [
      ['2 players, unrated', { seats: 2 }, 2],
      ['2 players, rated', { seats: 2, rated: true }, 2],
      ['3 players, unrated', { seats: 3 }, 3],
      ['3 players, rated', { seats: 3, rated: true }, 3],
      ['4 players, unrated', { seats: 4 }, 4],
      ['4 players, rated', { seats: 4, rated: true }, 4],
      ['2 people and a computer', { seats: 3, ai: 1 }, 3],
      ['1 person and a computer', { seats: 2, ai: 1 }, 2],
    ] as const;

    // In every table each absent player in turn runs out of time, so the last seat wins.
    describe.each(tables)('%s', (_name, options, lastSeat) => {
      const people = options.seats - ('ai' in options ? options.ai : 0);
      it.each([0, 1, 5, 5000])('dropping %i ms apart leaves it to the clock', async (gap) => {
        t = setUp(options);
        await t.joinAll();
        for (let n = 1; n <= people; n++) {
          t.drop(n);
          await t.wait(gap);
        }
        // Everybody's time to return has passed, and nobody has won for dropping last.
        await t.wait(GRACE + 1000);
        expect(t.outcome()).toEqual(OPEN);
        expect(t.departures()).toEqual([]);

        await t.wait(CLOCK * people + 1000);
        const human = lastSeat <= people;
        expect(t.outcome()).toMatchObject({
          status: 'completed',
          winner: lastSeat,
          savedWinner: human ? `user-${lastSeat}` : null,
        });
        const rated = 'rated' in options;
        const everyone = Array.from({ length: people }, (_, i) => `user-${i + 1}`);
        // Once each, also long after the end.
        await t.wait(CLOCK);
        expect(t.ratingChanges).toEqual(rated ? everyone : []);
        if (options.seats > 2)
          expect(t.departures()).toEqual(
            everyone.filter((id) => id !== `user-${lastSeat}`).map((id) => `${id} timeout`)
          );
        else expect(t.outcome().reason).toBe('timeout');
      });
    });

    it('a busy game makes no difference', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      t.drop(1);
      await t.wait(1000);
      t.drop(2);
      await t.wait(GRACE - 2000);
      t.busy(3000);
      await t.wait(5000);
      expect(t.outcome()).toEqual(OPEN);
    });
  });

  describe('when one player returns', () => {
    it.each([
      ['within their own time', 5000, GRACE - 1000],
      ['5 seconds before the other runs out of time', 0, GRACE - 5000],
      ['just before the other runs out of time', 0, GRACE - 100],
      ['before the other, who dropped later, runs out of time', -5000, GRACE + 1000],
      ['after everybody ran out of time to return', 0, GRACE + 5000],
    ])('%s, the missing player gets a full new chance', async (_name, gap, away) => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      t.drop(gap < 0 ? 2 : 1);
      await t.wait(Math.abs(gap));
      t.drop(gap < 0 ? 1 : 2);
      await t.wait(away - Math.max(0, -gap));
      const back = await t.join(2);
      // Being first back does not win at once, and the page shows who is missing.
      expect(t.outcome()).toEqual(OPEN);
      expect(t.notices(back)).toEqual(['user-1']);
      await t.wait(GRACE - 1000);
      expect(t.outcome()).toEqual(OPEN);
      await t.wait(2000);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'abandonment' });
      expect(t.ratingChanges).toEqual(['user-1', 'user-2']);
    });

    it('a third player who comes and goes gives the missing one no extra time', async () => {
      t = setUp({ seats: 3 });
      await t.joinAll();
      t.drop(1);
      await t.wait(10_000);
      t.drop(3);
      await t.wait(10_000);
      // Player 2 has been waiting all along.
      const back = await t.join(3);
      expect(t.notices(back)).toEqual(['user-1']);
      await t.wait(GRACE - 20_000);
      expect(t.departures()).toEqual(['user-1 resign']);
    });

    it('a player who deletes the account goes by "Deleted Player" at once', async () => {
      t = setUp({ seats: 3 });
      await t.joinAll();
      t.drop(3);
      const watching = await t.join(2);
      watching.emit.mockClear();
      rememberDeletedUser('user-1');
      t.drop(1);
      // Both the notice to those who are there and what a returning player receives.
      const back = await t.join(3);
      const received = [watching, back].map((peer) => JSON.stringify(peer.emit.mock.calls));
      for (const text of received) {
        expect(text).toContain('{"id":"user-1","username":"Deleted Player"');
        expect(text).not.toContain('"username":"P1"');
      }
      expect(t.notices(back)).toEqual(['user-1']);
      expect(received[1]).toContain('"username":"P2"');
    });

    it('joining again without having been away gives no extra time', async () => {
      t = setUp({ seats: 2 });
      await t.joinAll();
      t.drop(1);
      await t.wait(GRACE - 5000);
      await t.join(2);
      await t.wait(5000);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'abandonment' });
    });

    it.each([
      ['their own question', 2],
      ["the missing player's question", 1],
    ])('returning to %s gives the missing player a full new chance', async (_name, asked) => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      const settle = await t.ask(asked);
      t.drop(1);
      await t.wait(10_000);
      t.drop(2);
      // Player 1 ran out of time 5 seconds ago, but the open turn holds that up.
      await t.wait(GRACE - 5000);
      const back = await t.join(2);
      expect(t.notices(back)).toEqual(['user-1']);
      settle();
      await t.wait(GRACE - 1000);
      expect(t.outcome()).toEqual(OPEN);
      await t.wait(2000);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'abandonment' });
    });

    it('a player who has already left is not waited for', async () => {
      t = setUp({ seats: 3 });
      await t.joinAll();
      t.midTurn();
      t.drop(2);
      await t.wait(100);
      t.drop(3);
      await t.wait(GRACE + 100);
      expect(t.isLeaving(2)).toBe(true);
      expect(t.notices(await t.join(3))).toEqual([]);
    });

    it('nobody loses if both return', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      t.drop(1);
      t.drop(2);
      await t.wait(GRACE + 5000);
      await t.join(2);
      await t.wait(GRACE - 1000);
      await t.join(1);
      await t.wait(GRACE * 3);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('three players: the missing ones leave and the one who returned wins', async () => {
      t = setUp({ seats: 3 });
      await t.joinAll();
      for (const n of [1, 2, 3]) t.drop(n);
      await t.wait(GRACE + 5000);
      const back = await t.join(3);
      expect(t.notices(back)).toEqual(['user-1', 'user-2']);
      await t.wait(GRACE + 1000);
      expect(t.departures()).toEqual(['user-1 resign', 'user-2 resign']);
      expect(t.outcome()).toMatchObject({ status: 'completed', winner: 3 });
    });

    it('a spectator does not count', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      await t.join(4);
      t.drop(1);
      t.drop(2);
      await t.wait(GRACE + 5000);
      expect(t.outcome()).toEqual(OPEN);
    });
  });

  describe('when a player leaves the game but stays connected', () => {
    it('they are missing like anyone else', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.join(1);
      const stays = await t.join(2);
      await t.leave(1);
      expect(t.notices(stays)).toEqual(['user-1']);
      await t.wait(GRACE - 100);
      expect(t.outcome()).toEqual(OPEN);
      await t.wait(200);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'abandonment' });
    });

    it('returning gives the other missing player a full new chance', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      t.drop(1);
      await t.leave(2);
      await t.wait(GRACE - 100);
      const back = await t.join(2);
      expect(t.notices(back)).toEqual(['user-1']);
      await t.wait(GRACE - 1000);
      expect(t.outcome()).toEqual(OPEN);
      await t.wait(2000);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'abandonment' });
    });

    it('nothing happens if they return in time', async () => {
      t = setUp({ seats: 2 });
      await t.joinAll();
      await t.leave(1);
      await t.wait(GRACE - 1000);
      await t.join(1);
      await t.wait(GRACE * 2);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('nothing happens if the game is still open in another tab', async () => {
      t = setUp({ seats: 2 });
      const stays = await t.join(2);
      await t.join(1);
      await t.join(1);
      await t.leave(1);
      await t.wait(GRACE * 2);
      expect(t.notices(stays)).toEqual([]);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('nobody waits for a spectator', async () => {
      t = setUp({ seats: 2 });
      await t.joinAll();
      const stays = await t.join(2);
      await t.join(4);
      await t.leave(4);
      await t.wait(GRACE * 2);
      expect(t.notices(stays)).toEqual([]);
      expect(t.outcome()).toEqual(OPEN);
    });
  });

  it('nobody waits for an opponent who has yet to arrive in a new game', async () => {
    t = setUp({ seats: 2, rated: true });
    const first = await t.join(2);
    await t.wait(GRACE * 3);
    expect(t.notices(first)).toEqual([]);
    expect(t.outcome()).toEqual(OPEN);
  });

  describe('after a server restart', () => {
    it.each(['cleanly', 'after a crash'] as const)(
      'a game nobody opens again finishes by its clock (stopped %s)',
      async (how) => {
        t = setUp({ seats: 2, rated: true });
        await t.joinAll();
        await t.wait(60_000);
        await t.restart(how);
        // The players get time to return before their clock runs.
        await t.wait(GRACE - 100);
        expect(t.isLoaded()).toBe(false);
        await t.wait(200);
        expect(t.isLoaded()).toBe(true);
        // A clean stop saves the minute already used. After a crash it is given back.
        const left = how === 'cleanly' ? CLOCK - 60_000 : CLOCK;
        await t.wait(left - 5000);
        expect(t.outcome()).toEqual(OPEN);
        await t.wait(6000);
        expect(t.outcome()).toEqual({
          status: 'completed',
          winner: 2,
          savedWinner: 'user-2',
          reason: 'timeout',
        });
        await t.wait(CLOCK);
        expect(t.ratingChanges).toEqual(['user-1', 'user-2']);
      }
    );

    it('three players: each runs out of time in turn', async () => {
      t = setUp({ seats: 3 });
      await t.joinAll();
      await t.restart('cleanly');
      await t.wait(GRACE + CLOCK * 2 + 1000);
      expect(t.departures()).toEqual(['user-1 timeout', 'user-2 timeout']);
      expect(t.outcome()).toMatchObject({ status: 'completed', winner: 3 });
    });

    it.each([
      ['at once', 'cleanly', 100],
      ['at once', 'after a crash', 100],
      ['later, when the clocks already run', 'cleanly', GRACE * 2],
    ] as const)(
      'once a player is back %s, the missing one gets the usual time (stopped %s)',
      async (_name, how, away) => {
        t = setUp({ seats: 2, rated: true });
        await t.joinAll();
        await t.restart(how);
        await t.wait(away);
        const back = await t.join(2);
        expect(t.notices(back)).toEqual(['user-1']);
        await t.wait(GRACE - 1000);
        expect(t.outcome()).toEqual(OPEN);
        await t.wait(2000);
        expect(t.outcome()).toMatchObject({ winner: 2, reason: 'abandonment' });
        expect(t.ratingChanges).toEqual(['user-1', 'user-2']);
      }
    );

    it('nobody loses if both return in time', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      await t.restart('cleanly');
      await t.join(2);
      await t.wait(GRACE - 1000);
      await t.join(1);
      await t.wait(GRACE * 3);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('three players: the one still missing leaves and the others play on', async () => {
      t = setUp({ seats: 3 });
      await t.joinAll();
      await t.restart('cleanly');
      expect(t.notices(await t.join(2))).toEqual(['user-1', 'user-3']);
      await t.wait(10_000);
      expect(t.notices(await t.join(3))).toEqual(['user-1']);
      await t.wait(GRACE);
      expect(t.departures()).toEqual(['user-1 resign']);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('nobody wins a game by opening it long after it was given up', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      await t.restart('cleanly');
      t.saved.updatedAt = new Date(Date.now() - 49 * 60 * 60 * 1000);
      expect(t.notices(await t.join(2))).toEqual([]);
      await t.wait(GRACE * 3);
      expect(t.outcome()).toEqual(OPEN);
      await t.wait(CLOCK);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'timeout' });
    });

    it('nor because the server stopped while they had it open', async () => {
      t = setUp({ seats: 2, rated: true });
      t.saved.updatedAt = new Date(Date.now() - 49 * 60 * 60 * 1000);
      await t.join(1);
      await t.wait(60_000);
      await t.restart('cleanly');
      expect(t.notices(await t.join(1))).toEqual([]);
      await t.wait(GRACE * 3);
      expect(t.outcome()).toEqual(OPEN);
      // The minute already used still counts.
      await t.wait(CLOCK - 60_000);
      expect(t.outcome()).toMatchObject({ winner: 2, reason: 'timeout' });
    });

    it('a new game started after the restart does not count', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.restart('cleanly');
      await t.wait(1000);
      t.saved.startedAt = new Date();
      expect(t.notices(await t.join(2))).toEqual([]);
      await t.wait(GRACE * 3);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('with several servers, a player may be connected to another one', async () => {
      jest.replaceProperty(config.app, 'topology', 'multi-sticky');
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      await t.restart('cleanly');
      expect(t.notices(await t.join(2))).toEqual([]);
      await t.wait(GRACE * 3);
      expect(t.outcome()).toEqual(OPEN);
    });

    it('tries again when a game cannot be loaded yet', async () => {
      t = setUp({ seats: 2 });
      await t.joinAll();
      await t.restart('cleanly');
      t.failToLoad(2);
      await t.wait(GRACE + 61_000);
      expect(t.isLoaded()).toBe(false);
      await t.wait(60_000);
      expect(t.isLoaded()).toBe(true);
    });

    it('leaves games alone that were given up long ago', async () => {
      t = setUp({ seats: 2, rated: true });
      await t.joinAll();
      await t.restart('cleanly');
      t.saved.updatedAt = new Date(Date.now() - 49 * 60 * 60 * 1000);
      await t.wait(GRACE + CLOCK * 2);
      expect(t.saved.status).toBe('active');
      expect(t.ratingChanges).toEqual([]);
    });
  });
});
