/**
 * Pins WHO the production matchmaking service pairs with whom.
 *
 * The matching decision is private (findMatch), so every test goes through the
 * public entry points: addToQueue (a newcomer is matched against the waiting
 * tickets straight away) and the 5 s processQueue tick (waiting tickets match
 * each other once their rating ranges have widened). A match is observed as a
 * `game.create` call plus `match-found` notices.
 *
 * Constants the code uses: RATING_EXPANSION_RATE = 50 per 5 s step of waiting,
 * capped at 60 s (so at most +600 on each side of a ticket's range).
 */
import { PersistentMatchmakingService } from '../../src/server/services/PersistentMatchmakingService';
import type { WebSocketServer } from '../../src/server/websocket/server';
import { getDatabaseClient } from '../../src/server/database/connection';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));
jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
}));

type Board = 'square8' | 'square19' | 'hex8';
interface Seat {
  board?: Board;
  rating?: number;
  range?: { min: number; max: number };
  tc?: { min: number; max: number };
}

const STEP_MS = 5000;

function setup() {
  const ws = {
    hasLiveSocket: jest.fn(() => true),
    getSocketIdForUser: jest.fn(),
    getConnectedUsers: () => [] as string[],
    sendToUser: jest.fn(),
  };
  const tickets = {
    create: jest.fn(({ data }) => Promise.resolve({ ...data, id: 'id-' + data.userId })),
    // A match claims two tickets at once; the service requires count === 2.
    updateMany: jest.fn(async () => ({ count: 2 })),
    update: jest.fn(),
    findMany: jest.fn().mockResolvedValue([]),
  };
  const metrics = { create: jest.fn(), updateMany: jest.fn() };
  const tx = {
    matchmakingQueue: tickets,
    matchmakingMetrics: metrics,
    game: { create: jest.fn().mockResolvedValue({ id: 'new-game' }) },
  };
  const db = { ...tx, $transaction: jest.fn((cb) => cb(tx)) };
  jest.mocked(getDatabaseClient).mockReturnValue(db as never);
  const service = new PersistentMatchmakingService(ws as unknown as WebSocketServer);
  const join = (userId: string, seat: Seat = {}, socketId = userId) =>
    service.addToQueue(
      userId,
      socketId,
      {
        boardType: seat.board ?? 'square8',
        ratingRange: seat.range ?? { min: 1000, max: 1400 },
        timeControl: seat.tc ?? { min: 600, max: 900 },
      },
      seat.rating ?? 1200
    );
  const games = () => db.game.create.mock.calls.map((c) => c[0].data);
  const statuses = (userId: string) =>
    ws.sendToUser.mock.calls
      .filter((c) => c[0] === userId && c[1] === 'matchmaking-status')
      .map((c) => c[2]);
  return { ws, tickets, service, join, db, games, statuses };
}

describe('PersistentMatchmakingService matching rules', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });

  describe('board type', () => {
    it('matches two players who want the same board', async () => {
      const { service, join, games, ws } = setup();
      await join('a', { board: 'hex8' });
      await join('b', { board: 'hex8' });
      expect(games()).toHaveLength(1);
      expect(games()[0]).toEqual(
        expect.objectContaining({ boardType: 'hex8', player1Id: 'b', player2Id: 'a' })
      );
      expect(ws.sendToUser).toHaveBeenCalledWith('a', 'match-found', { gameId: 'new-game' }, 'a');
      expect(ws.sendToUser).toHaveBeenCalledWith('b', 'match-found', { gameId: 'new-game' }, 'b');
      await service.shutdown();
    });

    it('never matches players who want different boards, even if all else fits', async () => {
      const { service, join, games } = setup();
      await join('a', { board: 'square8' });
      await join('b', { board: 'square19' });
      await join('c', { board: 'hex8' });
      expect(games()).toHaveLength(0);
      expect(service.getQueueStats().queueSize).toBe(3);
      await service.shutdown();
    });
  });

  describe('time control', () => {
    it('matches when the time-control ranges overlap', async () => {
      const { service, join, games } = setup();
      await join('a', { tc: { min: 300, max: 600 } });
      await join('b', { tc: { min: 500, max: 900 } });
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });

    it('matches when ranges merely touch at one value', async () => {
      const { service, join, games } = setup();
      await join('a', { tc: { min: 300, max: 600 } });
      await join('b', { tc: { min: 600, max: 900 } });
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });

    it('does not match disjoint time-control ranges', async () => {
      const { service, join, games } = setup();
      await join('a', { tc: { min: 300, max: 500 } });
      await join('b', { tc: { min: 600, max: 900 } });
      expect(games()).toHaveLength(0);
      await service.shutdown();
    });

    it('starts the game on the larger of the two minimum clocks', async () => {
      const { service, join, games } = setup();
      await join('a', { tc: { min: 300, max: 900 } });
      await join('b', { tc: { min: 450, max: 900 } });
      expect(games()[0].timeControl).toEqual(expect.objectContaining({ initialTime: 450 }));
      await service.shutdown();
    });
  });

  describe('other preferences', () => {
    it('creates every matched game as a 2-player rated game', async () => {
      // NOTE: preferences carry no rated flag and no player count, so neither is
      // compared; isRated is hard-coded true and maxPlayers 2 in createMatch
      // (PersistentMatchmakingService.ts:382,384).
      const { service, join, games } = setup();
      await join('a');
      await join('b');
      expect(games()[0]).toEqual(expect.objectContaining({ isRated: true, maxPlayers: 2 }));
      await service.shutdown();
    });
  });

  describe('rating ranges at join time', () => {
    // The newcomer has waited 0 ms, so only the waiting ticket's range has widened.
    it('matches when each player rating is inside the other range', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1200, range: { min: 1100, max: 1300 } });
      await join('b', { rating: 1250, range: { min: 1100, max: 1300 } });
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });

    it('accepts ratings exactly on the range limits', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1100, range: { min: 1100, max: 1300 } });
      await join('b', { rating: 1300, range: { min: 1100, max: 1300 } });
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });

    it('rejects when the newcomer rating is outside the waiting ticket range', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1200, range: { min: 1100, max: 1300 } });
      await join('b', { rating: 1301, range: { min: 1000, max: 2000 } });
      expect(games()).toHaveLength(0);
      await service.shutdown();
    });

    it('rejects when the waiting ticket rating is outside the newcomer range', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1200, range: { min: 1000, max: 2000 } });
      await join('b', { rating: 1250, range: { min: 1300, max: 1400 } });
      expect(games()).toHaveLength(0);
      await service.shutdown();
    });

    it('does not require a player to sit inside their own range', async () => {
      // NOTE: nothing checks that a ticket's rating lies within its own
      // ratingRange (PersistentMatchmakingService.ts:327-328); only each
      // opponent is tested against the range.
      const { service, join, games } = setup();
      await join('a', { rating: 800, range: { min: 1000, max: 1100 } });
      await join('b', { rating: 1050, range: { min: 700, max: 900 } });
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });
  });

  describe('range expansion with waiting time', () => {
    const wide = { min: 1000, max: 2500 };
    const narrow = { min: 1000, max: 1100 };

    // waiter A: rating 1050, range 1000-1100. Newcomer B rating 1250 needs +150
    // on A's upper limit = 3 steps of 5 s.
    it.each([
      [14999, false],
      [15000, true],
    ])(
      'widens a waiting ticket by 50 per 5 s step (waited %i ms -> match %s)',
      async (waited, matched) => {
        const { service, join, games } = setup();
        const start = Date.now();
        await join('a', { rating: 1050, range: narrow });
        jest.setSystemTime(start + waited);
        await join('b', { rating: 1250, range: wide });
        expect(games()).toHaveLength(matched ? 1 : 0);
        await service.shutdown();
      }
    );

    it('stops widening at +600 after 60 s', async () => {
      const { service, join, games } = setup();
      const start = Date.now();
      await join('a', { rating: 1050, range: narrow });
      jest.setSystemTime(start + 119000);
      // 1100 + 600 = 1700 is the furthest a waiting ticket can reach.
      await join('b', { rating: 1701, range: { min: 1000, max: 3000 } });
      expect(games()).toHaveLength(0);
      await join('c', { rating: 1700, range: { min: 1000, max: 3000 } });
      expect(games()).toHaveLength(1);
      expect(games()[0]).toEqual(expect.objectContaining({ player1Id: 'c', player2Id: 'a' }));
      await service.shutdown();
    });

    it('widens the lower limit as well, down to -600', async () => {
      const { service, join, games } = setup();
      const start = Date.now();
      await join('a', { rating: 1050, range: { min: 1000, max: 1100 } });
      jest.setSystemTime(start + 119000);
      const open = { min: 0, max: 3000 };
      await join('b', { rating: 399, range: open });
      expect(games()).toHaveLength(0);
      await join('c', { rating: 400, range: open });
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });

    it('lets two waiting tickets meet on the 5 s tick once both have widened enough', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1000, range: { min: 1000, max: 1000 } });
      await join('b', { rating: 1300, range: { min: 1300, max: 1300 } });
      expect(games()).toHaveLength(0);
      // Each needs +300 = 6 steps = 30 s.
      await jest.advanceTimersByTimeAsync(6 * STEP_MS - 1);
      expect(games()).toHaveLength(0);
      await jest.advanceTimersByTimeAsync(1);
      expect(games()).toHaveLength(1);
      expect(service.getQueueStats().queueSize).toBe(0);
      await service.shutdown();
    });

    it('never bridges a gap wider than 2 x 600 on the tick, however long they wait', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1000, range: { min: 1000, max: 1000 } });
      await join('b', { rating: 1601, range: { min: 1601, max: 1601 } });
      // Tickets expire after 120 s; stay inside that.
      await jest.advanceTimersByTimeAsync(100000);
      expect(games()).toHaveLength(0);
      expect(service.getQueueStats().queueSize).toBe(2);
      await service.shutdown();
    });

    it('bridges a gap of exactly 600 once the cap is reached', async () => {
      const { service, join, games } = setup();
      await join('a', { rating: 1000, range: { min: 1000, max: 1000 } });
      await join('b', { rating: 1600, range: { min: 1600, max: 1600 } });
      await jest.advanceTimersByTimeAsync(55000);
      expect(games()).toHaveLength(0);
      await jest.advanceTimersByTimeAsync(5000);
      expect(games()).toHaveLength(1);
      await service.shutdown();
    });
  });

  describe('who wins when several tickets fit', () => {
    // a and b cannot match each other (disjoint clocks) but both fit c.
    const a: Seat = { tc: { min: 100, max: 200 } };
    const b: Seat = { tc: { min: 300, max: 400 } };
    const c: Seat = { tc: { min: 100, max: 400 } };

    // The timestamp is assigned before persistence. Let the second ticket's
    // transaction complete first, without sleeps or real database calls.
    async function outOfOrder(delay: number, onTick = false) {
      const queue = setup();
      if (onTick) await queue.join('c', { ...c, range: { min: 1250, max: 1400 } });
      queue.tickets.create.mockImplementationOnce(async ({ data }) => {
        jest.setSystemTime(Date.now() + delay);
        await queue.join('b', b);
        return { ...data, id: 'id-' + data.userId };
      });
      await queue.join('a', a);
      return queue;
    }

    it.each([0, 1000])(
      'uses admission order when writes finish in reverse (%i ms apart)',
      async (delay) => {
        const { service, join, games } = await outOfOrder(delay);
        await join('c', c);
        expect(games().map((game) => game.player2Id)).toEqual(['a']);
        await service.shutdown();
      }
    );

    it('reports the same order to both waiting sockets after a delayed write', async () => {
      const { service, join, statuses } = await outOfOrder(1000);
      await join('b', b);
      expect([statuses('a').at(-1).queuePosition, statuses('b').at(-1).queuePosition]).toEqual([
        1, 2,
      ]);
      await service.shutdown();
    });

    it('selects the oldest fitting opponent on the tick too', async () => {
      const { service, games } = await outOfOrder(1000, true);
      expect(games()).toHaveLength(0);
      await jest.advanceTimersByTimeAsync(STEP_MS);
      expect(games()).toEqual([expect.objectContaining({ player1Id: 'c', player2Id: 'a' })]);
      await service.shutdown();
    });

    it('skips an expired ticket between sweeps and reports expiry once', async () => {
      const { service, join, games, statuses } = setup();
      const start = Date.now();
      await join('a', a);
      jest.setSystemTime(start + 119_999);
      await join('b', b);
      jest.setSystemTime(start + 120_001);
      await join('c', c);
      expect(games().map((game) => game.player2Id)).toEqual(['b']);
      expect(statuses('c')[0].queuePosition).toBe(2);
      await jest.advanceTimersByTimeAsync(STEP_MS);
      expect(statuses('a').filter((status) => !status.inQueue)).toHaveLength(1);
      expect(service.getQueueStats().queueSize).toBe(0);
      await service.shutdown();
    });

    it('does not start a match from a ticket whose own write outlasted the search', async () => {
      const { service, tickets, join, games, statuses } = setup();
      tickets.create.mockImplementationOnce(async ({ data }) => {
        jest.setSystemTime(Date.now() + 120_001);
        await join('b', b);
        return { ...data, id: 'id-' + data.userId };
      });
      await join('c', c);
      expect(games()).toHaveLength(0);
      expect(statuses('c').map((status) => status.inQueue)).toEqual([false]);
      expect(service.getQueueStats().queueSize).toBe(1);
      expect(statuses('b')[0].queuePosition).toBe(1);
      await service.shutdown();
    });

    it('keeps the inclusive 120 second boundary', async () => {
      const { service, join, games } = setup();
      await join('a', a);
      jest.setSystemTime(Date.now() + 120_000);
      await join('c', c);
      expect(games().map((game) => game.player2Id)).toEqual(['a']);
      await service.shutdown();
    });

    it('pairs the newcomer with the longest-waiting compatible ticket', async () => {
      const { service, join, games } = setup();
      await join('a', a);
      jest.setSystemTime(Date.now() + 1000);
      await join('b', b);
      jest.setSystemTime(Date.now() + 1000);
      await join('c', c);
      expect(games()).toHaveLength(1);
      expect(games()[0]).toEqual(expect.objectContaining({ player1Id: 'c', player2Id: 'a' }));
      expect(service.getQueueStats().queueSize).toBe(1);
      await service.shutdown();
    });

    it('prefers whoever joined first, not whoever has the lower id', async () => {
      const { service, join, games } = setup();
      await join('z-first', b);
      jest.setSystemTime(Date.now() + 1000);
      await join('a-second', a);
      jest.setSystemTime(Date.now() + 1000);
      await join('c', c);
      expect(games()[0]).toEqual(expect.objectContaining({ player2Id: 'z-first' }));
      await service.shutdown();
    });

    it('skips an older ticket that does not fit and takes the next one that does', async () => {
      const { service, join, games } = setup();
      await join('old-wrong-board', { board: 'hex8' });
      jest.setSystemTime(Date.now() + 1000);
      await join('newer-fit');
      jest.setSystemTime(Date.now() + 1000);
      await join('c');
      expect(games()).toHaveLength(1);
      expect(games()[0]).toEqual(expect.objectContaining({ player2Id: 'newer-fit' }));
      await service.shutdown();
    });

    it('does not offer an already matched player to a later arrival', async () => {
      const { service, join, games } = setup();
      await join('a');
      await join('b');
      await join('c');
      expect(games()).toHaveLength(1);
      expect(service.getQueueStats().queueSize).toBe(1);
      await join('d');
      expect(games()).toHaveLength(2);
      expect(games()[1]).toEqual(expect.objectContaining({ player1Id: 'd', player2Id: 'c' }));
      await service.shutdown();
    });

    it('on the tick, pairs the two tickets that have widened to fit and leaves the rest', async () => {
      const { service, join, games } = setup();
      await join('x', { rating: 1000, range: { min: 1000, max: 1000 } });
      await join('y', { rating: 1100, range: { min: 1100, max: 1100 } });
      await join('z', { rating: 1900, range: { min: 1900, max: 1900 } });
      expect(games()).toHaveLength(0);
      // A gap of 100 needs 2 steps (10 s) on each side.
      await jest.advanceTimersByTimeAsync(2 * STEP_MS);
      expect(games()).toHaveLength(1);
      expect(games()[0]).toEqual(expect.objectContaining({ player1Id: 'x', player2Id: 'y' }));
      expect(service.getQueueStats().queueSize).toBe(1);
      await service.shutdown();
    });
  });

  describe('self match', () => {
    it('never matches a user with their own ticket from the same tab', async () => {
      const { service, join, games, tickets } = setup();
      const first = await join('a');
      const second = await join('a');
      expect(second).toBe(first);
      expect(games()).toHaveLength(0);
      expect(tickets.create).toHaveBeenCalledTimes(1);
      expect(service.getQueueStats().queueSize).toBe(1);
      await service.shutdown();
    });

    it('rejects a second tab instead of matching it against the first', async () => {
      const { service, join, games } = setup();
      await join('a', {}, 'tab-1');
      await expect(join('a', {}, 'tab-2')).rejects.toThrow('Already searching in another tab');
      expect(games()).toHaveLength(0);
      await service.shutdown();
    });

    it('does not pair a lone player with themself on the tick either', async () => {
      const { service, join, games } = setup();
      await join('a');
      await jest.advanceTimersByTimeAsync(30000);
      expect(games()).toHaveLength(0);
      await service.shutdown();
    });
  });

  describe('queue position and wait estimate', () => {
    it('reports position 1 and a 30 s estimate to a lone newcomer', async () => {
      const { service, join, statuses } = setup();
      await join('a');
      expect(statuses('a')[0]).toEqual(
        expect.objectContaining({
          inQueue: true,
          queuePosition: 1,
          estimatedWaitTime: 30000,
          searchCriteria: expect.objectContaining({ boardType: 'square8' }),
        })
      );
      await service.shutdown();
    });

    it('numbers positions in join order', async () => {
      const { service, join, statuses } = setup();
      await join('a', { board: 'square8' });
      await join('b', { board: 'hex8' });
      await join('c', { board: 'square19' });
      expect(statuses('b')[0].queuePosition).toBe(2);
      expect(statuses('c')[0].queuePosition).toBe(3);
      // NOTE: position counts the whole local queue, across all board types and
      // rating ranges, so it is not "how many players could match me"
      // (PersistentMatchmakingService.ts:469).
      await service.shutdown();
    });

    it('counts the estimate down with waiting time and floors it at 5 s', async () => {
      const { service, join, statuses } = setup();
      await join('a');
      await join('b', { board: 'hex8' });
      await jest.advanceTimersByTimeAsync(10000);
      const atTen = statuses('a').at(-1);
      expect(atTen.estimatedWaitTime).toBe(20000);
      await jest.advanceTimersByTimeAsync(60000);
      expect(statuses('a').at(-1).estimatedWaitTime).toBe(5000);
      // NOTE: the estimate is 30 s minus time already waited. It ignores queue
      // size, board type and rating, so it is a countdown, not a prediction
      // (PersistentMatchmakingService.ts:471-472).
      await service.shutdown();
    });

    it('tells a player who timed out that they are no longer in the queue', async () => {
      const { service, join, statuses } = setup();
      await join('a');
      await jest.advanceTimersByTimeAsync(126000);
      expect(statuses('a').at(-1)).toEqual(expect.objectContaining({ inQueue: false }));
      await service.shutdown();
    });

    it.each([false, true])(
      'sends expiry before a new search on the same socket (immediate match %s)',
      async (matched) => {
        const { service, join, ws, db } = setup();
        await join('a');
        jest.setSystemTime(Date.now() + 120_001);
        if (matched) await join('other', { board: 'hex8' });
        db.$transaction.mockImplementationOnce(async (write) => {
          const result = await write(db);
          // Expiry committed. A new ticket arrived before the response.
          await join('a', { board: 'hex8' });
          return result;
        });
        await jest.advanceTimersByTimeAsync(STEP_MS);
        const updates = ws.sendToUser.mock.calls
          .filter(([user]) => user === 'a')
          .map(([, event, payload]) =>
            event === 'match-found'
              ? 'match'
              : payload.inQueue
                ? payload.searchCriteria.boardType
                : 'ended'
          );
        expect(updates.slice(0, 3)).toEqual(['square8', 'ended', 'hex8']);
        expect(updates.slice(3)).toEqual(matched ? ['match'] : ['hex8']);
        expect(service.getQueueStats().queueSize).toBe(matched ? 0 : 1);
        await service.shutdown();
      }
    );

    it('ends an expired local search even if the database reply is lost', async () => {
      const { service, join, statuses, db } = setup();
      await join('a');
      jest.setSystemTime(Date.now() + 120_001);
      db.$transaction.mockRejectedValueOnce(new Error('lost expiry acknowledgement'));
      await jest.advanceTimersByTimeAsync(STEP_MS);
      expect(statuses('a').map((status) => status.inQueue)).toEqual([true, false]);
      expect(service.getQueueStats().queueSize).toBe(0);
      await service.shutdown();
    });

    it('persists expiry even when the notice fails', async () => {
      const { service, join, ws, tickets } = setup();
      await join('a');
      jest.setSystemTime(Date.now() + 120_001);
      ws.sendToUser.mockImplementationOnce(() => {
        throw new Error('transport failed');
      });
      await jest.advanceTimersByTimeAsync(STEP_MS);
      expect(tickets.updateMany).toHaveBeenCalledWith(
        expect.objectContaining({
          data: expect.objectContaining({ status: 'expired' }),
        })
      );
      await service.shutdown();
    });

    it('reports queue size, per-board counts and average wait', async () => {
      const { service, join } = setup();
      const start = Date.now();
      await join('a', { board: 'square8' });
      jest.setSystemTime(start + 2000);
      await join('b', { board: 'hex8' });
      jest.setSystemTime(start + 4000);
      await join('c', { board: 'hex8', tc: { min: 100, max: 200 } });
      // b and c share a board but their clocks (600-900 vs 100-200) do not overlap.
      expect(service.getQueueStats()).toEqual({
        queueSize: 3,
        byBoardType: { square8: 1, hex8: 2 },
        avgWaitTime: (4000 + 2000 + 0) / 3,
      });
      await service.shutdown();
    });
  });
});
