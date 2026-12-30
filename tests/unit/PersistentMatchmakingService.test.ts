import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { PersistentMatchmakingService } from '../../src/server/services/PersistentMatchmakingService';
import type { WebSocketServer } from '../../src/server/websocket/server';
import { getDatabaseClient } from '../../src/server/database/connection';
import { MatchmakingJoinPayloadSchema } from '../../src/shared/validation/websocketSchemas';
jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));
jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
}));

const preferences = {
  boardType: 'hex8' as const,
  ratingRange: { min: 900, max: 1500 },
  timeControl: { min: 600, max: 900 },
};
function setup() {
  const ws = {
    hasLiveSocket: jest.fn((_userId: string, _socketId: string) => true),
    getSocketIdForUser: jest.fn(() => 'other'),
    getConnectedUsers: () => ['a', 'b'],
    sendToUser: jest.fn(),
  };
  const tickets = {
    create: jest.fn(({ data }) => Promise.resolve({ ...data, id: 'id-' + data.userId })),
    updateMany: jest.fn(async () => ({ count: 1 })),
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
  const add = (id: string, tab = id, minimum = 600) =>
    service.addToQueue(id, tab, { ...preferences, timeControl: { min: minimum, max: 900 } }, 1200);
  return { ws, tickets, metrics, service, add, db };
}

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

describe('rated matchmaking', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });
  it.each([
    [0, 100],
    [7200, 7201],
    [900, 120],
  ])('refuses a clock outside game limits %i to %i', (min, max) => {
    expect(
      MatchmakingJoinPayloadSchema.safeParse({
        preferences: { ...preferences, timeControl: { min, max } },
      }).success
    ).toBe(false);
  });
  it('accepts a rating range only as far as the database can store it', () => {
    const accepts = (min: number, max: number) =>
      MatchmakingJoinPayloadSchema.safeParse({
        preferences: { ...preferences, ratingRange: { min, max } },
      }).success;
    expect(accepts(0, 200)).toBe(true);
    expect(accepts(1000, 1400)).toBe(true);
    expect(accepts(0, 2_147_483_647)).toBe(true);
    expect(accepts(0, 2_147_483_648)).toBe(false);
    expect(accepts(2_147_483_648, 2_147_483_648)).toBe(false);
  });
  it('discards a leave arriving before the search write starts', async () => {
    const { service, tickets, add } = setup();
    const join = add('a');
    await service.removeFromQueue('a', 'a');
    await join;
    expect(tickets.create).not.toHaveBeenCalled();
    await service.shutdown();
  });
  it('cancels a write that completed after its socket closed', async () => {
    const { service, tickets, add, metrics } = setup();
    tickets.create.mockImplementationOnce(async ({ data }) => {
      await service.removeFromQueue('a', 'a', 'cancelled_disconnect');
      return { ...data, id: 'id-a' };
    });
    await add('a');
    expect(service.getQueueStats().queueSize).toBe(0);
    expect(metrics.updateMany).toHaveBeenCalledWith(
      expect.objectContaining({
        data: expect.objectContaining({ outcome: 'cancelled_disconnect' }),
      })
    );
    await service.shutdown();
  });
  it('keeps the owning search and notifies the correct tabs, even when the first send fails', async () => {
    const { ws, tickets, service, add, db } = setup();
    await add('a');
    await service.removeFromQueue('a', 'other', 'cancelled_disconnect');
    expect(service.getQueueStats().queueSize).toBe(1);
    await expect(add('a', 'other')).rejects.toThrow();
    tickets.updateMany.mockResolvedValueOnce({ count: 2 });
    ws.sendToUser.mockImplementation((id, event) => {
      if (id === 'b' && event === 'match-found') throw new Error('injected');
    });
    await add('b', 'b', 300);
    expect(db.game.create.mock.calls[0][0].data.gameState.rulesOptions).toEqual(
      rulesForNewGame('hex8', 2)
    );
    expect(db.game.create).toHaveBeenCalledWith(
      expect.objectContaining({
        data: expect.objectContaining({
          timeControl: expect.objectContaining({ initialTime: 600 }),
        }),
      })
    );
    expect(ws.sendToUser).toHaveBeenCalledWith('a', 'match-found', { gameId: 'new-game' }, 'a');
    expect(service.getQueueStats().queueSize).toBe(0);
    expect(tickets.updateMany).toHaveBeenCalledTimes(1);
    await service.shutdown();
  });
  it('does not create a game on a partial claim', async () => {
    const { service, add, db } = setup();
    await add('a');
    await add('b');
    expect(db.game.create).not.toHaveBeenCalled();
    await service.shutdown();
  });
  it('does not reassign a disconnected ticket to an unrelated live tab on restart', async () => {
    const orphan = {
      id: 'old',
      ticketId: 'q',
      userId: 'a',
      serverId: 'retired',
      joinedAt: new Date(Date.now() - 42000),
      lastHeartbeat: new Date(Date.now() - 40000),
      boardType: 'hex8',
      rating: 1200,
    };
    const { service, tickets, metrics } = setup();
    tickets.findMany.mockResolvedValueOnce([orphan]);
    await jest.advanceTimersByTimeAsync(10500);
    expect(service.getQueueStats().queueSize).toBe(0);
    expect(metrics.updateMany).toHaveBeenCalledWith(
      expect.objectContaining({
        where: { ticketId: 'q' },
        data: expect.objectContaining({ outcome: 'cancelled_disconnect' }),
      })
    );
    await service.shutdown();
  });
  it.each(['game write', 'commit response', 'lost response', 'rollback'])(
    'does not end an active search when expiry races the %s',
    async (stage) => {
      const { db, tickets, service, add, ws } = setup();
      const reached = deferred();
      const resume = deferred();
      const hold = () => {
        reached.resolve();
        return resume.promise;
      };
      // The direct join can race the periodic cleanup even when ticks are serialized.
      await service.addToQueue('other', 'tab', { ...preferences, boardType: 'square8' }, 1200);
      await add('a', 'first');
      jest.setSystemTime(Date.now() + 119_999);
      // Claim the pair, expire the unrelated search, then reject any stale cancellation.
      tickets.updateMany
        .mockResolvedValueOnce({ count: 2 })
        .mockResolvedValueOnce({ count: 1 })
        .mockResolvedValue({ count: 0 });
      if (stage === 'game write') {
        db.game.create.mockImplementationOnce(async () => {
          await hold();
          return { id: 'new-game' };
        });
      } else {
        db.$transaction.mockImplementation(async (write) => {
          const result = await write(db);
          if (result === 'new-game') {
            await hold();
            if (stage !== 'commit response') throw new Error(stage);
          }
          return result;
        });
      }
      const joining = add('b', 'second');
      try {
        await reached.promise;
        tickets.findMany.mockResolvedValueOnce(
          tickets.create.mock.calls.slice(1).map(([{ data }]) => ({
            id: 'id-' + data.userId,
            serverId: data.serverId,
            status: stage === 'lost response' ? 'matched' : 'searching',
            gameId: stage === 'lost response' ? 'new-game' : null,
          }))
        );
        await jest.advanceTimersByTimeAsync(5_000);
        resume.resolve();
        await joining;
        const ended = () =>
          ws.sendToUser.mock.calls
            .filter(([, event, status]) => event === 'matchmaking-status' && !status.inQueue)
            .map(([user]) => user);
        const notices = ws.sendToUser.mock.calls.filter(([, event]) => event === 'match-found');
        expect(ended()).toEqual(['other']);
        expect(tickets.updateMany).toHaveBeenCalledTimes(2);
        expect(db.game.create).toHaveBeenCalledTimes(1);
        if (stage === 'rollback') {
          expect(notices).toEqual([]);
          expect(service.getQueueStats().queueSize).toBe(2);
          tickets.updateMany.mockResolvedValue({ count: 1 });
          await jest.advanceTimersByTimeAsync(5_000);
          expect(ended()).toEqual(['other', 'a']);
          expect(service.getQueueStats().queueSize).toBe(1);
        } else {
          expect(notices).toHaveLength(2);
          expect(notices).toContainEqual(['a', 'match-found', { gameId: 'new-game' }, 'first']);
          expect(notices).toContainEqual(['b', 'match-found', { gameId: 'new-game' }, 'second']);
          expect(service.getQueueStats().queueSize).toBe(0);
        }
      } finally {
        resume.resolve();
        await joining;
        await service.shutdown();
      }
    }
  );

  it.each(['disconnect', 'leave'])('still honors a %s during a match write', async (reason) => {
    const { db, tickets, service, add, ws } = setup();
    await add('a');
    tickets.updateMany.mockResolvedValueOnce({ count: 2 });
    db.game.create.mockImplementationOnce(async () => {
      if (reason === 'disconnect') {
        ws.hasLiveSocket.mockImplementation((user) => user !== 'a');
        await jest.advanceTimersByTimeAsync(5_000);
      } else {
        await service.removeFromQueue('a', 'a');
        await add('a', 'replacement');
      }
      return { id: 'new-game' };
    });
    try {
      await add('b');
      expect(db.game.create).toHaveBeenCalledTimes(1);
      expect(tickets.updateMany).toHaveBeenCalledWith(
        expect.objectContaining({
          where: expect.objectContaining({ id: 'id-a' }),
          data: expect.objectContaining({ status: 'cancelled' }),
        })
      );
      expect(ws.sendToUser.mock.calls.some(([, event]) => event === 'match-found')).toBe(false);
      if (reason === 'leave') {
        await expect(add('a', 'replacement')).resolves.toBeDefined();
        expect(tickets.create).toHaveBeenCalledTimes(3);
      }
    } finally {
      await service.shutdown();
    }
  });

  it.each(['live', 'closed'])(
    'stops an unfinished queue tick when draining with %s sockets',
    async (sockets) => {
      const { service, add, tickets, db, ws } = setup();
      await service.addToQueue('old', 'third', { ...preferences, boardType: 'square8' }, 1200);
      await add('a');
      // The first timer tick will widen this range enough to match.
      await service.addToQueue(
        'b',
        'b',
        { ...preferences, ratingRange: { min: 1250, max: 1500 } },
        1300
      );
      expect(db.game.create).not.toHaveBeenCalled();

      ws.hasLiveSocket.mockImplementation((user) => user !== 'old');
      ws.sendToUser.mockClear();
      tickets.updateMany
        .mockImplementationOnce(async () => {
          // Draining starts while the first, unrelated disconnect is being saved.
          await service.shutdown();
          ws.hasLiveSocket.mockReturnValue(sockets === 'live');
          return { count: 1 };
        })
        .mockResolvedValue({ count: 2 });

      await jest.advanceTimersByTimeAsync(5_000);
      expect(tickets.updateMany).toHaveBeenCalledTimes(1);
      expect(db.game.create).not.toHaveBeenCalled();
      expect(service.getQueueStats().queueSize).toBe(2);
      expect(ws.sendToUser).not.toHaveBeenCalled();
    }
  );

  it.each(['claim', 'game write', 'commit response', 'lost response'])(
    'preserves only committed matches if shutdown interrupts the %s',
    async (stage) => {
      const { service, tickets, add, db, ws } = setup();
      await add('a');
      tickets.updateMany.mockImplementationOnce(async () => {
        if (stage === 'claim') await service.shutdown();
        return { count: 2 };
      });
      db.game.create.mockImplementationOnce(async () => {
        if (stage === 'game write') await service.shutdown();
        return { id: 'new-game' };
      });
      const shouldCommit = stage === 'commit response' || stage === 'lost response';
      const committed: string[] = [];
      db.$transaction.mockImplementation(async (write) => {
        const result = await write(db);
        if (result === 'new-game') {
          committed.push(result);
          if (shouldCommit) await service.shutdown();
          if (stage === 'lost response') {
            tickets.findMany.mockResolvedValueOnce([
              { id: 'id-a', status: 'matched', gameId: result },
              { id: 'id-b', status: 'matched', gameId: result },
            ]);
            throw new Error('commit acknowledgement lost');
          }
        }
        return result;
      });

      await add('b');
      expect(committed).toEqual(shouldCommit ? ['new-game'] : []);
      expect(db.game.create).toHaveBeenCalledTimes(stage === 'claim' ? 0 : 1);
      expect(ws.sendToUser.mock.calls.filter(([, event]) => event === 'match-found')).toHaveLength(
        shouldCommit ? 2 : 0
      );
      expect(service.getQueueStats().queueSize).toBe(shouldCommit ? 0 : 2);
    }
  );

  it('does not reclaim a pair on a transaction retry after shutdown', async () => {
    const { service, add, tickets, db } = setup();
    await add('a');
    tickets.updateMany
      .mockImplementationOnce(async () => {
        await service.shutdown();
        throw Object.assign(new Error('rolled back'), { code: 'P2034' });
      })
      .mockResolvedValue({ count: 2 });
    await add('b');
    expect(tickets.updateMany).toHaveBeenCalledTimes(1);
    expect(db.game.create).not.toHaveBeenCalled();
    expect(service.getQueueStats().queueSize).toBe(2);
  });

  it('does not begin orphan recovery when a heartbeat finishes after shutdown', async () => {
    const { service, add, tickets } = setup();
    await add('a');
    tickets.findMany.mockClear();
    tickets.updateMany.mockImplementationOnce(async () => {
      await service.shutdown();
      return { count: 1 };
    });
    await jest.advanceTimersByTimeAsync(10_000);
    expect(tickets.updateMany).toHaveBeenCalledTimes(1);
    expect(tickets.findMany).not.toHaveBeenCalled();
  });

  it('reports expiration instead of leaving a false active status', async () => {
    const { service, add, ws } = setup();
    await add('a');
    await jest.advanceTimersByTimeAsync(126000);
    expect(service.getQueueStats().queueSize).toBe(0);
    expect(ws.sendToUser).toHaveBeenCalledWith(
      'a',
      'matchmaking-status',
      expect.objectContaining({ inQueue: false }),
      'a'
    );
    await service.shutdown();
  });
});
