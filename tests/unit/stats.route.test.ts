import type { Request, Response } from 'express';
import setupRoutes from '../../src/server/routes';
import type { WebSocketServer } from '../../src/server/websocket/server';

const mockCount = jest.fn();
const mockDatabase = jest.fn();
jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockDatabase(),
}));

type Stats = {
  playersOnline: number;
  activeGames: number;
  gamesPlayed: number | null;
  timestamp: string;
};

function harness() {
  const sockets = jest.fn().mockReturnValue({ playersOnline: 4, activeGames: 2 });
  const router = setupRoutes({ getPublicStats: sockets } as unknown as WebSocketServer);
  // Exercise the real Express router without a listener or an external service.
  const read = () =>
    new Promise<Stats>((resolve, reject) => {
      router(
        { method: 'GET', url: '/stats' } as Request,
        { json: resolve } as unknown as Response,
        (err?: unknown) => reject(err ?? new Error('Missing stats route'))
      );
    });
  return { read, sockets };
}

function delayedCount() {
  let finish!: (count: number) => void;
  mockCount.mockReturnValueOnce(
    new Promise<number>((resolve) => {
      finish = resolve;
    })
  );
  return finish;
}

describe('public stats', () => {
  beforeEach(() => {
    jest.useFakeTimers({ now: Date.UTC(2026, 0, 1) });
    mockDatabase.mockReset().mockReturnValue({ game: { count: mockCount } });
    mockCount.mockReset().mockResolvedValue(45);
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('shares one refresh after expiry and caches its result for 30 seconds', async () => {
    const { read } = harness();
    expect((await read()).gamesPlayed).toBe(45);
    expect(mockCount).toHaveBeenCalledWith({
      where: { status: { in: ['completed', 'finished'] } },
    });
    await jest.advanceTimersByTimeAsync(30_000);
    const finish = delayedCount();
    const pending = Array.from({ length: 5 }, () => read());
    finish(50);
    const responses = await Promise.all(pending);
    expect(mockCount).toHaveBeenCalledTimes(2);
    expect(responses[0].gamesPlayed).toBe(50);
    for (const response of responses) expect(response).toEqual(responses[0]);
    await jest.advanceTimersByTimeAsync(29_999);
    expect(await read()).toEqual(responses[0]);
    expect(mockCount).toHaveBeenCalledTimes(2);
  });

  it('keeps the last real game count and refreshes live players during a database outage', async () => {
    const { read, sockets } = harness();
    await read();
    await jest.advanceTimersByTimeAsync(30_000);
    sockets.mockReturnValue({ playersOnline: 8, activeGames: 3 });
    mockCount.mockRejectedValueOnce(new Error('offline'));
    expect(await read()).toMatchObject({ gamesPlayed: 45, playersOnline: 8, activeGames: 3 });
    expect(mockCount).toHaveBeenCalledTimes(2);
    mockCount.mockResolvedValueOnce(46);
    await jest.advanceTimersByTimeAsync(5_000);
    expect((await read()).gamesPlayed).toBe(46);
  });

  it.each(['missing', 'rejected'])(
    'distinguishes a %s count from a real zero and recovers on demand',
    async (mode) => {
      const { read } = harness();
      if (mode === 'missing') mockDatabase.mockReturnValueOnce(null);
      else mockCount.mockRejectedValueOnce(new Error('offline'));
      expect(await read()).toMatchObject({ gamesPlayed: null, playersOnline: 4, activeGames: 2 });
      mockCount.mockResolvedValueOnce(0);
      await jest.advanceTimersByTimeAsync(4_999);
      expect((await read()).gamesPlayed).toBeNull();
      expect(mockDatabase).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(1);
      expect((await read()).gamesPlayed).toBe(0);
      await jest.advanceTimersByTimeAsync(10_000);
      expect((await read()).gamesPlayed).toBe(0);
      expect(mockDatabase).toHaveBeenCalledTimes(2);
    }
  );

  it('bounds a stuck query and ignores its completion after a newer refresh', async () => {
    const { read } = harness();
    const finish = delayedCount();
    const old = read();
    await jest.advanceTimersByTimeAsync(10_000);
    expect((await read()).gamesPlayed).toBe(45);
    finish(12);
    const delayed = await old;
    expect((await read()).gamesPlayed).toBe(45);
    expect(delayed.gamesPlayed).toBeNull();
    expect(mockCount).toHaveBeenCalledTimes(2);
  });
});
