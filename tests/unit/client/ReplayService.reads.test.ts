import { ReplayService } from '../../../src/client/services/ReplayService';

describe('replay read deadlines', () => {
  const originalFetch = globalThis.fetch;
  const service = new ReplayService('https://archive.invalid');
  const root = 'https://archive.invalid/api/replay';
  const id = 'game/one';
  const calls = [
    {
      path: '/games?board_type=hex8&offset=0',
      read: () => service.listGames({ board_type: 'hex8', offset: 0 }),
    },
    { path: '/games/game%2Fone', read: () => service.getGame(id) },
    { path: '/games/game%2Fone/state?move_number=0', read: () => service.getStateAtMove(id, 0) },
    {
      path: '/games/game%2Fone/moves?start=2&limit=8&end=7',
      read: () => service.getMoves(id, 2, 7, 8),
    },
    { path: '/games/game%2Fone/choices?move_number=4', read: () => service.getChoices(id, 4) },
    { path: '/stats', read: () => service.getStats() },
  ];

  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    globalThis.fetch = originalFetch;
    jest.useRealTimers();
  });

  it.each(calls)('aborts a stalled GET $path', async ({ path, read }) => {
    const fetchStub = jest.fn().mockReturnValue(new Promise<never>(() => {}));
    globalThis.fetch = fetchStub;
    const fail = jest.fn();
    const done = read().catch(fail);

    await jest.advanceTimersByTimeAsync(29_999);
    expect(fail).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(1);
    expect(fail).toHaveBeenCalledWith(new Error('Replay request timed out.'));
    expect(fetchStub).toHaveBeenCalledTimes(1);
    expect(fetchStub).toHaveBeenCalledWith(root + path, {
      signal: expect.objectContaining({ aborted: true }),
    });
    await done;
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps one deadline through the response body and allows a subsequent read', async () => {
    const slowBody = jest.fn().mockReturnValue(new Promise<never>(() => {}));
    const page = { games: [], total: 0, page: 1, pageSize: 10, hasMore: false };
    const send = jest
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => setTimeout(() => resolve({ ok: true, json: slowBody }), 20_000))
      )
      .mockResolvedValueOnce({ ok: true, json: async () => page });
    globalThis.fetch = send;
    const fail = jest.fn();
    const done = service.listGames().catch(fail);
    await jest.advanceTimersByTimeAsync(29_999);
    expect(slowBody).toHaveBeenCalledTimes(1);
    expect(fail).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(1);
    expect(fail).toHaveBeenCalledWith(new Error('Replay request timed out.'));
    await done;
    await expect(service.listGames()).resolves.toEqual(page);
    expect(send.mock.calls[0][1].signal.aborted).toBe(true);
    expect(send.mock.calls[1][1].signal.aborted).toBe(false);
    expect(jest.getTimerCount()).toBe(0);
  });

  it.each(calls.slice(1, 5))('keeps game-specific 404 errors at $path', async ({ read }) => {
    globalThis.fetch = jest.fn().mockResolvedValue({ ok: false, status: 404 });
    await expect(read()).rejects.toThrow('Game game/one not found');
    expect(jest.getTimerCount()).toBe(0);
  });

  it('preserves HTTP errors and clears their timers', async () => {
    globalThis.fetch = jest
      .fn()
      .mockResolvedValue({ ok: false, status: 503, statusText: 'Unavailable' });
    await expect(service.getStats()).rejects.toThrow('Failed to get stats: 503 Unavailable');
    await expect(service.listGames()).rejects.toThrow('Failed to list games: 503 Unavailable');
    expect(jest.getTimerCount()).toBe(0);
  });
});
