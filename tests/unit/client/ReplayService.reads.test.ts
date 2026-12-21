import { ReplayService } from '../../../src/client/services/ReplayService';

describe('replay reads', () => {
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

  describe('archive availability', () => {
    const timeout = Object.getOwnPropertyDescriptor(AbortSignal, 'timeout');
    afterEach(() => {
      if (timeout) Object.defineProperty(AbortSignal, 'timeout', timeout);
      else Reflect.deleteProperty(AbortSignal, 'timeout');
    });

    it('finds a healthy archive when AbortSignal.timeout is missing', async () => {
      Object.defineProperty(AbortSignal, 'timeout', { configurable: true, value: undefined });
      const send = jest.fn().mockResolvedValue({ ok: true });
      globalThis.fetch = send;
      await expect(service.isAvailable()).resolves.toBe(true);
      expect(send).toHaveBeenCalledTimes(1);
      expect(send.mock.calls[0][0]).toBe(root + '/stats');
      expect(send.mock.calls[0][1].method).toBe('GET');
      expect(send.mock.calls[0][1].signal.aborted).toBe(false);
      expect(jest.getTimerCount()).toBe(0);
    });

    it('settles at three seconds despite a transport that ignores abort, then recovers', async () => {
      Object.defineProperty(AbortSignal, 'timeout', {
        configurable: true,
        value: (ms: number) => {
          const controller = new AbortController();
          setTimeout(() => controller.abort(), ms);
          return controller.signal;
        },
      });
      let resolve!: (response: Response) => void;
      const send = jest
        .fn()
        .mockReturnValueOnce(
          new Promise<Response>((done) => {
            resolve = done;
          })
        )
        .mockResolvedValueOnce({ ok: true });
      globalThis.fetch = send;
      const finished = jest.fn();
      const check = service.isAvailable().then(finished);
      await jest.advanceTimersByTimeAsync(2_999);
      expect(finished).not.toHaveBeenCalled();
      expect(send.mock.calls[0][1].signal.aborted).toBe(false);
      await jest.advanceTimersByTimeAsync(1);
      expect(finished).toHaveBeenCalledWith(false);
      expect(send.mock.calls[0][1].signal.aborted).toBe(true);
      await check;
      await expect(service.isAvailable()).resolves.toBe(true);
      resolve({ ok: true } as Response);
      await jest.advanceTimersByTimeAsync(0);
      expect(finished).toHaveBeenCalledTimes(1);
      expect(jest.getTimerCount()).toBe(0);
    });

    it('keeps unconfigured, HTTP and network failures unavailable without retries', async () => {
      const send = jest
        .fn()
        .mockResolvedValueOnce({ ok: false })
        .mockRejectedValueOnce(new Error('offline'));
      globalThis.fetch = send;
      await expect(new ReplayService('').isAvailable()).resolves.toBe(false);
      expect(send).not.toHaveBeenCalled();
      await expect(service.isAvailable()).resolves.toBe(false);
      await expect(service.isAvailable()).resolves.toBe(false);
      expect(send).toHaveBeenCalledTimes(2);
      expect(jest.getTimerCount()).toBe(0);
    });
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

  describe('archive response identity', () => {
    function respond(payload: unknown) {
      globalThis.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => payload });
    }
    const gameState = {
      id: 'original-engine-id',
      board: {
        type: 'square8',
        size: 8,
        stacks: {},
        markers: {},
        collapsedSpaces: {},
        territories: {},
      },
      createdAt: '2026-01-01T00:00:00Z',
      lastMoveAt: '2026-01-01T00:00:00Z',
      moveHistory: [],
    };

    it.each([
      null,
      { gameId: 'another', totalMoves: 1 },
      { gameId: id },
      { gameId: id, totalMoves: -1 },
      { gameId: id, totalMoves: 2.5 },
      { gameId: id, totalMoves: 2 ** 53 },
    ])('rejects mismatched or invalid metadata %j', async (payload) => {
      respond(payload);
      await expect(service.getGame(id)).rejects.toThrow(/replay metadata/i);
      expect(jest.getTimerCount()).toBe(0);
    });

    it('accepts matching metadata for an empty replay', async () => {
      const data = { gameId: id, totalMoves: 0 };
      respond(data);
      await expect(service.getGame(id)).resolves.toEqual(data);
    });

    it.each([
      [2, 1, 3],
      [2, 2, 1],
      [0, 0, -1],
      [2, 2, 2.5],
      [2, 2, undefined],
      [2, 2, 2 ** 53],
      [-1, -1, 3],
      [1.5, 1.5, 3],
    ] as const)(
      'rejects request %s paired with move %s of %s',
      async (requested, moveNumber, totalMoves) => {
        respond({ moveNumber, totalMoves, gameState });
        await expect(service.getStateAtMove(id, requested)).rejects.toThrow(/replay position/i);
        expect(jest.getTimerCount()).toBe(0);
      }
    );

    it.each([0, 3])(
      'accepts matching move %i despite an independent engine ID',
      async (moveNumber) => {
        respond({ moveNumber, totalMoves: 3, gameState });
        const result = await service.getStateAtMove(id, moveNumber);
        expect(result.moveNumber).toBe(moveNumber);
        expect(result.gameState.id).toBe(gameState.id);
        expect(result.gameState.createdAt).toEqual(new Date(gameState.createdAt));
        expect(result.gameState.board.stacks).toBeInstanceOf(Map);
      }
    );
  });
});
