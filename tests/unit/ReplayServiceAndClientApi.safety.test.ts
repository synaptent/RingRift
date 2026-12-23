import axios from 'axios';
import { ReplayService, adaptHistoryToGameRecord } from '../../src/client/services/ReplayService';
import type { GameDetailsResponse, GameHistoryResponse } from '../../src/client/services/api';

describe('ReplayService safety regressions', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  it('strips trailing slashes on explicit constructor aiServiceUrl instead of emitting //api/replay', async () => {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ games: [], total: 0, page: 1, pageSize: 20, hasMore: false }),
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const svc = new ReplayService('http://localhost:8001///');
    await svc.listGames();

    expect(fetchMock).toHaveBeenCalledWith(
      'http://localhost:8001/api/replay/games',
      expect.anything()
    );
  });

  it('rejects negative or non-integer moveNumber in getStateAtMove before making an HTTP request', async () => {
    const fetchMock = jest.fn();
    global.fetch = fetchMock as unknown as typeof fetch;

    const svc = new ReplayService('http://localhost:8001');
    await expect(svc.getStateAtMove('game-1', -1)).rejects.toThrow(
      'Invalid replay position for the requested move.'
    );
    await expect(svc.getStateAtMove('game-1', 1.5)).rejects.toThrow(
      'Invalid replay position for the requested move.'
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('throws clear validation error when getStateAtMove response omits gameState or board', async () => {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ moveNumber: 0, totalMoves: 2, gameState: null }),
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const svc = new ReplayService('http://localhost:8001');
    await expect(svc.getStateAtMove('game-1', 0)).rejects.toThrow(
      'Invalid replay position for the requested move.'
    );
  });

  it('clamps invalid timestamps in adaptHistoryToGameRecord to 0ms instead of NaN', () => {
    const history: GameHistoryResponse = {
      gameId: 'g-1',
      moves: [],
      totalMoves: 0,
    };
    const details: GameDetailsResponse = {
      id: 'g-1',
      status: 'completed',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: false,
      allowSpectators: true,
      players: [{ id: 'p1', username: 'alice', rating: 1200, playerNumber: 1 }],
      winner: null,
      createdAt: 'not-a-date',
      updatedAt: 'not-a-date',
      startedAt: 'not-a-date',
      endedAt: 'also-invalid',
      moveCount: 0,
    };

    const { record } = adaptHistoryToGameRecord(history, details);
    expect(Number.isFinite(record.totalDurationMs)).toBe(true);
    expect(record.totalDurationMs).toBe(0);
  });
});

describe('client api.ts safety regressions', () => {
  afterEach(() => {
    jest.resetModules();
    jest.restoreAllMocks();
  });

  it('avoids NaN/Infinity page and totalPages when pagination.limit is 0 in gameApi.getGames', async () => {
    let gameApi!: typeof import('../../src/client/services/api').gameApi;
    let apiClient!: typeof import('../../src/client/services/api').default;

    jest.isolateModules(() => {
      const mod =
        require('../../src/client/services/api') as typeof import('../../src/client/services/api');
      gameApi = mod.gameApi;
      apiClient = mod.default;
    });

    jest.spyOn(apiClient, 'get').mockResolvedValueOnce({
      data: {
        data: {
          games: [],
          pagination: { offset: 0, total: 0, limit: 0 },
        },
      },
    } as never);

    const res = await gameApi.getGames();
    expect(Number.isFinite(res.page)).toBe(true);
    expect(Number.isFinite(res.totalPages)).toBe(true);
    expect(res.page).toBe(1);
    expect(res.totalPages).toBe(0);
  });

  it('encodes special characters in gameId/inviteCode/userId path segments', async () => {
    let gameApi!: typeof import('../../src/client/services/api').gameApi;
    let userApi!: typeof import('../../src/client/services/api').userApi;
    let apiClient!: typeof import('../../src/client/services/api').default;

    jest.isolateModules(() => {
      const mod =
        require('../../src/client/services/api') as typeof import('../../src/client/services/api');
      gameApi = mod.gameApi;
      userApi = mod.userApi;
      apiClient = mod.default;
    });

    const getSpy = jest.spyOn(apiClient, 'get').mockResolvedValue({
      data: { data: { game: { id: 'abc' }, games: [], user: {} } },
    } as never);

    await gameApi.getGame('id/with?query#frag');
    await userApi.getPublicProfile('user/1?x=2');

    expect(getSpy).toHaveBeenNthCalledWith(1, '/games/id%2Fwith%3Fquery%23frag');
    expect(getSpy).toHaveBeenNthCalledWith(2, '/users/user%2F1%3Fx%3D2/public-profile');
  });

  it('handles 401 errors safely when error.config is undefined without crashing with TypeError', async () => {
    let apiClient!: typeof import('../../src/client/services/api').default;

    jest.isolateModules(() => {
      const mod =
        require('../../src/client/services/api') as typeof import('../../src/client/services/api');
      apiClient = mod.default;
    });

    const handlers = (
      apiClient.interceptors.response as unknown as {
        handlers: Array<{ rejected?: (err: unknown) => Promise<unknown> }>;
      }
    ).handlers;
    const rejected = handlers[0]?.rejected;
    expect(rejected).toBeDefined();

    const syntheticErr = { response: { status: 401 } };
    await expect(rejected?.(syntheticErr)).rejects.toBe(syntheticErr);
    expect(axios).toBeDefined();
  });
});
