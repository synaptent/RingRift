/**
 * userApi.getLeaderboard and userApi.getStats must resolve with the inner `data` object of the
 * server reply (`{ success, data }`), never with the envelope. Payload shapes mirror
 * `GET /users/leaderboard` and `GET /users/stats` in `src/server/routes/user.ts`.
 * axios is always mocked; no request leaves the process.
 */

import axios from 'axios';

jest.mock('axios', () => {
  const mockAxiosInstance = {
    get: jest.fn(),
    post: jest.fn(),
    put: jest.fn(),
    delete: jest.fn(),
    interceptors: {
      request: { use: jest.fn() },
      response: { use: jest.fn() },
    },
    defaults: { headers: { common: {} } },
  };
  return {
    create: jest.fn(() => mockAxiosInstance),
    default: mockAxiosInstance,
  };
});

// Mock localStorage
Object.defineProperty(global, 'localStorage', {
  value: { getItem: jest.fn(), setItem: jest.fn(), removeItem: jest.fn(), clear: jest.fn() },
});

import {
  userApi,
  type LeaderboardResponse,
  type UserStatsResponse,
} from '../../src/client/services/api';

// The instance returned by axios.create() is the shared mock the api module captured.
const mockGet = (axios.create() as unknown as { get: jest.Mock }).get;

const leaderboardPayload: LeaderboardResponse = {
  users: [
    {
      id: 'u1',
      username: 'Top',
      rating: 2100,
      gamesPlayed: 100,
      gamesWon: 75,
      rank: 1,
      winRate: 75,
    },
    {
      id: 'u2',
      username: 'Next',
      rating: 1950,
      gamesPlayed: 80,
      gamesWon: 52,
      rank: 2,
      winRate: 65,
    },
  ],
  filters: { boardType: 'all', timePeriod: 'all' },
  pagination: { total: 2, limit: 50, offset: 0, hasMore: false },
};

const statsPayload: UserStatsResponse = {
  stats: {
    rating: 1200,
    gamesPlayed: 10,
    gamesWon: 6,
    gamesLost: 4,
    winRate: 60,
    recentGames: [
      {
        id: 'g1',
        boardType: 'square8',
        status: 'completed',
        winnerId: 'u1',
        endedAt: '2025-01-02T00:00:00.000Z',
        player1Id: 'u1',
        player2Id: 'u2',
        player3Id: null,
        player4Id: null,
      },
    ],
    ratingHistory: [{ date: '2025-01-02T00:00:00.000Z', rating: 1200, change: 20, gameId: 'g1' }],
  },
};

describe('userApi envelope unwrapping', () => {
  beforeEach(() => {
    mockGet.mockReset();
  });

  it('bounded public profile forwards only the supplied signal and unwraps both responses', async () => {
    const profile = { user: { id: 'A' } };
    mockGet.mockResolvedValue({ data: { data: profile } });
    const { signal } = new AbortController();
    expect(await userApi.getPublicProfile('A', signal)).toBe(profile);
    expect(mockGet.mock.calls[0][0]).toBe('/users/A/public-profile');
    expect(mockGet.mock.calls[0][1]?.signal === signal).toBe(true);
    expect(await userApi.getPublicProfile('A')).toBe(profile);
    expect(mockGet.mock.calls[1]).toEqual(['/users/A/public-profile']);
  });

  it('forwards the ranking and player search signals outside the query parameters', async () => {
    mockGet.mockResolvedValue({ data: { data: leaderboardPayload } });
    const { signal } = new AbortController();
    await userApi.getLeaderboard({ limit: 50 }, signal);
    await userApi.searchUsers('player', 10, signal);
    expect(mockGet.mock.calls[0][1].signal).toBe(signal);
    expect(mockGet.mock.calls[1][1].signal).toBe(signal);
    expect(mockGet.mock.calls[0][1].params).toEqual({ limit: 50 });
    expect(mockGet.mock.calls[1][1].params).toEqual({ q: 'player', limit: 10 });
    await userApi.searchUsers('player', 10);
    expect(mockGet.mock.calls[2]).toStrictEqual([
      '/users/search',
      { params: { q: 'player', limit: 10 } },
    ]);
  });

  describe('getLeaderboard', () => {
    it('resolves with the inner payload, not the envelope', async () => {
      const reply = { data: { success: true, data: leaderboardPayload } };
      mockGet.mockResolvedValue(reply);

      const result = await userApi.getLeaderboard();

      expect(result).toBe(leaderboardPayload);
      expect(result).not.toBe(reply.data);
      expect(mockGet).toHaveBeenCalledTimes(1);
    });

    it('sends limit and offset as query params on /users/leaderboard', async () => {
      mockGet.mockResolvedValue({ data: { success: true, data: leaderboardPayload } });

      await userApi.getLeaderboard({ limit: 20, offset: 40 });

      expect(mockGet).toHaveBeenCalledTimes(1);
      expect(mockGet).toHaveBeenCalledWith('/users/leaderboard', {
        params: { limit: 20, offset: 40 },
      });
    });

    it('sends the board and period filters the server reads', async () => {
      mockGet.mockResolvedValue({ data: { success: true, data: leaderboardPayload } });

      await userApi.getLeaderboard({ boardType: 'hex8', timePeriod: 'week' });

      expect(mockGet).toHaveBeenCalledTimes(1);
      expect(mockGet).toHaveBeenCalledWith('/users/leaderboard', {
        params: { boardType: 'hex8', timePeriod: 'week' },
      });
    });

    it('sends undefined params when called with none', async () => {
      mockGet.mockResolvedValue({ data: { success: true, data: leaderboardPayload } });

      await userApi.getLeaderboard();

      expect(mockGet).toHaveBeenCalledTimes(1);
      expect(mockGet).toHaveBeenCalledWith('/users/leaderboard', { params: undefined });
    });

    it.each([
      ['missing', { success: true }, undefined],
      ['null', { success: true, data: null }, null],
    ])('resolves with %s data as is, never the envelope', async (_name, body, expected) => {
      mockGet.mockResolvedValue({ data: body });

      const result = await userApi.getLeaderboard();

      expect(result).toBe(expected);
      expect(result).not.toBe(body);
      expect(mockGet).toHaveBeenCalledTimes(1);
    });

    it('propagates a rejection by identity', async () => {
      const failure = new Error('Network Error');
      mockGet.mockRejectedValue(failure);

      await expect(userApi.getLeaderboard()).rejects.toBe(failure);
      expect(mockGet).toHaveBeenCalledTimes(1);
    });
  });

  describe('getStats', () => {
    it('resolves with the inner payload, not the envelope', async () => {
      const reply = { data: { success: true, data: statsPayload } };
      mockGet.mockResolvedValue(reply);

      const result = await userApi.getStats();

      expect(result).toBe(statsPayload);
      expect(result.stats.ratingHistory).toEqual(statsPayload.stats.ratingHistory);
      expect(result).not.toBe(reply.data);
      expect(mockGet).toHaveBeenCalledTimes(1);
    });

    it.each([
      { success: false },
      { success: 'true' },
      {},
      { success: true, error: { code: 'OFFLINE' } },
    ])('does not present ratings from an unconfirmed stats reply %p', async (body) => {
      mockGet.mockResolvedValueOnce({ data: { ...body, data: statsPayload } });
      await expect(userApi.getStats()).rejects.toThrow(/could not load rating history/i);
    });

    it('requests /users/stats with no params argument', async () => {
      mockGet.mockResolvedValue({ data: { success: true, data: statsPayload } });

      await userApi.getStats();

      expect(mockGet).toHaveBeenCalledTimes(1);
      expect(mockGet).toHaveBeenCalledWith('/users/stats');
    });

    it.each([
      ['missing', { success: true }, undefined],
      ['null', { success: true, data: null }, null],
    ])('resolves with %s data as is, never the envelope', async (_name, body, expected) => {
      mockGet.mockResolvedValue({ data: body });

      const result = await userApi.getStats();

      expect(result).toBe(expected);
      expect(result).not.toBe(body);
      expect(mockGet).toHaveBeenCalledTimes(1);
    });

    it('propagates a rejection by identity', async () => {
      const failure = new Error('Bad Gateway');
      mockGet.mockRejectedValue(failure);

      await expect(userApi.getStats()).rejects.toBe(failure);
      expect(mockGet).toHaveBeenCalledTimes(1);
    });
  });
});
