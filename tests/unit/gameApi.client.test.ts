/**
 * Unit tests for the client-side game API service
 *
 * Tests the following client methods:
 * - gameApi.getGameHistory(gameId)
 * - gameApi.getGameDetails(gameId)
 * - gameApi.getUserGames(userId, options)
 */

import axios from 'axios';

// Mock axios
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
    defaults: {
      headers: {
        common: {},
      },
    },
  };

  return {
    create: jest.fn(() => mockAxiosInstance),
    default: mockAxiosInstance,
  };
});

// Mock localStorage
const mockLocalStorage = {
  getItem: jest.fn(),
  setItem: jest.fn(),
  removeItem: jest.fn(),
  clear: jest.fn(),
};
Object.defineProperty(global, 'localStorage', { value: mockLocalStorage });

// Import after mocks are set up
import { gameApi, GameHistoryResponse, UserGamesResponse } from '../../src/client/services/api';

// Get the mocked axios instance
const mockedAxios = axios.create() as jest.Mocked<typeof axios>;

describe('Client Game API Service', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockLocalStorage.getItem.mockReturnValue('mock-token');
  });

  it('forwards the same replay read lifetime signal to both requests', async () => {
    const { signal } = new AbortController();
    mockedAxios.get
      .mockResolvedValueOnce({ data: { data: { gameId: 'game-1', moves: [], totalMoves: 0 } } })
      .mockResolvedValueOnce({ data: { data: { game: { id: 'game-1', moves: [] } } } });
    await gameApi.getGameHistory('game-1', signal);
    await gameApi.getGameDetails('game-1', signal);
    expect(
      mockedAxios.get.mock.calls.map(([path, options]) => [path, options?.signal === signal])
    ).toEqual([
      ['/games/game-1/history', true],
      ['/games/game-1', true],
    ]);
  });

  describe('createGame', () => {
    const request = {
      boardType: 'square8',
      maxPlayers: 2,
      isRated: false,
      isPrivate: true,
      timeControl: { initialTime: 900, increment: 10, type: 'rapid' },
    } as const;

    it.each(['c123456789012345678901234', '31f982d9-26b4-4686-8c27-387104dd731c'])(
      'preserves the confirmed game with id %s',
      async (id) => {
        const game = { ...request, id, status: 'waiting' };
        mockedAxios.post.mockResolvedValueOnce({ data: { success: true, data: { game } } });
        await expect(gameApi.createGame(request)).resolves.toEqual(game);
        expect(mockedAxios.post).toHaveBeenCalledWith('/games', request, { timeout: 30_000 });
        expect(mockedAxios.post).toHaveBeenCalledTimes(1);
      }
    );

    it.each([
      null,
      {},
      { data: {} },
      { data: { game: null } },
      { data: { game: {} } },
      { success: false, data: { game: { id: 'game-123' } } },
      { error: { code: 'STALE' }, data: { game: { id: 'game-123' } } },
      { success: true, error: 'failed', data: { game: { id: 'game-123' } } },
      { success: 'false', data: { game: { id: 'game-123' } } },
      ...[
        null,
        123,
        '',
        '   ',
        'ab',
        'a'.repeat(65),
        'abc/xyz',
        'abc?xyz',
        'abc#xyz',
        'abc%2Fxyz',
      ].map((id) => ({
        data: { game: { id } },
      })),
    ])('refuses an unconfirmed creation without retrying the POST (case %#)', async (body) => {
      mockedAxios.post.mockResolvedValueOnce({ data: body });
      await expect(gameApi.createGame(request)).rejects.toThrow(/could not confirm/i);
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    });
  });

  describe('game list responses', () => {
    const room = { id: 'waiting-seat', status: 'waiting' };
    const page = { games: [room], pagination: { total: 1, limit: 20, offset: 0, hasMore: false } };
    const failure = 'Could not load the game list. Please try again.';

    it.each([
      ['public rooms', () => gameApi.getAvailableGames()],
      ['private rooms', () => gameApi.getGames({ status: 'waiting' })],
      ['Resume links', () => gameApi.getUserGames('u1', { status: 'active' })],
      ['completed games', () => gameApi.getUserGames('u1', { status: 'completed' })],
    ] as const)('does not publish %s from a failed HTTP 200 reply', async (_, read) => {
      for (const body of [
        { success: false, data: page },
        { success: false, data: { games: [] } },
        { success: 'false', data: page },
        { error: { message: 'private detail' }, data: page },
        { success: true, data: { games: 'unreadable' } },
        '<html>Sign in again</html>',
      ]) {
        mockedAxios.get.mockResolvedValueOnce({ data: body });
        await expect(read()).rejects.toThrow(failure);
      }
    });

    it.each([
      {},
      { success: true },
      { success: true, data: { games: null } },
      { data: { games: false } },
    ])(
      'does not turn a missing or invalid public list into an empty lobby (case %#)',
      async (body) => {
        mockedAxios.get.mockResolvedValueOnce({ data: body });
        await expect(gameApi.getAvailableGames()).rejects.toThrow(failure);
      }
    );

    it('keeps a valid empty list distinct from an unsuccessful read', async () => {
      mockedAxios.get.mockResolvedValueOnce({ data: { success: true, data: { games: [] } } });
      await expect(gameApi.getAvailableGames()).resolves.toEqual({ games: [] });
    });

    it.each([
      { success: false, data: { game: room } },
      { error: 'internal detail', data: { game: room } },
      { success: true, data: {} },
      { success: false, ...room },
    ])('rejects failed or incomplete room lookups (case %#)', async (body) => {
      mockedAxios.get.mockResolvedValueOnce({ data: body });
      await expect(gameApi.getGame(room.id)).rejects.toThrow(
        'Could not load the game. Please try again.'
      );
    });

    it('unwraps waiting rooms with legacy page fields in a data envelope', async () => {
      const legacy = { games: [room], total: 1, page: 1, totalPages: 1 };
      mockedAxios.get.mockResolvedValueOnce({ data: { success: true, data: legacy } });
      await expect(gameApi.getGames({ status: 'waiting' })).resolves.toEqual(legacy);
    });
  });

  it('sends the lobby list deadline signal to Axios without serializing it as a filter', async () => {
    const { signal } = new AbortController();
    mockedAxios.get.mockResolvedValue({ data: { data: { games: [] } } });
    await gameApi.getAvailableGames({ signal, boardType: 'hex8', limit: 100 });
    await gameApi.getGames({ signal, status: 'waiting' });
    await gameApi.getUserGames('u1', { signal, status: 'active', limit: 20 });
    const calls = mockedAxios.get.mock.calls;
    expect(calls.map(([, config]) => config?.signal === signal)).toEqual([true, true, true]);
    expect(calls.map(([url, config]) => [url, config?.params])).toEqual([
      ['/games/lobby/available', { boardType: 'hex8', limit: 100 }],
      ['/games', { status: 'waiting' }],
      ['/games/user/u1?limit=20&status=active', undefined],
    ]);
  });

  it('sends the invite write limit signal as transport config with no body', async () => {
    const { signal } = new AbortController();
    const game = { id: 'room' };
    mockedAxios.post.mockResolvedValueOnce({ data: { data: { game } } });
    await expect(gameApi.joinByInvite('abcdefgh', signal)).resolves.toEqual(game);
    expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    const [url, body, config] = mockedAxios.post.mock.calls[0];
    expect(url).toBe('/games/invite/abcdefgh/join');
    expect(body).toBeUndefined();
    expect(config?.signal === signal).toBe(true);
  });

  it('forwards the invite read deadline signal only on the lookup', async () => {
    const { signal } = new AbortController();
    const game = { id: 'game-123' };
    mockedAxios.get.mockResolvedValueOnce({ data: { data: { game } } });
    mockedAxios.post.mockResolvedValueOnce({ data: { data: { game } } });
    await expect(gameApi.getGameByInvite('abcdefgh', signal)).resolves.toEqual(game);
    expect(mockedAxios.get.mock.calls[0]?.[0]).toBe('/games/invite/abcdefgh');
    expect(mockedAxios.get.mock.calls[0]?.[1]?.signal === signal).toBe(true);
    await expect(gameApi.joinByInvite('abcdefgh')).resolves.toEqual(game);
    expect(mockedAxios.post.mock.calls).toEqual([['/games/invite/abcdefgh/join']]);
  });

  describe.each(['lookup', 'join'])('invite response for %s', (stage) => {
    const lookup = stage === 'lookup';
    const send = lookup ? mockedAxios.get : mockedAxios.post;
    const request = () =>
      lookup ? gameApi.getGameByInvite('abcdefgh') : gameApi.joinByInvite('abcdefgh');

    it.each([
      undefined,
      null,
      {},
      { success: true },
      { success: true, data: {} },
      { success: false, error: { message: 'private failure' } },
      { success: false, data: { game: { id: 'expected' } } },
      { error: { code: 'STALE' }, data: { game: { id: 'expected' } } },
      { success: true, error: 'failed', data: { game: { id: 'expected' } } },
      { success: 'true', data: { game: { id: 'expected' } } },
      ...[null, 123, undefined, '', ' ', 'abc/xyz'].map((id) => ({
        success: true,
        data: { game: { id } },
      })),
    ])('rejects a malformed or failed acknowledgement (case %#)', async (body) => {
      send.mockResolvedValueOnce({ data: body });
      await expect(request()).rejects.toThrow(
        lookup ? 'Could not verify the invitation' : 'Could not confirm your seat'
      );
      expect(send).toHaveBeenCalledTimes(1);
      expect(lookup ? mockedAxios.post : mockedAxios.get).not.toHaveBeenCalled();
    });

    it('returns a confirmed room without dropping details', async () => {
      const game = lookup
        ? { id: 'expected', inviteCode: 'abcdefgh', players: [] }
        : { id: 'expected' };
      send.mockResolvedValueOnce({ data: { success: true, data: { game } } });
      await expect(request()).resolves.toEqual(game);
      expect(send).toHaveBeenCalledTimes(1);
    });
  });

  it('passes the waiting detail signal to Axios only when supplied', async () => {
    const { signal } = new AbortController();
    const game = { id: 'room' };
    mockedAxios.get
      .mockResolvedValueOnce({ data: { data: { game } } })
      .mockResolvedValueOnce({ data: game });
    await expect(gameApi.getGame(game.id, signal)).resolves.toEqual(game);
    expect(mockedAxios.get.mock.calls[0]?.[0]).toBe('/games/room');
    expect(mockedAxios.get.mock.calls[0]?.[1]?.signal === signal).toBe(true);
    await expect(gameApi.getGame(game.id)).resolves.toEqual(game);
    expect(mockedAxios.get.mock.calls[1]).toEqual(['/games/room']);
  });

  describe.each(['public', 'invite'])('joined %s room', (route) => {
    const join = () =>
      route === 'invite' ? gameApi.joinByInvite('abcdefgh') : gameApi.joinGame('game-123');

    it.each([
      { player1Id: 'alice', player2Id: 'alice' },
      { player1Id: 'alice', player3: { id: 'alice' } },
      { player1Id: 'alice', player1: { id: 'bob' } },
    ])('rejects inconsistent human seats in a successful POST (case %#)', async (seats) => {
      const game = { id: 'game-123', status: 'waiting', maxPlayers: 4, ...seats };
      mockedAxios.post.mockResolvedValueOnce({ data: { success: true, data: { game } } });
      await expect(join()).rejects.toThrow(/could not confirm your seat/i);
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    });

    it('accepts two computer reservations without human seat IDs', async () => {
      const game = {
        id: 'game-123',
        status: 'active',
        maxPlayers: 4,
        player1Id: 'alice',
        player2Id: 'bob',
        player3Id: null,
        player4Id: null,
        gameState: { aiOpponents: { count: 2 } },
      };
      mockedAxios.post.mockResolvedValueOnce({
        data: { success: true, error: null, data: { game } },
      });
      await expect(join()).resolves.toEqual(game);
    });
  });

  describe('public seat', () => {
    const game = { id: 'game-123', status: 'waiting' };

    it.each([
      game,
      { data: { game } },
      { success: true, data: { game } },
      { error: null, data: { game } },
    ])('preserves the matching room from a confirmed response (case %#)', async (body) => {
      mockedAxios.post.mockResolvedValueOnce({ data: body });
      await expect(gameApi.joinGame(game.id)).resolves.toEqual(game);
      expect(mockedAxios.post.mock.calls).toEqual([['/games/game-123/join']]);
    });

    it.each([
      null,
      {},
      { id: 'another-room' },
      { success: false, id: game.id },
      { ...game, error: 'failed' },
      { error: 'failed', data: { game } },
      { success: true, error: { code: 'STALE' }, data: { game } },
      { success: true, data: { game: { id: 'another-room' } } },
      { success: false, data: { game } },
      { success: 'false', data: { game } },
      { id: game.id, data: { game: null } },
      { id: game.id, data: {} },
    ])('rejects a failed, malformed or unrelated seat without retrying (case %#)', async (body) => {
      mockedAxios.post.mockResolvedValueOnce({ data: body });
      await expect(gameApi.joinGame(game.id)).rejects.toThrow('Could not confirm your seat');
      expect(mockedAxios.post.mock.calls).toEqual([['/games/game-123/join']]);
      expect(mockedAxios.get).not.toHaveBeenCalled();
    });

    it('passes through the server refusal', async () => {
      const full = new Error('Room is full');
      mockedAxios.post.mockRejectedValueOnce(full);
      await expect(gameApi.joinGame(game.id)).rejects.toBe(full);
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    });
  });

  describe.each(['waiting', 'active', undefined] as const)('seat release (%s)', (status) => {
    const url = '/games/game-123/leave';

    afterEach(() => {
      expect(mockedAxios.post.mock.calls).toEqual([
        status ? [url, { expectedStatus: status }] : [url],
      ]);
      expect(mockedAxios.get).not.toHaveBeenCalled();
    });

    it.each([false, 'false', 0, null])('rejects a non-success flag (case %#)', async (success) => {
      mockedAxios.post.mockResolvedValueOnce({ data: { success, message: 'Not accepted' } });
      await expect(gameApi.leaveGame('game-123', status)).rejects.toThrow(/could not confirm/i);
    });

    it.each(
      [
        { message: 'Room is still active' },
        { error: 'Not accepted' },
        { success: true, error: { code: 'GAME_STATUS_CHANGED' } },
        '<html>Sign in</html>',
        'false',
        false,
        null,
        [],
      ].map((body) => ({ body }))
    )('rejects an unconfirmed departure even on HTTP 200 (case %#)', async ({ body }) => {
      mockedAxios.post.mockResolvedValueOnce({ status: 200, data: body });
      await expect(gameApi.leaveGame('game-123', status)).rejects.toThrow(/could not confirm/i);
    });

    it.each([
      {},
      { success: true },
      { success: true, error: null },
      { success: true, data: { winnerId: null } },
      undefined,
      '',
    ])('accepts a hosted or legacy acknowledgment (case %#)', async (data) => {
      mockedAxios.post.mockResolvedValueOnce({ data });
      await expect(gameApi.leaveGame('game-123', status)).resolves.toBeUndefined();
    });

    it('preserves the original status conflict', async () => {
      const conflict = new Error('Game status changed');
      mockedAxios.post.mockRejectedValueOnce(conflict);
      await expect(gameApi.leaveGame('game-123', status)).rejects.toBe(conflict);
    });
  });

  describe('replay read responses', () => {
    const history = { gameId: 'saved', moves: [], totalMoves: 0 };
    const game = { id: 'saved', status: 'completed', maxPlayers: 2, boardType: 'hex8', moves: [] };
    const historyError = 'Could not load the move history. Please try again.';
    const detailsError = 'Could not load the replay details. Please try again.';

    afterEach(() => {
      mockedAxios.get.mockReset();
    });

    it.each([
      { success: false },
      { success: 'true' },
      { success: true, error: { message: 'internal error text' } },
      { error: 'internal error text' },
    ])('rejects a failed HTTP 200 replay read with usable data and %j', async (flags) => {
      mockedAxios.get
        .mockResolvedValueOnce({ data: { ...flags, data: history } })
        .mockResolvedValueOnce({ data: { ...flags, data: { game } } });
      await expect(gameApi.getGameHistory('saved')).rejects.toThrow(new Error(historyError));
      await expect(gameApi.getGameDetails('saved')).rejects.toThrow(new Error(detailsError));
    });

    it.each([null, '<html>error</html>', { success: true, data: {} }])(
      'reports unavailable replay data for %j without returning an empty game',
      async (data) => {
        mockedAxios.get.mockResolvedValueOnce({ data }).mockResolvedValueOnce({ data });
        await expect(gameApi.getGameHistory('saved')).rejects.toThrow(new Error(historyError));
        await expect(gameApi.getGameDetails('saved')).rejects.toThrow(new Error(detailsError));
      }
    );

    it('rejects both parts of another game even when the returned IDs match each other', async () => {
      mockedAxios.get
        .mockResolvedValueOnce({ data: { data: history } })
        .mockResolvedValueOnce({ data: { data: { game } } });
      await expect(gameApi.getGameHistory('other')).rejects.toThrow(historyError);
      await expect(gameApi.getGameDetails('other')).rejects.toThrow(detailsError);
    });

    it.each([undefined, null, 'bad', { length: 0 }])(
      'does not turn invalid moves %j into a completed replay',
      async (moves) => {
        mockedAxios.get
          .mockResolvedValueOnce({ data: { data: { ...history, moves } } })
          .mockResolvedValueOnce({ data: { data: { game: { ...game, moves } } } });
        await expect(gameApi.getGameHistory('saved')).rejects.toThrow(historyError);
        await expect(gameApi.getGameDetails('saved')).rejects.toThrow(detailsError);
      }
    );

    it.each(['abandoned', 'finished'])(
      'requires an explicit move list for a game marked %s',
      async (status) => {
        mockedAxios.get
          .mockResolvedValueOnce({ data: { data: { game: { ...game, status, moves: null } } } })
          .mockResolvedValueOnce({ data: { data: { game: { ...game, status } } } });
        await expect(gameApi.getGameDetails('saved')).rejects.toThrow(detailsError);
        await expect(gameApi.getGameDetails('saved')).resolves.toMatchObject({ moveCount: 0 });
      }
    );

    it('distinguishes a partial history from a real zero-move replay on retry', async () => {
      mockedAxios.get
        .mockResolvedValueOnce({ data: { data: { ...history, totalMoves: 1 } } })
        .mockResolvedValueOnce({ data: { success: true, error: null, data: history } })
        .mockResolvedValueOnce({ data: { data: { game } } });
      await expect(gameApi.getGameHistory('saved')).rejects.toThrow(historyError);
      await expect(gameApi.getGameHistory('saved')).resolves.toEqual(history);
      await expect(gameApi.getGameDetails('saved')).resolves.toMatchObject({
        id: 'saved',
        moveCount: 0,
      });
    });
  });

  describe('getGameHistory', () => {
    it('should fetch game history and return formatted response', async () => {
      const mockResponse: GameHistoryResponse = {
        gameId: 'game-123',
        moves: [
          {
            moveNumber: 1,
            playerId: 'player-1',
            playerName: 'TestPlayer1',
            moveType: 'place_ring',
            moveData: { to: { x: 3, y: 3 }, player: 1 },
            timestamp: '2024-01-15T10:05:30.000Z',
          },
          {
            moveNumber: 2,
            playerId: 'player-2',
            playerName: 'TestPlayer2',
            moveType: 'place_ring',
            moveData: { to: { x: 5, y: 5 }, player: 2 },
            timestamp: '2024-01-15T10:06:00.000Z',
          },
        ],
        totalMoves: 2,
        result: {
          reason: 'timeout',
          winner: 1,
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockResponse },
      });

      const result = await gameApi.getGameHistory('game-123');

      expect(mockedAxios.get).toHaveBeenCalledWith('/games/game-123/history');
      expect(result).toEqual(mockResponse);
      expect(result.moves).toHaveLength(2);
      expect(result.totalMoves).toBe(2);
      expect(result.result).toEqual({ reason: 'timeout', winner: 1 });
    });

    it('should handle empty move history', async () => {
      const mockResponse: GameHistoryResponse = {
        gameId: 'game-123',
        moves: [],
        totalMoves: 0,
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockResponse },
      });

      const result = await gameApi.getGameHistory('game-123');

      expect(result.moves).toHaveLength(0);
      expect(result.totalMoves).toBe(0);
    });

    it('should propagate errors from the API', async () => {
      const mockError = new Error('Network error');
      (mockedAxios.get as jest.Mock).mockRejectedValue(mockError);

      await expect(gameApi.getGameHistory('game-123')).rejects.toThrow('Network error');
    });
  });

  describe('getGameDetails', () => {
    it('should fetch game details and transform response', async () => {
      const mockApiResponse = {
        game: {
          id: 'game-123',
          status: 'active',
          boardType: 'square8',
          maxPlayers: 2,
          isRated: false,
          allowSpectators: true,
          player1: { id: 'player-1', username: 'Player1', rating: 1200 },
          player2: { id: 'player-2', username: 'Player2', rating: 1150 },
          player3: null,
          player4: null,
          winner: null,
          createdAt: '2024-01-15T10:00:00.000Z',
          updatedAt: '2024-01-15T10:30:00.000Z',
          startedAt: '2024-01-15T10:05:00.000Z',
          endedAt: null,
          moves: [{ id: 'move-1' }, { id: 'move-2' }],
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockApiResponse },
      });

      const result = await gameApi.getGameDetails('game-123');

      expect(mockedAxios.get).toHaveBeenCalledWith('/games/game-123');
      expect(result.id).toBe('game-123');
      expect(result.status).toBe('active');
      expect(result.boardType).toBe('square8');
      expect(result.players).toHaveLength(2);
      expect(result.moveCount).toBe(2);
    });

    it('should handle games with all 4 players', async () => {
      const mockApiResponse = {
        game: {
          id: 'game-456',
          status: 'active',
          boardType: 'hexagonal',
          maxPlayers: 4,
          isRated: true,
          allowSpectators: false,
          player1: { id: 'p1', username: 'Player1', rating: 1200 },
          player2: { id: 'p2', username: 'Player2', rating: 1150 },
          player3: { id: 'p3', username: 'Player3', rating: 1300 },
          player4: { id: 'p4', username: 'Player4', rating: 1100 },
          winner: null,
          createdAt: '2024-01-15T10:00:00.000Z',
          updatedAt: '2024-01-15T10:30:00.000Z',
          startedAt: '2024-01-15T10:05:00.000Z',
          endedAt: null,
          moves: [],
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockApiResponse },
      });

      const result = await gameApi.getGameDetails('game-456');

      expect(result.players).toHaveLength(4);
      expect(result.maxPlayers).toBe(4);
    });

    it('should handle completed games with winner', async () => {
      const mockApiResponse = {
        game: {
          id: 'game-789',
          status: 'completed',
          boardType: 'square8',
          maxPlayers: 2,
          isRated: true,
          allowSpectators: true,
          player1: { id: 'player-1', username: 'Winner', rating: 1220 },
          player2: { id: 'player-2', username: 'Loser', rating: 1130 },
          player3: null,
          player4: null,
          winner: { id: 'player-1', username: 'Winner' },
          createdAt: '2024-01-15T10:00:00.000Z',
          updatedAt: '2024-01-15T11:00:00.000Z',
          startedAt: '2024-01-15T10:05:00.000Z',
          endedAt: '2024-01-15T11:00:00.000Z',
          moves: Array(50).fill({ id: 'move' }),
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockApiResponse },
      });

      const result = await gameApi.getGameDetails('game-789');

      expect(result.status).toBe('completed');
      expect(result.winner).toEqual({ id: 'player-1', username: 'Winner' });
      expect(result.endedAt).toBe('2024-01-15T11:00:00.000Z');
      expect(result.moveCount).toBe(50);
    });
  });

  describe('getUserGames', () => {
    it('should fetch user games with default options', async () => {
      const mockResponse: UserGamesResponse = {
        games: [
          {
            id: 'game-1',
            source: 'online_game',
            sourceAvailable: false,
            boardType: 'square8',
            status: 'completed',
            playerCount: 2,
            maxPlayers: 2,
            winnerId: 'user-123',
            winnerName: 'TestUser',
            createdAt: '2024-01-15T10:00:00.000Z',
            endedAt: '2024-01-15T11:00:00.000Z',
            moveCount: 45,
          },
        ],
        pagination: {
          total: 1,
          limit: 10,
          offset: 0,
          hasMore: false,
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockResponse },
      });

      const result = await gameApi.getUserGames('user-123');

      expect(mockedAxios.get).toHaveBeenCalledWith('/games/user/user-123');
      expect(result.games).toHaveLength(1);
      expect(result.games[0]).toMatchObject({ source: 'online_game', sourceAvailable: false });
      expect(result.pagination.total).toBe(1);
    });

    it('should include query parameters when provided', async () => {
      const mockResponse: UserGamesResponse = {
        games: [],
        pagination: {
          total: 50,
          limit: 5,
          offset: 10,
          hasMore: true,
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockResponse },
      });

      const result = await gameApi.getUserGames('user-123', {
        limit: 5,
        offset: 10,
        status: 'completed',
      });

      expect(mockedAxios.get).toHaveBeenCalledWith(
        '/games/user/user-123?limit=5&offset=10&status=completed'
      );
      expect(result.pagination.limit).toBe(5);
      expect(result.pagination.offset).toBe(10);
    });

    it('should handle empty game list', async () => {
      const mockResponse: UserGamesResponse = {
        games: [],
        pagination: {
          total: 0,
          limit: 10,
          offset: 0,
          hasMore: false,
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockResponse },
      });

      const result = await gameApi.getUserGames('new-user');

      expect(result.games).toHaveLength(0);
      expect(result.pagination.total).toBe(0);
      expect(result.pagination.hasMore).toBe(false);
    });

    it('should handle pagination correctly', async () => {
      const mockResponse: UserGamesResponse = {
        games: Array(10)
          .fill(null)
          .map((_, i) => ({
            id: `game-${i}`,
            boardType: 'square8',
            status: 'completed',
            playerCount: 2,
            maxPlayers: 2,
            winnerId: 'user-123',
            winnerName: 'TestUser',
            createdAt: '2024-01-15T10:00:00.000Z',
            endedAt: '2024-01-15T11:00:00.000Z',
            moveCount: 30 + i,
          })),
        pagination: {
          total: 100,
          limit: 10,
          offset: 20,
          hasMore: true, // 30 < 100
        },
      };

      (mockedAxios.get as jest.Mock).mockResolvedValue({
        data: { success: true, data: mockResponse },
      });

      const result = await gameApi.getUserGames('user-123', { limit: 10, offset: 20 });

      expect(result.games).toHaveLength(10);
      expect(result.pagination.total).toBe(100);
      expect(result.pagination.hasMore).toBe(true);
    });
  });

  describe('Type interfaces', () => {
    it('GameHistoryMove should have required fields', () => {
      const move: import('../../src/client/services/api').GameHistoryMove = {
        moveNumber: 1,
        playerId: 'player-1',
        playerName: 'Player',
        moveType: 'place_ring',
        moveData: {},
        timestamp: '2024-01-15T10:00:00.000Z',
      };

      expect(move.moveNumber).toBeDefined();
      expect(move.playerId).toBeDefined();
      expect(move.playerName).toBeDefined();
      expect(move.moveType).toBeDefined();
      expect(move.moveData).toBeDefined();
      expect(move.timestamp).toBeDefined();
    });

    it('GameSummary should have required fields', () => {
      const summary: import('../../src/client/services/api').GameSummary = {
        id: 'game-1',
        boardType: 'square8',
        status: 'active',
        playerCount: 2,
        maxPlayers: 2,
        createdAt: '2024-01-15T10:00:00.000Z',
        moveCount: 10,
      };

      expect(summary.id).toBeDefined();
      expect(summary.boardType).toBeDefined();
      expect(summary.status).toBeDefined();
      expect(summary.playerCount).toBeDefined();
      expect(summary.maxPlayers).toBeDefined();
      expect(summary.createdAt).toBeDefined();
      expect(summary.moveCount).toBeDefined();

      // Optional fields
      expect(summary.winnerId).toBeUndefined();
      expect(summary.winnerName).toBeUndefined();
      expect(summary.endedAt).toBeUndefined();
    });
  });
});
