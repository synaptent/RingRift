/**
 * What the server answers to each socket event when something is wrong: the
 * complete error message and the metric, for every event a browser can send.
 * `connectionState`, `missingPlayers` and `errorPaths` cover the successful ways.
 */

import { randomUUID } from 'node:crypto';
import { GameSaveError } from '../../src/server/game/GameSaveError';
import { WebSocketServer } from '../../src/server/websocket/server';

/** A class whose instances are what `make` returns. */
function mockClass(make: () => object) {
  return function () {
    return make();
  };
}

const mockFindGame = jest.fn();
const mockFindUser = jest.fn();
const mockDatabase = jest.fn();
jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockDatabase(),
}));

const mockGetSession = jest.fn();
const mockGetOrCreateSession = jest.fn();
const mockWithGameLock = jest.fn();
jest.mock('../../src/server/game/GameSessionManager', () => ({
  GameSessionManager: mockClass(() => ({
    getSession: mockGetSession,
    getOrCreateSession: mockGetOrCreateSession,
    withGameLock: mockWithGameLock,
    shutdown: async () => undefined,
  })),
}));

const mockQueue = { addToQueue: jest.fn(), removeFromQueue: jest.fn() };
jest.mock('../../src/server/services/PersistentMatchmakingService', () => ({
  PersistentMatchmakingService: mockClass(() => ({
    ...mockQueue,
    shutdown: async () => undefined,
  })),
}));

const mockLimits = { chat: jest.fn(), matchmaking: jest.fn(), diagnostic: jest.fn() };
jest.mock('../../src/server/websocket/rateLimits', () => ({
  ...jest.requireActual('../../src/server/websocket/rateLimits'),
  checkChatRateLimit: () => mockLimits.chat(),
  checkMatchmakingRateLimit: () => mockLimits.matchmaking(),
  checkDiagnosticRateLimit: () => mockLimits.diagnostic(),
}));

const mockRematches = {
  createRematchRequest: jest.fn(),
  acceptRematch: jest.fn(),
  declineRematch: jest.fn(),
};
jest.mock('../../src/server/services/RematchService', () => ({
  getRematchService: () => mockRematches,
}));

const mockMoveRejected = jest.fn();
jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    incWebSocketConnections: jest.fn(),
    decWebSocketConnections: jest.fn(),
    recordMoveRejected: (why: string) => mockMoveRejected(why),
  }),
}));

const mockRoomEmit = jest.fn();
let mockConnect: (socket: unknown) => void;
jest.mock('socket.io', () => ({
  Server: mockClass(() => ({
    use: jest.fn(),
    on: (_event: string, handler: typeof mockConnect) => {
      mockConnect = handler;
    },
    to: (room: string) => ({
      emit: (...message: unknown[]) => mockRoomEmit(room, ...message),
    }),
    sockets: { adapter: { rooms: new Map() }, sockets: new Map() },
    close: async (done: () => void) => done(),
  })),
}));

const GAME = 'game-1';
const USER = 'user-1';
const MOVE = { gameId: GAME, move: { moveType: 'place_ring', position: { to: { x: 1, y: 1 } } } };
const MOVE_ID = { gameId: GAME, moveId: 'move-1' };
const SEARCH = {
  preferences: {
    boardType: 'square8',
    ratingRange: { min: 1000, max: 1400 },
    timeControl: { min: 300, max: 900 },
  },
};

interface TestSocket {
  id: string;
  userId?: string;
  gameId?: string;
  connected: boolean;
  handlers: Map<string, (data?: unknown) => unknown>;
  emit: jest.Mock;
  join: jest.Mock;
  leave: jest.Mock;
}

let server: WebSocketServer;
let socket: TestSocket;
let listening: string[];

function connect(extra: Partial<TestSocket> = {}) {
  const handlers: TestSocket['handlers'] = new Map();
  socket = {
    id: 'socket-1',
    userId: USER,
    gameId: GAME,
    connected: true,
    handlers,
    emit: jest.fn(),
    join: jest.fn(),
    leave: jest.fn(),
    ...extra,
  };
  listening = [];
  const on = (event: string, handler: (data?: unknown) => unknown) => {
    listening.push(event);
    handlers.set(event, handler);
  };
  mockConnect(Object.assign(socket, { username: 'Ann', rooms: new Set([socket.gameId]), on }));
}

const send = async (event: string, data?: unknown) => socket.handlers.get(event)?.(data);

/** The errors sent to this socket, as [code, message, event, rematch request]. */
const errors = () =>
  socket.emit.mock.calls
    .filter(([event]) => event === 'error')
    .map(([, { type, code, message, event, rematchRequestId, ...rest }]) => {
      expect({ type, rest }).toEqual({ type: 'error', rest: {} });
      return rematchRequestId === undefined
        ? [code, message, event]
        : [code, message, event, rematchRequestId];
    });

beforeEach(() => {
  jest.resetAllMocks();
  mockDatabase.mockReturnValue({
    game: { findUnique: mockFindGame },
    user: { findUnique: mockFindUser },
  });
  mockWithGameLock.mockImplementation((_id: string, work: () => Promise<unknown>) => work());
  for (const limit of Object.values(mockLimits)) limit.mockReturnValue(true);
  server = new WebSocketServer({} as never);
  connect();
});

afterEach(() => server.shutdown());

it('listens once to each event', () => {
  expect([...listening].sort()).toEqual([
    'ai_fallback_response',
    'chat_message',
    'diagnostic:ping',
    'disconnect',
    'join_game',
    'leave_game',
    'lobby:subscribe',
    'lobby:unsubscribe',
    'matchmaking:join',
    'matchmaking:leave',
    'player_choice_response',
    'player_move',
    'player_move_by_id',
    'rematch_request',
    'rematch_respond',
  ]);
});

it.each([
  'join_game',
  'leave_game',
  'matchmaking:join',
  'player_move',
  'player_move_by_id',
  'chat_message',
  'diagnostic:ping',
  'player_choice_response',
  'rematch_request',
  'rematch_respond',
])('%s without its data is an invalid payload', async (event) => {
  await send(event, {});
  expect(errors()).toEqual([['INVALID_PAYLOAD', 'Invalid payload', event]]);
  expect(mockMoveRejected).not.toHaveBeenCalled();
});

describe('joining and leaving a game', () => {
  it.each([
    ['Game not found', 'GAME_NOT_FOUND', 'Game not found'],
    ['Access denied', 'ACCESS_DENIED', 'You are not allowed to join this game'],
    ['Lost', 'INTERNAL_ERROR', 'Failed to join game'],
  ])('join_game: %s', async (reason, code, message) => {
    mockFindGame.mockRejectedValue(new Error(reason));
    await send('join_game', { gameId: GAME });
    expect(errors()).toEqual([[code, message, 'join_game']]);
  });

  it('leave_game', async () => {
    socket.leave.mockImplementation(() => {
      throw new Error('Lost');
    });
    const { gameRooms } = server as unknown as { gameRooms: Map<string, Set<string>> };
    gameRooms.set(GAME, new Set([socket.id]));
    await send('leave_game', { gameId: GAME });
    expect(errors()).toEqual([['INTERNAL_ERROR', 'Failed to leave game', 'leave_game']]);
  });
});

describe('the lobby', () => {
  it.each([
    [USER, 2],
    [undefined, 1],
  ])('user %s enters and leaves %i rooms', async (userId, rooms) => {
    connect({ userId });
    await send('lobby:subscribe');
    await send('lobby:unsubscribe');
    expect(socket.join).toHaveBeenCalledTimes(rooms);
    expect(socket.join.mock.calls).toEqual(socket.leave.mock.calls);
    expect(socket.join).toHaveBeenCalledWith('lobby');
  });
});

describe('looking for an opponent', () => {
  const search = () => send('matchmaking:join', SEARCH);
  const queuedWith = (rating: number) =>
    expect(mockQueue.addToQueue.mock.calls).toEqual([
      [USER, 'socket-1', SEARCH.preferences, rating],
    ]);

  it('needs a signed-in user', async () => {
    connect({ userId: undefined });
    await search();
    await send('matchmaking:leave');
    expect(errors()).toEqual([
      ['ACCESS_DENIED', 'Authentication required to join matchmaking', 'matchmaking:join'],
    ]);
    expect(mockQueue.removeFromQueue).not.toHaveBeenCalled();
  });

  it('stops at the limit', async () => {
    mockLimits.matchmaking.mockReturnValue(false);
    await search();
    expect(errors()).toEqual([
      [
        'RATE_LIMITED',
        'Too many matchmaking attempts. Please wait before trying again.',
        'matchmaking:join',
      ],
    ]);
    expect(mockQueue.addToQueue).not.toHaveBeenCalled();
  });

  it.each([
    [{ rating: 1510 }, 1510],
    [{ rating: NaN }, 1200],
    [null, 1200],
  ])('the account %j is queued with the rating %i', async (user, rating) => {
    mockFindUser.mockResolvedValue(user);
    await search();
    queuedWith(rating);
    expect(errors()).toEqual([]);
  });

  it('uses the normal rating when the database is missing or fails', async () => {
    mockDatabase.mockReturnValueOnce(null);
    await search();
    queuedWith(1200);
    mockQueue.addToQueue.mockClear();
    mockFindUser.mockRejectedValue(new Error('Lost'));
    await search();
    queuedWith(1200);
  });

  it('uses the normal rating when the database takes longer than five seconds', async () => {
    jest.useFakeTimers();
    try {
      mockFindUser.mockReturnValue(new Promise(() => {}));
      const searching = search();
      await jest.advanceTimersByTimeAsync(4999);
      expect(mockQueue.addToQueue).not.toHaveBeenCalled();
      await jest.advanceTimersByTimeAsync(1);
      await searching;
      queuedWith(1200);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each([
    ['leaves the queue', () => send('matchmaking:leave')],
    ['searches again', () => send('matchmaking:join', { ...SEARCH, again: mockFindUser() })],
    ['loses the connection', async () => void (socket.connected = false)],
  ])('forgets a search when the player %s before the rating is known', async (what, meanwhile) => {
    let answer!: (user: { rating: number }) => void;
    mockFindUser.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    const first = search();
    await new Promise(setImmediate);
    await meanwhile();
    answer({ rating: 1900 });
    await first;
    expect(mockQueue.addToQueue).toHaveBeenCalledTimes(what === 'searches again' ? 1 : 0);
    expect(mockQueue.addToQueue).not.toHaveBeenCalledWith(
      USER,
      'socket-1',
      SEARCH.preferences,
      1900
    );
  });

  it('reports a queue that fails', async () => {
    mockQueue.addToQueue.mockRejectedValue(new Error('Lost'));
    mockQueue.removeFromQueue.mockRejectedValue(new Error('Lost'));
    await search();
    await send('matchmaking:leave');
    expect(errors()).toEqual([
      ['INTERNAL_ERROR', 'Failed to join matchmaking queue', 'matchmaking:join'],
      ['INTERNAL_ERROR', 'Queue cancellation could not be confirmed.', 'matchmaking:leave'],
    ]);
  });
});

describe('an offer to continue without the computer player', () => {
  const EVENT = 'ai_fallback_response';
  const answer = { gameId: GAME, offerId: randomUUID(), action: 'retry' };

  it.each([
    ['incomplete data', {}, { gameId: GAME }],
    ['no user', { userId: undefined }, answer],
    ['another game', { gameId: 'game-2' }, answer],
  ])('refuses %s', async (_what, who, data) => {
    connect(who);
    await send(EVENT, data);
    expect(errors()).toEqual([['ACCESS_DENIED', 'Invalid opponent response', EVENT]]);
  });

  it('tells whether the offer still stands', async () => {
    const respondToAIFallback = jest.fn().mockResolvedValueOnce(true).mockResolvedValueOnce(false);
    mockGetSession.mockReturnValue({ respondToAIFallback });
    await send(EVENT, answer);
    expect(respondToAIFallback).toHaveBeenCalledWith(USER, answer.offerId, 'retry');
    expect(errors()).toEqual([]);
    await send(EVENT, answer);
    mockGetSession.mockReturnValue(undefined);
    await send(EVENT, answer);
    const gone = ['ACCESS_DENIED', 'Opponent offer expired or unavailable', EVENT];
    expect(errors()).toEqual([gone, gone]);
  });

  it('reports a failure', async () => {
    mockWithGameLock.mockRejectedValue(new Error('Lost'));
    await send(EVENT, answer);
    expect(errors()).toEqual([['INTERNAL_ERROR', 'Unable to resume AI turn', EVENT]]);
  });
});

describe('a refused move', () => {
  const NOT_ALLOWED = 'You are not allowed to make moves in this game';
  const ILLEGAL = {
    player_move: 'Move was not valid in the current game state',
    player_move_by_id: 'Move selection was not valid in the current game state',
  };
  const NO_DATABASE = {
    player_move: 'Unable to process move',
    player_move_by_id: 'Unable to process move selection',
  };

  describe.each(['player_move', 'player_move_by_id'] as const)('%s', (event) => {
    const move = () => send(event, event === 'player_move' ? MOVE : MOVE_ID);

    it.each([
      ['Database not available', 'db_unavailable', 'INTERNAL_ERROR', NO_DATABASE[event]],
      ['Game not found', 'game_not_found', 'GAME_NOT_FOUND', 'Game not found'],
      ['Game is not active', 'game_not_active', 'INTERNAL_ERROR', 'Game is not active'],
      ['Spectators cannot make moves', 'authz', 'ACCESS_DENIED', NOT_ALLOWED],
      ['Current socket user is not a player in this game', 'authz', 'ACCESS_DENIED', NOT_ALLOWED],
      ['Not your turn', 'rules_invalid', 'MOVE_REJECTED', ILLEGAL[event]],
    ])('%s', async (reason, metric, code, message) => {
      mockGetOrCreateSession.mockRejectedValue(new Error(reason));
      await move();
      expect(errors()).toEqual([[code, message, event]]);
      expect(mockMoveRejected.mock.calls).toEqual([[metric]]);
    });

    it.each(['Invalid move position payload', 'Move destination is required'])(
      '%s',
      async (reason) => {
        mockGetOrCreateSession.mockRejectedValue(new Error(reason));
        await move();
        // A move chosen by its number has no position that the player could have sent wrongly.
        const [metric, code, message] =
          event === 'player_move'
            ? ['invalid_payload', 'INVALID_PAYLOAD', 'Invalid move payload']
            : ['rules_invalid', 'MOVE_REJECTED', ILLEGAL[event]];
        expect(errors()).toEqual([[code, message, event]]);
        expect(mockMoveRejected.mock.calls).toEqual([[metric]]);
      }
    );

    it('in another game', async () => {
      connect({ gameId: 'game-2' });
      await move();
      expect(errors()).toEqual([['ACCESS_DENIED', NOT_ALLOWED, event]]);
      expect(mockMoveRejected.mock.calls).toEqual([['authz']]);
    });

    it('says nothing more when the room already knows that saving failed', async () => {
      mockGetOrCreateSession.mockRejectedValue(new GameSaveError());
      await move();
      expect(errors()).toEqual([]);
      expect(mockMoveRejected).not.toHaveBeenCalled();
    });
  });
});

describe('chat and diagnostics', () => {
  it('only takes messages from players in the room', async () => {
    connect({ gameId: 'game-2' });
    await send('chat_message', { gameId: GAME, text: 'Hello' });
    expect(errors()).toEqual([
      ['ACCESS_DENIED', 'You are not allowed to chat in this game', 'chat_message'],
    ]);
  });

  it('reports a message that failed', async () => {
    mockLimits.chat.mockRejectedValue(new Error('Lost'));
    await send('chat_message', { gameId: GAME, text: 'Hello' });
    expect(errors()).toEqual([['INVALID_PAYLOAD', 'Invalid chat message', 'chat_message']]);
  });

  it('answers a ping with its own data and the time of the server', async () => {
    const ping = { timestamp: 5, vu: 'a', sequence: 3 };
    await send('diagnostic:ping', ping);
    await send('diagnostic:ping', { timestamp: 6 });
    const serverTimestamp = expect.any(String);
    expect(socket.emit.mock.calls).toEqual([
      ['diagnostic:pong', { ...ping, serverTimestamp }],
      ['diagnostic:pong', { timestamp: 6, serverTimestamp }],
    ]);
  });

  it('stops too many pings', async () => {
    mockLimits.diagnostic.mockReturnValue(false);
    await send('diagnostic:ping', { timestamp: 5 });
    expect(errors()).toEqual([
      ['RATE_LIMITED', 'Too many diagnostic pings. Please slow down.', 'diagnostic:ping'],
    ]);
  });

  it('reports a ping that failed', async () => {
    socket.emit.mockImplementationOnce(() => {
      throw new Error('Lost');
    });
    await send('diagnostic:ping', { timestamp: 5 });
    expect(errors()).toEqual([
      ['INVALID_PAYLOAD', 'Invalid diagnostic ping payload', 'diagnostic:ping'],
    ]);
  });
});

describe('the answer to a choice', () => {
  const EVENT = 'player_choice_response';
  const answer = { choiceId: 'choice-1', playerNumber: 1, selectedOption: { a: 1 } };
  const handleChoiceResponse = jest.fn();
  const state = {
    gameStatus: 'active',
    spectators: [] as string[],
    players: [{ id: USER, playerNumber: 1, type: 'human' }],
  };
  const play = (extra: Partial<typeof state> = {}) =>
    mockGetSession.mockReturnValue({
      getGameState: () => ({ ...state, ...extra }),
      getInteractionHandler: () => ({ handleChoiceResponse }),
    });
  const NOT_YOURS = ['CHOICE_REJECTED', 'You are not allowed to respond to this choice', EVENT];
  const NOT_VALID = [
    'CHOICE_REJECTED',
    'Choice response was not valid for the current game state',
    EVENT,
  ];

  it('goes to the waiting choice', async () => {
    play();
    handleChoiceResponse.mockReturnValueOnce(true).mockReturnValueOnce(false);
    await send(EVENT, answer);
    expect(handleChoiceResponse).toHaveBeenCalledWith(answer, 'socket-1');
    expect(errors()).toEqual([]);
    await send(EVENT, answer);
    expect(errors()).toEqual([
      ['CHOICE_REJECTED', 'This reply does not match your current choice.', EVENT],
    ]);
  });

  it.each([
    ['a finished game', { gameStatus: 'completed' }, NOT_VALID],
    [
      'a spectator',
      { spectators: [USER] },
      ['ACCESS_DENIED', 'Spectators cannot respond to player choices', EVENT],
    ],
    ['a missing player', { players: [] }, NOT_YOURS],
    ['a computer player', { players: [{ ...state.players[0], type: 'ai' }] }, NOT_YOURS],
    ['another player', { players: [{ ...state.players[0], id: 'user-2' }] }, NOT_YOURS],
  ])('is refused for %s', async (_what, extra, error) => {
    play(extra);
    await send(EVENT, answer);
    expect(errors()).toEqual([error]);
    expect(handleChoiceResponse).not.toHaveBeenCalled();
  });

  it.each([
    ['playerNumber mismatch for choice 1', NOT_VALID],
    ['Invalid selectedOption for choice 1', NOT_VALID],
    ['Lost', ['INTERNAL_ERROR', 'Invalid choice response', EVENT]],
  ])('is refused when the choice fails with "%s"', async (reason, error) => {
    play();
    handleChoiceResponse.mockImplementation(() => {
      throw new Error(reason);
    });
    await send(EVENT, answer);
    expect(errors()).toEqual([error]);
  });

  it('needs a running game', async () => {
    await send(EVENT, answer);
    connect({ gameId: undefined });
    const first = socket;
    await send(EVENT, answer);
    expect(socket).toBe(first);
    expect(errors()).toEqual([['INTERNAL_ERROR', 'Invalid choice response', EVENT]]);
  });

  it('reports a game without a session as not found', async () => {
    await send(EVENT, answer);
    expect(errors()).toEqual([['GAME_NOT_FOUND', 'Game not found', EVENT]]);
  });
});

describe('a rematch', () => {
  const attemptId = randomUUID();

  it('needs a signed-in user', async () => {
    connect({ userId: undefined });
    await send('rematch_request', { gameId: GAME, attemptId });
    await send('rematch_respond', { requestId: 'r1', accept: true });
    expect(errors()).toEqual([
      ['ACCESS_DENIED', 'User not authenticated', 'rematch_request'],
      ['ACCESS_DENIED', 'User not authenticated', 'rematch_respond', 'r1'],
    ]);
  });

  it.each([
    [{ success: false, error: 'Too late' }, 'INVALID_PAYLOAD', 'Too late'],
    [{ success: false }, 'INVALID_PAYLOAD', undefined],
    [{ success: true }, 'INVALID_PAYLOAD', undefined],
    [new Error('Lost'), 'INTERNAL_ERROR', undefined],
  ])('is refused after %j', async (outcome, code, text) => {
    for (const ask of Object.values(mockRematches)) {
      if (outcome instanceof Error) ask.mockRejectedValue(outcome);
      else ask.mockResolvedValue(outcome);
    }
    await send('rematch_request', { gameId: GAME });
    await send('rematch_request', { gameId: GAME, attemptId });
    await send('rematch_respond', { requestId: 'r1', accept: true });
    await send('rematch_respond', { requestId: 'r1', accept: false });
    const failed = outcome instanceof Error;
    const request = text ?? `Failed to ${failed ? 'process' : 'create'} rematch request`;
    const reply = (verb: string) =>
      text ?? (failed ? 'Failed to process rematch response' : `Failed to ${verb} rematch`);
    expect(errors()).toEqual([
      [code, request, 'rematch_request'],
      [code, request, 'rematch_request', `${USER}:${attemptId}`],
      [code, reply('accept'), 'rematch_respond', 'r1'],
      [code, reply('decline'), 'rematch_respond', 'r1'],
    ]);
    expect(mockRoomEmit).not.toHaveBeenCalled();
  });
});
