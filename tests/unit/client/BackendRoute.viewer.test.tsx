/** @jest-environment jsdom */
import { EventEmitter } from 'events';
import { useLayoutEffect } from 'react';
import { Link, MemoryRouter, useLocation } from 'react-router-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import App from '../../../src/client/App';
import { GameProvider, useGame } from '../../../src/client/contexts/GameContext';
import { useBackendConnectionShell } from '../../../src/client/hooks/useBackendConnectionShell';
import { useBackendChat } from '../../../src/client/hooks/useBackendChat';
import {
  recheckStoredAccount,
  subscribeToStoredAccount,
} from '../../../src/client/utils/tokenAccount';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

let mockViewer: string | null;
const mockOpen = jest.fn();
const mockPaint = jest.fn();
jest.mock('socket.io-client', () => ({ io: (...args: unknown[]) => mockOpen(...args) }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockViewer ? { id: mockViewer } : null, isLoading: false }),
}));

// Keep the actual router, backend lifecycle, game context and socket adapter.
function MockRoom({ gameId }: { gameId: string }) {
  useBackendConnectionShell(gameId);
  const {
    chatMessages,
    sendChatMessage,
    gameState,
    connectionStatus,
    pendingChoice,
    respondToChoice,
  } = useGame();
  const { chatInput, setChatInput } = useBackendChat(chatMessages, sendChatMessage, {
    gameId,
    viewerId: mockViewer ?? undefined,
  });
  const last = chatMessages.at(-1)?.text;
  useLayoutEffect(() => {
    mockPaint(mockViewer, gameId, { last, board: gameState?.id, draft: chatInput });
  });
  return (
    <div data-testid="room">
      {gameId} {last}
      <span data-testid="status">
        {connectionStatus} {gameState?.currentPlayer}
      </span>
      {pendingChoice && (
        <button onClick={() => respondToChoice(pendingChoice, pendingChoice.options[0])}>
          {pendingChoice.prompt}
        </button>
      )}
      <input aria-label="Draft" value={chatInput} onChange={(e) => setChatInput(e.target.value)} />
      <Link to="/spectate/another">Watch another game</Link>
    </div>
  );
}
function MockSignIn() {
  const location = useLocation();
  return <div data-testid="signin">{location.state?.from}</div>;
}
jest.mock('../../../src/client/pages/BackendGameHost', () => ({ BackendGameHost: MockRoom }));
jest.mock('../../../src/client/pages/LoginPage', () => ({ __esModule: true, default: MockSignIn }));

function route(path = '/spectate/room') {
  return (
    <MemoryRouter initialEntries={[path]}>
      <GameProvider viewerId={mockViewer}>
        <App />
      </GameProvider>
    </MemoryRouter>
  );
}

function transport() {
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  mockOpen.mockReturnValueOnce(socket);
  return socket;
}
const tokenFor = (userId: string, version = 1) =>
  'h.' + btoa(JSON.stringify({ userId, version })) + '.s';
function viewer(id: string | null) {
  mockViewer = id;
  if (id) localStorage.setItem('token', tokenFor(id));
  else localStorage.removeItem('token');
}

function snapshot(currentPlayer: number) {
  const game = createTestGameState({ id: 'room', currentPlayer });
  const gameState = { ...game, board: serializeBoardState(game.board) };
  return {
    type: 'game_update',
    data: { gameId: game.id, gameState },
    timestamp: new Date(0).toISOString(),
  };
}

function expectCleanFrames(viewerId: string, gameId: string) {
  const frames = mockPaint.mock.calls.filter(([id, room]) => id === viewerId && room === gameId);
  expect(frames.length).toBeGreaterThan(0);
  for (const [, , frame] of frames) {
    expect(frame).toEqual({ last: undefined, board: undefined, draft: '' });
  }
}

async function openRoom(path: string) {
  viewer('first');
  const original = transport();
  const view = render(route(path));
  await screen.findByTestId('room');
  act(() => {
    original.emit('connect');
    original.emit('game_state', snapshot(1));
    original.emit('chat_message', {
      sender: 'one',
      text: 'earlier message',
      timestamp: new Date(0).toISOString(),
    });
  });
  expect(screen.getByTestId('room')).toHaveTextContent('earlier message');
  expect(screen.getByTestId('status')).toHaveTextContent(/^connected 1$/);
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'unsent' } });
  expect(screen.getByRole('textbox')).toHaveValue('unsent');
  return { view, original };
}

beforeEach(() => {
  mockOpen.mockReset();
  mockPaint.mockClear();
});
afterEach(() => {
  localStorage.clear();
});

it('stops browser and socket notifications when a room unsubscribes', () => {
  const notify = jest.fn();
  const unsubscribe = subscribeToStoredAccount(notify);
  const change = () => {
    recheckStoredAccount();
    fireEvent(window, new StorageEvent('storage', { key: 'token' }));
    fireEvent(document, new Event('visibilitychange'));
  };
  try {
    change();
    expect(notify).toHaveBeenCalledTimes(3);
  } finally {
    unsubscribe();
  }
  notify.mockClear();
  change();
  expect(notify).not.toHaveBeenCalled();
});

it('offers sign-in on a spectator link and returns to the same game without a guest socket', async () => {
  viewer(null);
  const view = render(route());
  const signIn = await screen.findByRole('link', { name: 'Sign in to watch' });
  expect(mockOpen).not.toHaveBeenCalled();
  fireEvent.click(signIn);
  expect(screen.getByTestId('signin')).toHaveTextContent('/spectate/room');
  viewer('second');
  transport();
  view.rerender(route());
  expect(await screen.findByTestId('room')).toHaveTextContent('room');
  expect(mockOpen).toHaveBeenCalledTimes(1);
});

it('releases the previous connection and its chat when a spectator signs out', async () => {
  const { view, original } = await openRoom('/spectate/room');
  viewer(null);
  view.rerender(route());
  expect(original.disconnect).toHaveBeenCalledTimes(1);
  expect(screen.queryByTestId('room')).toBeNull();
  expect(mockOpen).toHaveBeenCalledTimes(1);
  expect(screen.getByRole('link', { name: 'Sign in to watch' })).toBeVisible();
});

it.each(['/game/room', '/spectate/room'])(
  'replaces the socket and chat on a viewer change at %s',
  async (path) => {
    const { view, original } = await openRoom(path);
    localStorage.setItem('token', tokenFor('first', 2));
    view.rerender(route(path));
    expect(original.disconnect).not.toHaveBeenCalled();
    expect(screen.getByTestId('room')).toHaveTextContent('earlier message');

    viewer('second');
    const next = transport();
    view.rerender(route(path));
    await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
    expect(original.disconnect).toHaveBeenCalledTimes(1);
    expect(mockOpen.mock.calls[1][1].auth).toEqual({ token: tokenFor('second') });
    expectCleanFrames('second', 'room');
    expect(screen.getByTestId('room')).not.toHaveTextContent('earlier message');
    act(() => {
      next.emit('connect');
      next.emit('chat_message', {
        sender: 'two',
        text: 'new message',
        timestamp: new Date(1).toISOString(),
      });
      original.emit('chat_message', {
        sender: 'old',
        text: 'late message',
        timestamp: new Date(2).toISOString(),
      });
    });
    expect(screen.getByTestId('room')).toHaveTextContent('new message');
    expect(screen.getByTestId('room')).not.toHaveTextContent('late message');
  }
);

it.each(['/game/room', '/spectate/room'])(
  'does not paint the previous chat when following a spectator link from %s',
  async (path) => {
    const { original } = await openRoom(path);
    transport();
    fireEvent.click(screen.getByRole('link', { name: 'Watch another game' }));
    await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
    expect(original.disconnect).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('room')).toHaveTextContent('another');
    expectCleanFrames('first', 'another');
  }
);

it('ignores events from the first socket after changing accounts and switching back', async () => {
  const { view, original } = await openRoom('/spectate/room');
  viewer('second');
  const other = transport();
  view.rerender(route());
  viewer('first');
  const current = transport();
  mockPaint.mockClear();
  view.rerender(route());
  expectCleanFrames('first', 'room');
  expect(other.disconnect).toHaveBeenCalledTimes(1);
  act(() => {
    current.emit('connect');
    current.emit('game_state', snapshot(2));
    original.emit('connect');
    original.emit('game_state', snapshot(1));
    original.emit('chat_message', {
      sender: 'old',
      text: 'late message',
      timestamp: new Date(2).toISOString(),
    });
    original.emit('connect_error', new Error('old'));
    original.emit('disconnect', 'transport close');
  });
  expect(screen.getByTestId('status')).toHaveTextContent(/^connected 2$/);
  expect(screen.getByTestId('room')).not.toHaveTextContent('late message');
  expect(screen.getByRole('textbox')).toHaveValue('');
});

it('preserves the board, chat and draft during a same-viewer reconnect', async () => {
  const { original } = await openRoom('/spectate/room');
  const rejoin = jest.fn();
  original.on('join_game', rejoin);
  act(() => {
    original.connected = false;
    original.emit('disconnect', 'transport close');
    original.io.emit('reconnect_attempt', 1);
    original.connected = true;
    original.emit('connect');
  });
  expect(screen.getByTestId('room')).toHaveTextContent('reconnecting 1');
  expect(screen.getByTestId('room')).toHaveTextContent('earlier message');
  act(() => {
    original.emit('game_state', snapshot(2));
  });
  expect(screen.getByTestId('status')).toHaveTextContent(/^connected 2$/);
  expect(screen.getByRole('textbox')).toHaveValue('unsent');
  expect(mockOpen).toHaveBeenCalledTimes(1);
  expect(rejoin).toHaveBeenCalledTimes(1);
  expect(original.listenerCount('chat_message')).toBe(1);
});

it.each(['/game/room', '/spectate/room'])(
  'retires the socket before the storage event reaches %s',
  async (path) => {
    const { original, view } = await openRoom(path);
    localStorage.setItem('token', tokenFor('second'));
    act(() => {
      original.io.emit('reconnect_attempt', 1);
      original.emit('chat_message', {
        sender: 'one',
        text: 'prior event',
        timestamp: new Date().toISOString(),
      });
    });
    expect(original.disconnect).toHaveBeenCalledTimes(1);
    expect(screen.queryByText(/prior event|earlier message/)).toBeNull();
    expect(screen.queryByTestId('room')).toBeNull();
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(screen.getByRole('alert')).toHaveTextContent(/sign-in changed/i);
    expect(screen.getByRole('link', { name: 'Reload game' })).toHaveAttribute('href', path);
    expect(mockOpen).toHaveBeenCalledTimes(1);
    viewer('second');
    transport();
    view.rerender(route(path));
    await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
    expectCleanFrames('second', 'room');
    expect(mockOpen.mock.calls[1][1].auth).toEqual({ token: tokenFor('second') });
  }
);

it.each(['logout', 'malformed token', 'return to tab', 'blocked storage'])(
  'hides the old room on %s and starts clean when the original viewer returns',
  async (change) => {
    const path = '/game/room?view=2#chat';
    const { original } = await openRoom(path);
    const read = jest.spyOn(Storage.prototype, 'getItem');
    try {
      if (change === 'logout') localStorage.removeItem('token');
      if (change === 'malformed token') localStorage.setItem('token', 'broken');
      if (change === 'return to tab') localStorage.setItem('token', tokenFor('second'));
      if (change === 'blocked storage')
        read.mockImplementation(() => {
          throw new Error('blocked');
        });
      if (change === 'return to tab') fireEvent(document, new Event('visibilitychange'));
      else
        act(() => {
          original.emit('chat_message', {
            sender: 'one',
            text: 'late message',
            timestamp: new Date().toISOString(),
          });
        });
      expect(screen.queryByTestId('room')).toBeNull();
      expect(screen.getByRole('link', { name: 'Reload game' })).toHaveAttribute('href', path);
      expect(original.disconnect).toHaveBeenCalledTimes(1);
      expect(mockOpen).toHaveBeenCalledTimes(1);
    } finally {
      read.mockRestore();
    }
    mockPaint.mockClear();
    viewer('first');
    transport();
    fireEvent(window, new StorageEvent('storage', { key: 'token' }));
    await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
    expectCleanFrames('first', 'room');
  }
);

it('keeps the same room and draft when only credentials refresh', async () => {
  const { original } = await openRoom('/game/room');
  localStorage.setItem('token', tokenFor('first', 2));
  fireEvent(window, new StorageEvent('storage', { key: 'token' }));
  fireEvent(document, new Event('visibilitychange'));
  expect(screen.getByTestId('room')).toHaveTextContent('earlier message');
  expect(screen.getByRole('textbox')).toHaveValue('unsent');
  expect(original.disconnect).not.toHaveBeenCalled();
  expect(mockOpen).toHaveBeenCalledTimes(1);
});

it('waits for the signed-in profile to match storage before mounting a room', async () => {
  viewer('first');
  localStorage.setItem('token', tokenFor('second'));
  const view = render(route('/spectate/room'));
  expect(screen.getByRole('alert')).toHaveTextContent(/sign-in changed/i);
  expect(mockPaint).not.toHaveBeenCalled();
  expect(mockOpen).not.toHaveBeenCalled();
  viewer('second');
  transport();
  view.rerender(route('/spectate/room'));
  await screen.findByTestId('room');
  expectCleanFrames('second', 'room');
  expect(mockOpen).toHaveBeenCalledTimes(1);
});

it('clears a quiet room on a storage event without waiting for any socket traffic', async () => {
  const { original } = await openRoom('/spectate/room');
  localStorage.setItem('token', tokenFor('second'));
  fireEvent(window, new StorageEvent('storage', { key: 'token' }));
  expect(screen.queryByTestId('room')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent(/sign-in changed/i);
  expect(original.disconnect).toHaveBeenCalledTimes(1);
  expect(mockOpen).toHaveBeenCalledTimes(1);
});

it('clears the prior room if a transport close is the first event after a switch', async () => {
  const { original } = await openRoom('/game/room');
  localStorage.setItem('token', tokenFor('second'));
  act(() => {
    original.connected = false;
    original.emit('disconnect', 'transport close');
  });
  expect(screen.queryByTestId('room')).toBeNull();
  expect(screen.queryByRole('textbox')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent(/sign-in changed/i);
  expect(original.disconnect).toHaveBeenCalledTimes(1);
  expect(mockOpen).toHaveBeenCalledTimes(1);
});

it('allows sign-out and signing in to watch without a storage event in this tab', async () => {
  const { view, original } = await openRoom('/spectate/room');
  viewer(null);
  view.rerender(route());
  expect(screen.getByRole('link', { name: 'Sign in to watch' })).toBeVisible();
  expect(original.disconnect).toHaveBeenCalledTimes(1);
  mockPaint.mockClear();
  viewer('second');
  transport();
  view.rerender(route());
  await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
  expectCleanFrames('second', 'room');
  expect(screen.queryByRole('alert')).toBeNull();
});

describe('room decision recipient', () => {
  function question(playerNumber: number) {
    return {
      id: 'reward',
      gameId: 'room',
      type: 'line_reward_option',
      prompt: 'Reward for seat ' + playerNumber,
      playerNumber,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
      timeoutMs: 4000,
    };
  }

  function deal(socket: EventEmitter) {
    const frame = snapshot(2);
    const state = frame.data.gameState;
    state.players = state.players.map((player) => ({
      ...player,
      id: player.playerNumber === 1 ? 'first' : 'second',
    }));
    state.currentPhase = 'line_processing';
    socket.emit('game_state', frame);
  }

  async function switchSeats() {
    const { view } = await openRoom('/game/room');
    viewer('second');
    const next = transport();
    view.rerender(route('/game/room'));
    await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
    act(() => {
      next.emit('connect');
      deal(next);
    });
    expect(screen.getByTestId('status')).toHaveTextContent('connected 2');
    return next;
  }

  it('lets the new viewer answer after the previous viewer also played in this room', async () => {
    const next = await switchSeats();
    const sent = jest.fn();
    next.on('player_choice_response', sent);
    act(() => {
      next.emit('player_choice_required', question(2));
    });
    fireEvent.click(screen.getByRole('button', { name: 'Reward for seat 2' }));
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent).toHaveBeenCalledWith(
      expect.objectContaining({ playerNumber: 2, choiceId: 'reward' })
    );
    expect(screen.queryByRole('button', { name: /Reward for seat/ })).toBeNull();
  });

  it('drops a prompt for the former viewer without blocking a resumed one', async () => {
    const next = await switchSeats();
    act(() => {
      next.emit('player_choice_required', question(1));
    });
    expect(screen.queryByRole('button', { name: /Reward for seat/ })).toBeNull();
    act(() => {
      next.emit('player_choice_required', question(2));
      next.emit('player_choice_required', question(1));
    });
    expect(screen.getByRole('button', { name: 'Reward for seat 2' })).toBeVisible();
  });

  it.each(['spectator', 'AI'])('ignores a retained %s seat after a roster change', async (role) => {
    const { original } = await openRoom('/game/room');
    const frame = snapshot(1);
    const state = frame.data.gameState;
    state.players[0] = { ...state.players[0], id: 'first', type: role === 'AI' ? 'ai' : 'human' };
    if (role === 'spectator') state.spectators = ['first'];
    act(() => {
      original.emit('game_state', frame);
      original.emit('player_choice_required', question(1));
    });
    expect(screen.queryByRole('button', { name: /Reward for seat/ })).toBeNull();
  });

  it('does not put an unseated viewer into a pending decision', async () => {
    const { original } = await openRoom('/spectate/room');
    act(() => {
      original.emit('player_choice_required', question(1));
    });
    expect(screen.queryByRole('button', { name: /Reward for seat/ })).toBeNull();
  });
});
