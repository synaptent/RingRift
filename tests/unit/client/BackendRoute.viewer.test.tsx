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
  const { chatMessages, sendChatMessage, gameState, connectionStatus } = useGame();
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
    expect(screen.getByTestId('room')).not.toHaveTextContent('prior event');
    viewer('second');
    transport();
    view.rerender(route(path));
    await waitFor(() => expect(mockOpen).toHaveBeenCalledTimes(2));
    expectCleanFrames('second', 'room');
    expect(mockOpen.mock.calls[1][1].auth).toEqual({ token: tokenFor('second') });
  }
);
