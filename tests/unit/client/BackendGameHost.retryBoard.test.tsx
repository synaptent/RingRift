/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import * as Sound from '../../../src/client/contexts/SoundContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { gameApi } from '../../../src/client/services/api';
import * as gameReview from '../../../src/client/services/gameReview';
import * as ranking from '../../../src/shared/engine/finalRanking';
import { scorePosition } from '../../../src/shared/engine/finalScore';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import type { LineOrderChoice } from '../../../src/shared/types/game';
import type { AIFallbackMeta } from '../../../src/shared/types/websocket';
import { addMarker, addStack, createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

function nextSocket() {
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  const join = jest.fn();
  socket.on('join_game', join);
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  return { socket, join };
}

function openReturningGame(
  beforeDisconnect?: () => void,
  game = createTestGameState({ numPlayers: 3, currentPlayer: 2 })
) {
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  const { socket, join } = nextSocket();
  const snapshot = (target: EventEmitter, gameStatus = game.gameStatus) =>
    act(() => {
      target.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: game.id,
          gameState: { ...game, gameStatus, board: serializeBoardState(game.board) },
          validMoves: [],
        },
        timestamp: new Date().toISOString(),
      });
    });
  render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={game.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    socket.emit('connect');
  });
  snapshot(socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  beforeDisconnect?.();
  act(() => {
    socket.connected = false;
    socket.emit('disconnect', 'transport close');
    socket.io.emit('reconnect_attempt', 1);
    socket.connected = true;
    socket.emit('connect');
  });
  expect(join).toHaveBeenCalledTimes(2);
  return { gameId: game.id, game, socket, join, snapshot };
}

function retryButton() {
  const banner = screen
    .getAllByRole('status')
    .find((status) => within(status).queryByRole('button', { name: 'Lobby' }));
  if (!banner) throw new Error('Missing connection banner on the retained board');
  return within(banner).getByRole('button', { name: 'Retry' });
}

beforeEach(() => {
  jest.useFakeTimers();
  jest.mocked(io).mockReset();
});
afterEach(() => {
  jest.restoreAllMocks();
  jest.useRealTimers();
});

const completeScore = {
  ringsEliminated: { 1: 2, 2: 4, 3: 3 },
  territorySpaces: { 1: 0, 2: 12, 3: 1 },
  ringsRemaining: { 1: 10, 2: 9, 3: 10 },
};

it('stops the running clock after a result arrives without its final board', () => {
  const { socket, gameId, game } = openReturningGame();
  const board = serializeBoardState(game.board);
  const sendBoard = (gameStatus: 'active' | 'completed', timeRemaining: number) => {
    const players = game.players.map((p) => ({ ...p, timeRemaining }));
    const gameState = { ...game, board, players, gameStatus };
    act(() => {
      socket.emit('game_state', {
        type: 'game_update',
        data: { gameId, gameState },
        timestamp: new Date().toISOString(),
      });
    });
  };
  const advance = (ms: number) =>
    act(() => {
      jest.advanceTimersByTime(ms);
    });
  const clock = () => screen.getByTestId('player-clock-2').textContent;
  sendBoard('active', 45_000);
  expect(clock()).toBe('0:45');
  advance(1000);
  expect(clock()).toBe('0:44');

  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { reason: 'resignation', winner: 1 } },
      timestamp: new Date().toISOString(),
    });
  });
  advance(2000);
  expect(screen.getByRole('dialog')).toBeVisible();
  const stopped = clock();
  advance(4000);
  expect(clock()).toBe(stopped);
  expect(screen.getByTestId('player-panel-2')).not.toHaveAttribute('aria-current', 'true');

  // A late authoritative reading can still correct the time.
  sendBoard('completed', 39_000);
  advance(2000);
  expect(clock()).toBe('0:39');
});

it.each([
  ['no scores', undefined],
  ['empty historical counters', { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} }],
  ['a missing seat', { ...completeScore, ringsRemaining: { 1: 10, 2: 9 } }],
  ['a seat outside the game', { ...completeScore, territorySpaces: { 1: 0, 2: 12, 4: 1 } }],
  ['only eliminations', { ringsEliminated: { 2: 4 } }],
  ['invalid territory', { ringsEliminated: {}, territorySpaces: null, ringsRemaining: {} }],
  ['a nonnumeric count', { ringsEliminated: { 2: {} }, territorySpaces: {}, ringsRemaining: {} }],
] as const)(
  'keeps the result visible on rejoin with %s until a full score arrives',
  (_, finalScore) => {
    const { gameId, socket } = openReturningGame();
    const finish = (scores: unknown) =>
      act(() => {
        socket.emit('game_over', {
          type: 'game_over',
          data: { gameId, gameResult: { reason: 'timeout', winner: 2, finalScore: scores } },
          timestamp: new Date().toISOString(),
        });
      });
    finish(finalScore);
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent('Player 2 won');
    expect(dialog).toHaveTextContent(/timeout/i);
    expect(dialog).toHaveTextContent('Final scores unavailable');
    expect(within(dialog).queryByRole('table')).not.toBeInTheDocument();
    expect(screen.getByTestId('board-view')).toBeInTheDocument();

    finish(completeScore);
    const full = screen.getByRole('dialog');
    expect(full).not.toHaveTextContent('Final scores unavailable');
    expect(within(full).getByRole('table')).toHaveTextContent('12');
    expect(io).toHaveBeenCalledTimes(1);
  }
);

it.each([
  [
    'full',
    {
      ringsEliminated: { 1: 9, 2: 10, 3: 8 },
      territorySpaces: { 1: 1, 2: 1, 3: 1 },
      ringsRemaining: { 1: 0, 2: 0, 3: 0 },
    },
  ],
  ['absent', undefined],
] as const)('announces an awarded stalemate with %s scores after rejoin', async (_, finalScore) => {
  const { gameId, game, socket } = openReturningGame();
  const move = {
    id: 'first',
    type: 'place_ring',
    player: 1,
    to: { x: 3, y: 3 },
    placementCount: 1,
    moveNumber: 1,
    timestamp: new Date(),
    thinkTime: 0,
  } as const;
  const read = jest.spyOn(gameReview, 'loadOnlineReview').mockResolvedValue({
    moves: [move],
    boardAt: () => game.board,
  });
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: {
        gameId,
        gameState: {
          ...game,
          gameStatus: 'completed',
          currentPhase: 'game_over',
          winner: 2,
          moveHistory: [move],
          board: serializeBoardState(game.board),
        },
        gameResult: { reason: 'draw', winner: 2, finalScore },
      },
      timestamp: new Date().toISOString(),
    });
  });
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  expect(dialog).not.toHaveTextContent(/draw|ended level/i);
  expect(dialog).toHaveTextContent(/stalemate|nobody could play on|tiebreak/i);
  expect(dialog).toHaveTextContent(/TestPlayer2|Player 2 won/i);
  fireEvent.click(within(dialog).getByRole('button', { name: 'Review game' }));
  await screen.findByRole('button', { name: 'Step forward' });
  expect(read.mock.calls[0]?.[0].winner).toBe(2);
  expect(read.mock.calls[0]?.[2]).toBe('draw');

  // The displayed wording can stay the same when the stored reason changes.
  // An open review still belongs to the old recording.
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { reason: 'game_completed', winner: 2, finalScore } },
      timestamp: new Date().toISOString(),
    });
  });
  expect(screen.getByRole('alert')).toHaveTextContent(/changed/i);
  expect(read).toHaveBeenCalledTimes(1);
});

it('keeps a winnerless draw even if an earlier board named a winner', async () => {
  const { position, outcome } = reviewRoom();
  position('completed', 2);
  outcome(undefined, 'draw');
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  expect(dialog).toHaveTextContent(/draw/i);
  expect(dialog).not.toHaveTextContent(/you lost|player 2 won/i);
});

it('waits for a corrected final board when the ending omits a move on rejoin', () => {
  const { gameId, game, socket } = openReturningGame();
  const finish = (moveHistory: unknown[]) =>
    act(() => {
      const gameState = {
        ...game,
        gameStatus: 'completed',
        currentPhase: 'game_over',
        winner: 2,
        board: serializeBoardState(game.board),
        moveHistory,
      };
      socket.emit('game_over', {
        type: 'game_over',
        data: {
          gameId,
          gameState,
          gameResult: { reason: 'timeout', winner: 2, finalScore: completeScore },
        },
        timestamp: new Date().toISOString(),
      });
    });
  finish([null]);
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(retryButton()).toBeDisabled();
  finish([{ type: 'no_territory_action', player: 1, moveNumber: 1, to: { x: 0, y: 0 } }]);
  expect(screen.getByRole('dialog')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
});

function openRematchDialog(
  gameStatus: 'completed' | 'finished' | 'abandoned' = 'completed',
  reason: 'timeout' | 'abandonment' = 'timeout',
  position?: ReturnType<typeof createTestGameState>
) {
  const { gameId, game, socket } = openReturningGame(undefined, position);
  const request = {
    id: 'rematch-123',
    gameId,
    requesterId: 'two',
    requesterUsername: 'Second',
    expiresAt: new Date(Date.now() + 60000).toISOString(),
  };
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: {
        gameId,
        gameResult: { winner: 2, reason },
        gameState: {
          ...game,
          gameStatus,
          winner: 2,
          board: serializeBoardState(game.board),
        },
      },
      timestamp: new Date().toISOString(),
    });
  });
  return { socket, request, player: game.players[0], dialog: screen.getByRole('dialog') };
}

const askForRematch = (dialog: HTMLElement) =>
  within(dialog).getByRole('button', { name: 'Ask for a rematch' });

it.each(['completed', 'finished'] as const)(
  'keeps rematches for an abandonment result in a %s room',
  (gameStatus) => {
    const { socket, request, dialog } = openRematchDialog(gameStatus, 'abandonment');
    const sent = jest.fn();
    socket.on('rematch_request', sent);
    fireEvent.click(askForRematch(dialog));
    expect(sent.mock.calls).toEqual([[{ gameId: request.gameId }]]);
  }
);

it.each([2, 3, 4])(
  'has no rematch to request against computers alone in a %i-seat room',
  (numPlayers) => {
    const position = createTestGameState({ numPlayers, currentPlayer: 2 });
    for (const player of position.players.slice(1)) {
      player.type = 'ai';
      player.id = 'ai-' + position.id + '-' + player.playerNumber;
    }
    const { dialog } = openRematchDialog('completed', 'timeout', position);
    expect(dialog).toBeVisible();
    expect(within(dialog).queryByRole('button', { name: 'Ask for a rematch' })).toBeNull();
  }
);

it('keeps rematch requests in a mixed room when the human opponent has no rings left', () => {
  const position = createTestGameState({ numPlayers: 3, currentPlayer: 2 });
  position.players[1].type = 'ai';
  position.players[2].ringsInHand = 0;
  const { dialog, socket } = openRematchDialog('completed', 'timeout', position);
  const sent = jest.fn();
  socket.on('rematch_request', sent);
  fireEvent.click(askForRematch(dialog));
  expect(sent.mock.calls).toEqual([[{ gameId: position.id }]]);
});

it('shows the abandoned room result without offering a new rematch', () => {
  const { socket, request, dialog } = openRematchDialog('abandoned', 'abandonment');
  const ask = () => within(dialog).queryByRole('button', { name: 'Ask for a rematch' });
  expect(dialog).toBeVisible();
  expect(ask()).toBeNull();

  // A broadcast invitation can still be answered. Its expiry cannot
  // make this room eligible to create another one.
  act(() => {
    socket.emit('rematch_requested', request);
  });
  expect(within(dialog).getByRole('button', { name: 'Accept' })).toBeEnabled();
  act(() => {
    jest.advanceTimersByTime(60000);
  });
  expect(within(dialog).queryByRole('button', { name: 'Accept' })).toBeNull();
  expect(ask()).toBeNull();
});

it.each([3, 4])(
  'does not offer a duplicate rematch after a later invitation expires in a %i-seat room',
  (numPlayers) => {
    const position = createTestGameState({ numPlayers, currentPlayer: 2 });
    const { socket, request, dialog } = openRematchDialog('completed', 'timeout', position);
    const result = within(dialog);
    const ask = () => result.queryByRole('button', { name: 'Ask for a rematch' });
    expect(ask()).toBeEnabled();
    act(() => {
      socket.emit('rematch_response', {
        gameId: request.gameId,
        requestId: 'first',
        status: 'accepted',
        newGameId: 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee',
      });
    });
    expect(ask()).toBeNull();
    act(() => {
      socket.emit('rematch_requested', request);
    });
    expect(result.getByRole('button', { name: 'Accept' })).toBeEnabled();
    act(() => {
      jest.advanceTimersByTime(60000);
    });
    expect(result.queryByRole('button', { name: 'Accept' })).toBeNull();
    expect(result.getByRole('button', { name: 'Open previous rematch' })).toBeEnabled();
    expect(ask()).toBeNull();
  }
);

it('keeps an accepted rematch accessible from an abandoned room', () => {
  const { socket, request, dialog } = openRematchDialog('abandoned', 'abandonment');
  act(() => {
    socket.emit('rematch_response', {
      gameId: request.gameId,
      requestId: request.id,
      status: 'accepted',
      newGameId: 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee',
    });
  });
  expect(within(dialog).getByRole('button', { name: 'Open rematch' })).toBeEnabled();
});

it('waits for a new rematch request to be confirmed before showing the offer', () => {
  const { socket, request, player, dialog } = openRematchDialog();
  const sent = jest.fn();
  socket.on('rematch_request', sent);
  const ask = askForRematch(dialog);
  fireEvent.click(ask);
  fireEvent.click(ask);
  expect(sent.mock.calls).toEqual([[{ gameId: request.gameId }]]);
  expect(dialog).toHaveTextContent('Requesting a rematch…');
  expect(ask).not.toBeInTheDocument();
  act(() => {
    socket.emit('rematch_requested', { ...request, requesterId: player?.id });
  });
  expect(dialog).not.toHaveTextContent('Requesting a rematch…');
  expect(dialog).toHaveTextContent('Waiting for an answer');
  act(() => {
    jest.advanceTimersByTime(30000);
  });
  expect(dialog).not.toHaveTextContent('No confirmation');
  expect(sent).toHaveBeenCalledTimes(1);
});

it('offers a manual retry for an unconfirmed rematch without sending one automatically', () => {
  const { socket, request, dialog } = openRematchDialog();
  const sent = jest.fn();
  socket.on('rematch_request', sent);
  fireEvent.click(askForRematch(dialog));
  act(() => {
    socket.emit('rematch_requested', { ...request, gameId: 'another-room' });
    socket.emit('error', {
      type: 'error',
      event: 'chat_message',
      code: 'INTERNAL_ERROR',
      message: 'Chat unavailable',
    });
    jest.advanceTimersByTime(29999);
  });
  expect(dialog).toHaveTextContent('Requesting a rematch…');
  act(() => {
    jest.advanceTimersByTime(1);
  });
  expect(dialog).toHaveTextContent('No confirmation');
  expect(sent).toHaveBeenCalledTimes(1);
  fireEvent.click(askForRematch(dialog));
  expect(sent).toHaveBeenCalledTimes(2);
  act(() => {
    socket.emit('error', {
      type: 'error',
      event: 'rematch_request',
      code: 'INVALID_PAYLOAD',
      message: 'Try again',
    });
  });
  expect(askForRematch(dialog)).toBeEnabled();
  act(() => {
    jest.advanceTimersByTime(30000);
  });
  expect(dialog).not.toHaveTextContent('No confirmation');
  expect(sent).toHaveBeenCalledTimes(2);
});

it('keeps an expired rematch invitation from unlocking a newer request', () => {
  const { socket, request, dialog } = openRematchDialog();
  const expired = { ...request, expiresAt: new Date(Date.now() - 1000).toISOString() };
  act(() => {
    socket.emit('rematch_requested', expired);
  });
  fireEvent.click(askForRematch(dialog));
  act(() => {
    socket.emit('rematch_requested', expired);
    socket.emit('rematch_response', {
      gameId: request.gameId,
      requestId: request.id,
      status: 'expired',
    });
  });
  expect(dialog).toHaveTextContent('Requesting a rematch…');
  act(() => {
    socket.emit('rematch_requested', { ...request, id: 'other' });
  });
  expect(within(dialog).getByRole('button', { name: 'Accept' })).toBeEnabled();
});

function openRematchOffer() {
  const { socket, request } = openRematchDialog();
  const sent = jest.fn();
  socket.on('rematch_respond', sent);
  act(() => {
    socket.emit('rematch_requested', request);
  });
  return { socket, sent, request };
}

it.each([
  { name: 'Accept', correction: { requesterId: 'three' } },
  { name: 'Decline', correction: { requesterUsername: 'Third' } },
])(
  'requires a fresh $name after a corrected inviter on the same rematch',
  async ({ name, correction }) => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
    const { socket, sent, request } = openRematchOffer();
    const button = () => screen.getByRole('button', { name });
    await user.pointer({ target: button(), keys: '[MouseLeft>]' });
    act(() => {
      socket.emit('rematch_requested', { ...request, ...correction });
    });
    await user.pointer({ target: button(), keys: '[/MouseLeft]' });
    expect(sent).not.toHaveBeenCalled();

    await user.click(button());
    expect(sent.mock.calls).toEqual([[{ requestId: request.id, accept: name === 'Accept' }]]);
  }
);

it('returns keyboard focus to the result after a corrected inviter during a press', async () => {
  const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
  const { socket, sent, request } = openRematchOffer();
  screen.getByRole('button', { name: 'Accept' }).focus();
  await user.keyboard('[Space>]');
  act(() => {
    socket.emit('rematch_requested', {
      ...request,
      requesterId: 'three',
      requesterUsername: 'Third',
    });
  });
  act(() => jest.runAllTicks());
  await user.keyboard('[/Space]');
  expect(sent).not.toHaveBeenCalled();
  const dialog = screen.getByRole('dialog');
  expect(dialog).toHaveTextContent('Third');
  expect(within(dialog).getByRole('heading', { level: 1 })).toHaveFocus();
});

it('shows a confirmed rematch vote instead of asking again when the saved offer arrives', () => {
  const { socket, sent, request } = openRematchOffer();
  act(() => {
    socket.emit('rematch_requested', { ...request, alreadyAccepted: true });
    socket.emit('rematch_requested', request);
  });
  const dialog = screen.getByRole('dialog');
  expect(dialog).toHaveTextContent('You accepted. Waiting for the other players');
  expect(within(dialog).queryAllByRole('button', { name: /^(Accept|Decline)$/ })).toHaveLength(0);
  expect(sent).not.toHaveBeenCalled();
});

it('says it waits for the others once the server has saved the yes', () => {
  const { socket, sent, request } = openRematchOffer();
  const dialog = screen.getByRole('dialog');
  fireEvent.click(within(dialog).getByRole('button', { name: 'Accept' }));
  expect(dialog).toHaveTextContent('Accepting the rematch…');
  act(() => {
    socket.emit('rematch_requested', { ...request, alreadyAccepted: true });
  });
  expect(dialog).not.toHaveTextContent('Accepting the rematch…');
  expect(dialog).toHaveTextContent('You accepted. Waiting for the other players…');
  expect(within(dialog).queryAllByRole('button', { name: /^(Accept|Decline)$/ })).toHaveLength(0);
  expect(sent).toHaveBeenCalledTimes(1);
});

it('keeps a held answer valid through a repeat, a new deadline and a rematch countdown tick', async () => {
  const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
  const { socket, sent, request } = openRematchOffer();
  const button = () => screen.getByRole('button', { name: 'Accept' });
  const original = button();
  await user.pointer({ target: original, keys: '[MouseLeft>]' });
  act(() => {
    socket.emit('rematch_requested', { ...request });
  });
  act(() => {
    socket.emit('rematch_requested', {
      ...request,
      expiresAt: new Date(Date.now() + 45000).toISOString(),
    });
  });
  act(() => {
    jest.advanceTimersByTime(1000);
  });
  expect(button()).toBe(original);
  await user.pointer({ target: button(), keys: '[/MouseLeft]' });
  expect(sent.mock.calls).toEqual([[{ requestId: request.id, accept: true }]]);
});

it.each(['Accept', 'Decline'])(
  'keeps %s pending through a rematch name refresh and restores both choices on rejection',
  async (answer) => {
    const { socket, sent, request } = openRematchOffer();
    const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
    const button = (name: string) => within(dialog).getByRole('button', { name });
    fireEvent.click(button(answer));
    act(() => {
      socket.emit('rematch_requested', { ...request });
      // A rejoin lookup reads the current profile after the room broadcast.
      socket.emit('rematch_requested', { ...request, requesterUsername: 'Renamed' });
      socket.emit('error', {
        type: 'error',
        event: 'chat_message',
        code: 'INTERNAL_ERROR',
        message: 'Chat unavailable',
      });
    });
    expect(sent.mock.calls).toEqual([[{ requestId: request.id, accept: answer === 'Accept' }]]);
    expect(within(dialog).queryAllByRole('button', { name: /^(Accept|Decline)$/ })).toHaveLength(0);
    expect(dialog).toHaveTextContent(
      answer === 'Accept' ? 'Accepting the rematch…' : 'Declining the rematch…'
    );
    act(() => {
      socket.emit('error', {
        type: 'error',
        event: 'rematch_respond',
        code: 'INTERNAL_ERROR',
        message: 'Please try again',
      });
    });
    expect(button('Accept')).toBeEnabled();
    expect(button('Decline')).toBeEnabled();
    expect(dialog).toHaveTextContent('Renamed wants a rematch.');
    fireEvent.click(button(answer === 'Accept' ? 'Decline' : 'Accept'));
    expect(sent).toHaveBeenLastCalledWith({ requestId: request.id, accept: answer !== 'Accept' });
    expect(sent).toHaveBeenCalledTimes(2);
  }
);

it('keeps a newer rematch vote pending when the previous vote fails late', () => {
  const { socket, sent, request } = openRematchOffer();
  const reject = (rematchRequestId: string) =>
    socket.emit('error', {
      type: 'error',
      event: 'rematch_respond',
      code: 'INVALID_PAYLOAD',
      message: 'Offer expired',
      rematchRequestId,
    });
  fireEvent.click(screen.getByRole('button', { name: 'Accept' }));
  act(() => {
    socket.emit('rematch_requested', { ...request, id: 'new-offer' });
  });
  fireEvent.click(screen.getByRole('button', { name: 'Decline' }));
  act(() => {
    reject(request.id);
  });
  expect(screen.getByText('Declining the rematch…')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Accept' })).toBeNull();
  act(() => {
    reject('new-offer');
  });
  expect(screen.getByRole('button', { name: 'Accept' })).toBeEnabled();
  expect(sent).toHaveBeenCalledTimes(2);
});

it('clears a pending rematch reply on replacement and ignores the old result', async () => {
  const { socket, sent, request } = openRematchOffer();
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  fireEvent.click(within(dialog).getByRole('button', { name: 'Accept' }));
  act(() => {
    socket.emit('rematch_requested', { ...request, id: 'new-offer' });
  });
  fireEvent.click(within(dialog).getByRole('button', { name: 'Decline' }));
  act(() => {
    socket.emit('rematch_response', {
      gameId: request.gameId,
      requestId: request.id,
      status: 'declined',
    });
  });
  expect(dialog).toHaveTextContent('Declining the rematch…');
  expect(sent.mock.calls).toEqual([
    [{ requestId: request.id, accept: true }],
    [{ requestId: 'new-offer', accept: false }],
  ]);
  act(() => {
    socket.emit('rematch_response', {
      gameId: request.gameId,
      requestId: 'new-offer',
      status: 'declined',
    });
  });
  expect(dialog).toHaveTextContent(/rematch (was )?declined/i);
});

it('shows a pending rematch reply on the board and when reopened until expiry', () => {
  const { sent } = openRematchOffer();
  const dialog = screen.getByRole('dialog');
  fireEvent.click(within(dialog).getByRole('button', { name: 'Accept' }));
  fireEvent.click(within(dialog).getByText('See the board'));
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(screen.getByText('Accepting the rematch…')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Review rematch' }));
  const reopened = screen.getByRole('dialog');
  expect(reopened).toHaveTextContent('Accepting the rematch…');
  expect(within(reopened).queryAllByRole('button', { name: /^(Accept|Decline)$/ })).toHaveLength(0);
  act(() => {
    jest.advanceTimersByTime(60000);
  });
  expect(reopened).not.toHaveTextContent('Accepting the rematch…');
  expect(reopened).toHaveTextContent(/rematch offer (expired|ran out)/i);
  expect(sent).toHaveBeenCalledTimes(1);
});

it('keeps a dismissed result closed when the server resends the final board and scores', () => {
  const { gameId, game, socket, join } = openReturningGame();
  const finish = (territory: number) =>
    act(() => {
      const gameState = {
        ...game,
        gameStatus: 'completed',
        board: serializeBoardState(game.board),
      };
      const timestamp = new Date().toISOString();
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
      socket.emit('game_over', {
        type: 'game_over',
        data: {
          gameId,
          gameState,
          gameResult: {
            reason: 'timeout',
            winner: 2,
            finalScore: {
              ...completeScore,
              territorySpaces: { ...completeScore.territorySpaces, 2: territory },
            },
          },
        },
        timestamp,
      });
    });
  finish(12);
  const dialog = screen.getByRole('dialog');
  fireEvent.click(within(dialog).getByText('See the board'));
  expect(screen.queryByRole('dialog')).toBeNull();
  act(() => {
    socket.connected = false;
    socket.emit('disconnect', 'transport close');
    socket.io.emit('reconnect_attempt', 1);
    socket.connected = true;
    socket.emit('connect');
  });
  expect(join).toHaveBeenCalledTimes(3);
  finish(12);
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();

  // A real correction must still reach a player who closed the previous result.
  finish(13);
  expect(within(screen.getByRole('dialog')).getByRole('table')).toHaveTextContent('13');
});

it('shows a draw before the first board without offering an ineffective Retry', () => {
  const game = createTestGameState({ numPlayers: 2 });
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  const { socket } = nextSocket();
  render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={game.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    socket.emit('connect');
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId: game.id, gameResult: { reason: 'draw' } },
      timestamp: new Date().toISOString(),
    });
  });
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Draw' })).toBeVisible();
  expect(screen.getByRole('button', { name: 'Lobby' })).toBeEnabled();
  act(() => {
    socket.emit('game_state', {
      type: 'game_update',
      data: {
        gameId: game.id,
        gameState: { ...game, gameStatus: 'completed', board: serializeBoardState(game.board) },
      },
      timestamp: new Date().toISOString(),
    });
  });
  expect(screen.getByRole('dialog')).toHaveTextContent('Draw');
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
});

it('lets a player request the missing final board without losing the last position', async () => {
  const { gameId, socket, snapshot } = openReturningGame();
  snapshot(socket);
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { reason: 'timeout', winner: 2 } },
      timestamp: new Date().toISOString(),
    });
  });
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  fireEvent.click(within(dialog).getByText('See the board'));
  const title = screen.getByRole('heading', { name: 'Last known position' });
  const retry = () => screen.queryByRole('button', { name: 'Retry final board' });
  act(() => {
    jest.advanceTimersByTime(1999);
  });
  expect(retry()).toBeNull();
  act(() => {
    jest.advanceTimersByTime(10000);
  });
  expect(io).toHaveBeenCalledTimes(1);

  const replacement = nextSocket();
  const button = screen.getByRole('button', { name: 'Retry final board' });
  button.focus();
  fireEvent.click(button);
  act(() => {
    jest.runAllTicks();
    replacement.socket.emit('connect');
  });
  expect(replacement.join.mock.calls).toEqual([[{ gameId }]]);
  expect(retry()).toBeNull();
  expect(screen.getByTestId('board-view')).toBeVisible();
  snapshot(replacement.socket, 'active');
  expect(title).toHaveTextContent('Last known position');
  expect(retryButton()).toBeDisabled();
  snapshot(replacement.socket, 'completed');
  expect(title).toHaveTextContent('Final board');
  expect(title).toHaveFocus();
  expect(screen.queryByRole('dialog')).toBeNull();
  act(() => {
    jest.advanceTimersByTime(10000);
  });
  expect(retry()).toBeNull();
  expect(io).toHaveBeenCalledTimes(2);
});

it('keeps Retry final board after a conflicting late winner until the right board arrives', async () => {
  const { position, outcome } = reviewRoom();
  position('paused');
  outcome(2);
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  fireEvent.click(within(dialog).getByText('See the board'));
  position('completed', 1);
  act(() => {
    jest.advanceTimersByTime(2000);
  });
  expect(screen.getByRole('heading', { name: 'Last known position' })).toBeVisible();
  expect(screen.getByRole('button', { name: 'Retry final board' })).toBeEnabled();
  position('completed', 2);
  expect(screen.queryByRole('button', { name: 'Retry final board' })).toBeNull();
  expect(screen.getByRole('heading', { name: 'Final board' })).toBeVisible();
  expect(io).toHaveBeenCalledTimes(1);
});

it('cancels the final board offer on a late snapshot without disturbing the player', async () => {
  const { position, outcome } = reviewRoom();
  position('paused');
  outcome(2);
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  fireEvent.click(within(dialog).getByText('See the board'));
  act(() => {
    jest.advanceTimersByTime(1999);
  });
  position('finished', 2);
  act(() => {
    jest.advanceTimersByTime(10000);
  });
  expect(screen.queryByRole('button', { name: 'Retry final board' })).toBeNull();
  expect(screen.getByRole('heading', { name: 'Final board' })).toHaveFocus();
  expect(io).toHaveBeenCalledTimes(1);
});

describe('hosted ending sounds', () => {
  function listen() {
    const endings: string[] = [];
    jest.spyOn(Sound, 'useSoundOptional').mockReturnValue({
      muted: false,
      volume: 1,
      turnStartSound: true,
      audioAvailable: true,
      toggleMute: jest.fn(),
      setVolume: jest.fn(),
      setPreference: jest.fn(),
      playSound(effect) {
        if (['victory', 'defeat', 'draw'].includes(effect)) endings.push(effect);
      },
    });
    return endings;
  }

  it.each([
    ['losing player', 1, 2, 'defeat'],
    ['winning player', 2, 2, 'victory'],
    ['spectator', 0, 2, 'victory'],
    ['draw', 1, undefined, 'draw'],
  ] as const)('waits for the first roster and plays once for a %s', (_, seat, winner, sound) => {
    const endings = listen();
    const game = createTestGameState({ numPlayers: 2, currentPlayer: 1 });
    const gameId = game.id;
    const timestamp = new Date().toISOString();
    const user = seat ? game.players[seat - 1] : { id: 'spectator' };
    jest.mocked(useAuth).mockReturnValue({ user } as unknown as ReturnType<typeof useAuth>);
    const { socket } = nextSocket();
    render(
      <MemoryRouter>
        <GameProvider>
          <BackendGameHost gameId={gameId} />
        </GameProvider>
      </MemoryRouter>
    );
    const gameResult = winner ? { reason: 'timeout', winner } : { reason: 'draw' };
    act(() => {
      socket.emit('connect');
      socket.emit('game_over', { type: 'game_over', data: { gameId, gameResult }, timestamp });
    });
    expect(screen.getByText('The final board is unavailable.')).toBeVisible();
    const early = [...endings];
    const gameState = {
      ...game,
      board: serializeBoardState(game.board),
      gameStatus: 'completed',
      currentPhase: 'game_over',
      winner,
    };
    act(() => {
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    });
    expect(screen.getByTestId('board-view')).toBeVisible();
    act(() => {
      socket.emit('game_over', { type: 'game_over', data: { gameId, gameResult }, timestamp });
    });
    expect({ early, endings }).toEqual({ early: [], endings: [sound] });
  });

  it('uses the retained playing seats when only the final board is missing', () => {
    const endings = listen();
    const { socket, gameId, snapshot } = openReturningGame();
    snapshot(socket);
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { reason: 'timeout', winner: 2 } },
        timestamp: new Date().toISOString(),
      });
    });
    // Allow the table's existing pause at the end of the game.
    act(() => {
      jest.advanceTimersByTime(2000);
    });
    expect(endings).toEqual(['defeat']);
    snapshot(socket, 'completed');
    expect(endings).toEqual(['defeat']);
  });
});

it.each(['late reply', 'manual retry', 'connected retry'])(
  'recovers the missing final board before the first position (%s)',
  (recovery) => {
    const game = createTestGameState({ numPlayers: 2, currentPlayer: 1 });
    const gameId = game.id;
    const timestamp = new Date().toISOString();
    jest
      .mocked(useAuth)
      .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
    const { socket, join } = nextSocket();
    render(
      <MemoryRouter>
        <GameProvider>
          <BackendGameHost gameId={gameId} />
        </GameProvider>
      </MemoryRouter>
    );
    const retry = () => screen.queryByRole('button', { name: 'Retry' });
    act(() => {
      socket.emit('connect');
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { reason: 'draw' } },
        timestamp,
      });
    });
    const connected = recovery === 'connected retry';
    if (connected) {
      act(() => {
        jest.advanceTimersByTime(2000);
      });
      expect(screen.getByRole('button', { name: 'Retry final board' })).toBeEnabled();
      expect(join).toHaveBeenCalledTimes(1);
    } else {
      expect(retry()).toBeNull();
      act(() => {
        socket.connected = false;
        socket.emit('disconnect', 'transport close');
        socket.io.emit('reconnect_attempt', 1);
        socket.connected = true;
        socket.emit('connect');
        jest.advanceTimersByTime(9999);
      });
      expect(retry()).toBeNull();
      act(() => {
        jest.advanceTimersByTime(1);
      });
      expect(screen.getByRole('heading', { name: 'Draw' })).toBeVisible();
      expect(join).toHaveBeenCalledTimes(2);
      expect(retry()).toBeEnabled();
    }
    let current = socket;
    if (recovery !== 'late reply') {
      const replacement = nextSocket();
      fireEvent.click(
        screen.getByRole('button', { name: connected ? 'Retry final board' : 'Retry' })
      );
      current = replacement.socket;
      act(() => {
        current.emit('connect');
      });
      expect(replacement.join.mock.calls).toEqual([[{ gameId }]]);
      expect(screen.getByText('Reconnecting to the final board…')).toBeVisible();
      expect(retry()).toBeNull();
      expect(screen.getByRole('heading', { name: 'Draw' })).toBeVisible();
    }
    act(() => {
      current.emit('game_state', {
        type: 'game_update',
        data: {
          gameId,
          gameState: { ...game, gameStatus: 'completed', board: serializeBoardState(game.board) },
        },
        timestamp,
      });
    });
    expect(screen.getByTestId('board-view')).toBeVisible();
    expect(screen.getByRole('dialog')).toHaveTextContent('Draw');
    expect(retry()).toBeNull();
    expect(io).toHaveBeenCalledTimes(recovery === 'late reply' ? 1 : 2);
  }
);

it('keeps the visible board and enables Retry only after the returning room times out', () => {
  const { gameId, join, snapshot } = openReturningGame();
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(9999);
  });
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(1);
  });
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(retryButton()).toBeEnabled();
  expect(join).toHaveBeenCalledTimes(2);
  expect(io).toHaveBeenCalledTimes(1);

  const retry = nextSocket();
  fireEvent.click(retryButton());
  expect(io).toHaveBeenCalledTimes(2);
  act(() => {
    retry.socket.emit('connect');
  });
  expect(retry.join).toHaveBeenCalledTimes(1);
  expect(retry.join).toHaveBeenCalledWith({ gameId });
  expect(retryButton()).toBeDisabled();
  snapshot(retry.socket);
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeVisible();
});

it.each(['completed', 'finished', 'abandoned'] as const)(
  'recovers a final board without a result on request (%s)',
  (gameStatus) => {
    const { gameId, game, socket, join } = openReturningGame();
    const timestamp = new Date().toISOString();
    const gameState = { ...game, board: serializeBoardState(game.board), gameStatus };
    const resultButton = () => screen.queryByRole('button', { name: 'Retry result' });
    act(() => {
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    });
    expect(resultButton()).toBeNull();
    act(() => {
      jest.advanceTimersByTime(2000);
    });
    expect(screen.getByTestId('board-view')).toBeVisible();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(resultButton()).toBeEnabled();
    expect(join).toHaveBeenCalledTimes(2);

    const replacement = nextSocket();
    fireEvent.click(screen.getByRole('button', { name: 'Retry result' }));
    expect(io).toHaveBeenCalledTimes(2);
    act(() => {
      replacement.socket.emit('connect');
      socket.emit('game_over', { data: { gameId, gameResult: { reason: 'timeout', winner: 1 } } });
      replacement.socket.emit('game_state', {
        type: 'game_update',
        data: { gameId, gameState: { ...gameState, gameStatus: 'active' } },
        timestamp,
      });
    });
    expect(replacement.join.mock.calls).toEqual([[{ gameId }]]);
    expect(screen.getByTestId('board-view')).toBeVisible();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(retryButton()).toBeDisabled();

    act(() => {
      replacement.socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameState, gameResult: { reason: 'abandonment', winner: 2 } },
        timestamp,
      });
      jest.advanceTimersByTime(10000);
    });
    expect(screen.getByRole('dialog')).toBeVisible();
    expect(resultButton()).toBeNull();
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
  }
);

it('cancels the result offer when a late draw arrives on the same connection', () => {
  const { gameId, game, socket, join } = openReturningGame();
  const timestamp = new Date().toISOString();
  const gameState = { ...game, board: serializeBoardState(game.board), gameStatus: 'completed' };
  const snapshot = () =>
    socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
  act(() => {
    snapshot();
  });
  act(() => {
    jest.advanceTimersByTime(1999);
  });
  expect(screen.queryByRole('button', { name: 'Retry result' })).toBeNull();
  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { reason: 'draw' } },
      timestamp,
    });
    snapshot();
  });
  act(() => {
    jest.advanceTimersByTime(10000);
  });
  expect(screen.getByRole('dialog')).toHaveTextContent('Draw');
  expect(screen.queryByRole('button', { name: 'Retry result' })).toBeNull();
  expect(join).toHaveBeenCalledTimes(2);
  expect(io).toHaveBeenCalledTimes(1);
});

it('removes the retry banner on a timely snapshot and never creates a replacement socket', () => {
  const { socket, join, snapshot } = openReturningGame();
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(9000);
  });
  snapshot(socket);
  act(() => {
    jest.advanceTimersByTime(1100);
  });
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(join).toHaveBeenCalledTimes(2);
  expect(io).toHaveBeenCalledTimes(1);
});

function returnToOpponentOffer() {
  const { socket, game, gameId } = openReturningGame();
  const replies = jest.fn();
  socket.on('ai_fallback_response', replies);
  const gameState = {
    ...game,
    board: serializeBoardState(game.board),
    players: game.players.map((p) =>
      p.playerNumber === 2 ? { ...p, type: 'ai', aiDifficulty: 7 } : p
    ),
  };
  const host = game.players[0];
  if (!host) throw new Error('Missing host');
  const send = (changes: Partial<AIFallbackMeta> = {}) => {
    const aiFallback = {
      hostId: host.id,
      offerId: 'first',
      playerNumber: 2,
      aiTier: 7,
      reason: 'timeout',
      ...changes,
    };
    socket.emit('game_state', {
      type: 'game_update',
      data: { gameId, gameState, validMoves: [], meta: { aiFallback } },
      timestamp: new Date().toISOString(),
    });
  };
  act(() => send());
  return { send, replies, gameId, gameState, socket };
}

it.each([
  ['retry', 'Try level 7 again'],
  ['local', 'Play a weaker opponent'],
])(
  "keeps the host's %s click when the same opponent offer arrives again before render",
  (action, name) => {
    const { send, replies, gameId } = returnToOpponentOffer();
    const button = screen.getByRole('button', { name });
    act(() => {
      send();
      button.click();
      send();
      button.click();
    });
    expect(replies.mock.calls).toEqual([[{ gameId, offerId: 'first', action }]]);
    expect(screen.getByRole('button', { name })).toBeDisabled();
  }
);

it.each([
  ['replacement', { offerId: 'second' }],
  ['level change', { aiTier: 8 }],
  ['new host', { hostId: 'player-3' }],
  ['retry restriction', { retryOnly: true }],
  ['seat change', { playerNumber: 3 }],
  ['reason change', { reason: 'requested_neural_net_unavailable' }],
] as const)('ignores the old opponent button after a %s', (_, changes) => {
  const { send, replies } = returnToOpponentOffer();
  const retry = screen.getByRole('button', { name: 'Try level 7 again' });
  act(() => {
    send(changes);
    retry.click();
  });
  expect(replies).not.toHaveBeenCalled();
});

it('requires fresh resignation intent after retrying a stalled three-seat return', () => {
  const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
  const { gameId, game, snapshot } = openReturningGame(() => {
    fireEvent.click(screen.getByTestId('resign-button'));
    expect(screen.getByTestId('resign-confirm-button')).toBeEnabled();
  });

  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  const replacement = nextSocket();
  fireEvent.click(retryButton());
  act(() => {
    replacement.socket.emit('connect');
  });
  expect(replacement.join).toHaveBeenCalledTimes(1);
  expect(replacement.join).toHaveBeenCalledWith({ gameId });
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
  fireEvent.keyDown(document.body, { key: 'r' });
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();

  snapshot(replacement.socket);
  expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  expect(screen.queryByTestId('resign-confirm-button')).not.toBeInTheDocument();
  expect(leave).not.toHaveBeenCalled();
  fireEvent.click(screen.getByTestId('resign-button'));
  fireEvent.click(screen.getByTestId('resign-confirm-button'));
  expect(leave).toHaveBeenCalledTimes(1);
  expect(leave).toHaveBeenCalledWith(gameId, 'active', game.players[0].id);
});

function livePrompts() {
  return screen
    .queryAllByTestId(/^sr-announcer-/)
    .map((region) => region.textContent)
    .join('');
}

describe('spoken turn availability', () => {
  it('silences the retained turn until the rejoined board arrives', () => {
    const { socket, snapshot } = openReturningGame();
    expect(livePrompts()).toBe('');
    snapshot(socket);
    expect(livePrompts()).toContain("TestPlayer2's turn");
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
    });
    expect(livePrompts()).toBe('');
    expect(screen.getByTestId('board-view')).toBeVisible();
    act(() => {
      socket.io.emit('reconnect_attempt', 1);
      socket.connected = true;
      socket.emit('connect');
    });
    expect(livePrompts()).toBe('');
    snapshot(socket);
    expect(livePrompts()).toContain("TestPlayer2's turn");
  });

  it('does not announce a turn while the computer is waiting for a human answer', () => {
    const { send, gameId, gameState, socket } = returnToOpponentOffer();
    expect(livePrompts()).toBe('');
    const resume = (aiFallback?: AIFallbackMeta) =>
      act(() => {
        socket.emit('game_state', {
          type: 'game_update',
          data: { gameId, gameState, validMoves: [], meta: aiFallback ? { aiFallback } : {} },
          timestamp: new Date().toISOString(),
        });
      });

    resume();
    expect(livePrompts()).toContain("TestPlayer2's turn");
    act(() => send({ offerId: 'second', retryOnly: true }));
    expect(livePrompts()).toBe('');
    // A completed weaker move reports the fallback without asking a question.
    resume({ playerNumber: 2, aiTier: 7, reason: 'timeout' });
    expect(livePrompts()).toContain("TestPlayer2's turn");
  });

  it('announces a timeout that ends the game instead of reviving the last turn', () => {
    const { socket, gameId } = returnToOpponentOffer();
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { reason: 'timeout', winner: 2 } },
        timestamp: new Date().toISOString(),
      });
    });
    expect(livePrompts()).toBe('Game over. TestPlayer2 won on time.');
  });
});

it('retires turn announcements during a pause on the same connection', () => {
  const { socket, snapshot, join } = openReturningGame();
  snapshot(socket);
  expect(livePrompts()).toContain("TestPlayer2's turn");

  snapshot(socket, 'paused');
  expect(livePrompts()).not.toMatch(/turn|seconds remaining/i);
  expect(screen.queryByText(/^(Game over|The last move|The game has ended)$/)).toBeNull();
  expect(screen.getByText('Game paused')).toBeVisible();
  expect(screen.queryByRole('dialog')).toBeNull();

  snapshot(socket);
  expect(screen.queryByText('Game paused')).toBeNull();
  expect(livePrompts()).toContain("TestPlayer2's turn");
  expect(join).toHaveBeenCalledTimes(2);
});

it('keeps a paused board until the server supplies a result without a new board', () => {
  const { socket, gameId, snapshot } = openReturningGame();
  snapshot(socket, 'paused');
  expect(screen.queryByText('Game over')).toBeNull();
  expect(screen.getByText('Game paused')).toBeVisible();

  act(() => {
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { reason: 'timeout', winner: 2 } },
      timestamp: new Date().toISOString(),
    });
  });
  expect(screen.queryByText('Game paused')).toBeNull();
  expect(livePrompts()).toBe('Game over. TestPlayer2 won on time.');
  act(() => {
    jest.advanceTimersByTime(2000);
  });
  expect(screen.getByRole('dialog')).toHaveTextContent('Player 2 won');
  expect(screen.getByTestId('board-view')).toBeVisible();
});

it('a final snapshot cancels the turn prompt even before the result arrives', () => {
  const { socket, snapshot } = openReturningGame();
  snapshot(socket, 'completed');
  expect(livePrompts()).not.toMatch(/turn|seconds remaining/i);
  expect(screen.queryByText('Game paused')).toBeNull();
});

it('only answers the reissued choice after a paused game resumes', () => {
  const { socket, gameId, game } = openReturningGame();
  const replies = jest.fn();
  socket.on('player_choice_response', replies);
  const choice: LineOrderChoice = {
    id: 'lines',
    gameId,
    type: 'line_order',
    playerNumber: 1,
    prompt: 'Which line first?',
    options: ['row', 'column'].map((lineId) => ({
      lineId,
      moveId: 'process-' + lineId,
      markerPositions: [1, 2, 3].map((i) => (lineId === 'row' ? { x: i, y: 2 } : { x: 2, y: i })),
    })),
  };
  for (const line of choice.options) {
    for (const position of line.markerPositions) addMarker(game.board, position, 1);
  }
  const restore = (gameStatus: 'paused' | 'active', timeoutMs: number) => {
    const gameState = {
      ...game,
      board: serializeBoardState(game.board),
      gameStatus,
      currentPlayer: 1,
      currentPhase: 'line_processing',
    };
    socket.emit('game_state', {
      type: 'game_update',
      data: { gameId, gameState, validMoves: [] },
      timestamp: new Date().toISOString(),
    });
    socket.emit('player_choice_required', { ...choice, timeoutMs });
  };

  act(() => restore('paused', 5000));
  expect(screen.getByText('Game paused')).toBeVisible();
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(screen.queryAllByRole('option')).toHaveLength(0);
  expect(replies).not.toHaveBeenCalled();

  act(() => restore('active', 2000));
  expect(screen.queryByText('Game paused')).toBeNull();
  const [previous] = screen.getAllByRole('option');
  if (!previous) throw new Error('Missing first line');
  act(() => {
    // A second pause can arrive before the old controls leave the screen.
    restore('paused', 1500);
    previous.click();
  });
  expect(screen.getByText('Game paused')).toBeVisible();
  expect(livePrompts()).not.toMatch(/turn|seconds remaining/i);
  expect(replies).not.toHaveBeenCalled();
  expect(screen.queryAllByRole('option')).toHaveLength(0);

  act(() => restore('active', 1000));
  const [, column] = screen.getAllByRole('option');
  if (!column) throw new Error('Missing second line');
  expect(column).toBeEnabled();
  fireEvent.click(column);
  expect(replies.mock.calls).toEqual([
    [
      {
        choiceId: choice.id,
        choiceType: choice.type,
        playerNumber: 1,
        selectedOption: choice.options[1],
      },
    ],
  ]);
});

it.each([
  ['hex8', 'line_processing', 'press'],
  ['hex8', 'territory_processing', 'pulse'],
  ['hex8', 'forced_elimination', 'press'],
  ['hexagonal', 'forced_elimination', 'pulse'],
  ['hexagonal', 'territory_processing', 'press'],
  ['hex8', 'line_processing', 'cube'],
] as const)(
  'handles a %s restored stack payment without a question (%s, %s)',
  (boardType, currentPhase, check) => {
    const game = createTestGameState({ boardType, currentPlayer: 1, currentPhase, numPlayers: 2 });
    const cube = (x: number) => ({ x, y: 0, z: -x });
    addStack(game.board, cube(-1), 1, 2);
    addStack(game.board, cube(1), 1, 2);
    const { gameId, socket } = openReturningGame(undefined, game);
    const paid = jest.fn();
    socket.on('player_move_by_id', paid);
    const type =
      currentPhase === 'forced_elimination' ? 'forced_elimination' : 'eliminate_rings_from_stack';
    const validMoves = [-1, 1].map((x) => ({
      type,
      id: 'pay-' + x,
      player: 1,
      moveNumber: 1,
      to: x < 0 || check === 'cube' ? cube(x) : { x, y: 0 },
    }));
    act(() => {
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId,
          gameState: { ...game, board: serializeBoardState(game.board) },
          validMoves,
        },
        timestamp: new Date().toISOString(),
      });
    });
    const board = screen.getByTestId('board-view');
    const target = board.querySelector('button[data-x="1"][data-y="0"][data-z="-1"]');
    if (!target) throw new Error('Missing right stack');
    if (check !== 'press') {
      expect(target).toHaveClass('decision-pulse-elimination');
      expect(board.querySelectorAll('.decision-pulse-elimination')).toHaveLength(2);
    }
    expect(paid).not.toHaveBeenCalled();
    fireEvent.click(target);
    expect(paid.mock.calls).toEqual([[{ gameId, moveId: 'pay-1' }]]);
    if (check !== 'cube') expect(validMoves[1]?.to).not.toHaveProperty('z');
  }
);

it.each([
  ['hex8', 'pulse'],
  ['hex8', 'press'],
  ['hex8', 'cube'],
  ['hexagonal', 'press'],
] as const)('handles a %s hex payment after reconnect (%s)', (boardType, test) => {
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'line_processing',
    numPlayers: 2,
  });
  const left = { x: -1, y: 0, z: 1 };
  const right = { x: 1, y: 0, z: -1 };
  addStack(game.board, left, 1, 2);
  addStack(game.board, right, 1, 2);
  const { gameId, socket, snapshot } = openReturningGame(undefined, game);
  snapshot(socket);
  const replied = jest.fn();
  const moved = jest.fn();
  socket.on('player_choice_response', replied);
  socket.on('player_move', moved);
  const options = [left, right].map((cell) => ({
    stackPosition: test === 'cube' ? cell : { x: cell.x, y: cell.y },
    moveId: 'pay-' + cell.x,
    capHeight: 2,
    totalHeight: 2,
    ringsToEliminate: 1,
  }));
  act(() => {
    socket.emit('player_choice_required', {
      gameId,
      id: 'cost',
      type: 'ring_elimination',
      eliminationContext: 'line',
      playerNumber: 1,
      prompt: 'Which stack?',
      options,
    });
  });
  const button = (x: number) => {
    const cell = screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${x}"][data-y="0"][data-z="${-x}"]`);
    if (!cell) throw new Error('Missing payment cell');
    return cell;
  };
  if (test !== 'press') {
    expect(button(-1)).toHaveClass('decision-pulse-elimination');
    expect(button(1)).toHaveClass('decision-pulse-elimination');
  }
  fireEvent.click(button(1));
  expect(replied).toHaveBeenCalledTimes(1);
  expect(replied.mock.calls[0][0].selectedOption).toBe(options[1]);
  if (test !== 'cube') expect(options[1]?.stackPosition).not.toHaveProperty('z');
  expect(moved).not.toHaveBeenCalled();
});

function tapArea(target: Element, time: number) {
  for (const type of ['pointerdown', 'click']) {
    const event = new MouseEvent(type, { bubbles: true, detail: 1, clientX: 180, clientY: 288 });
    Object.defineProperty(event, 'timeStamp', { value: time });
    fireEvent(target, event);
  }
}

it.each([
  ['hex8', 'pulse'],
  ['hex8', 'press'],
  ['hexagonal', 'press'],
  ['hex8', 'representative'],
  ['hex8', 'repeat'],
  ['hex8', 'overlap'],
  ['hex8', 'unavailable'],
  ['hex8', 'replaced'],
  ['hex8', 'cube'],
] as const)('handles a %s restored claim without a question (%s)', (boardType, check) => {
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'territory_processing',
    numPlayers: 2,
  });
  addStack(game.board, { x: -1, y: 0, z: 1 }, 1, 2);
  const { gameId, socket } = openReturningGame(undefined, game);
  const sent = jest.fn();
  const replied = jest.fn();
  socket.on('player_move_by_id', sent);
  socket.on('player_choice_response', replied);
  const start = { x: 1, y: 0 };
  const end = check === 'cube' ? { x: 2, y: 0, z: -2 } : { x: 2, y: 0 };
  const claim = {
    type: 'choose_territory_option',
    id: 'area',
    player: 1,
    moveNumber: 1,
    to: check === 'representative' ? end : start,
    ...(check === 'representative'
      ? {}
      : {
          disconnectedRegions: [
            { spaces: [start, end], controllingPlayer: 1, isDisconnected: true },
          ],
        }),
  };
  const other = { type: claim.type, id: 'other', player: 1, moveNumber: 1, to: { ...end, z: -2 } };
  const skip = {
    type: 'skip_territory_processing',
    id: 'skip',
    player: 1,
    moveNumber: 1,
    to: { x: 0, y: 0 },
  };
  const restore = (shared: boolean) =>
    act(() => {
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId,
          gameState: { ...game, board: serializeBoardState(game.board) },
          validMoves: shared ? [claim, other, skip] : [claim, { ...other, player: 2 }, skip],
        },
        timestamp: new Date().toISOString(),
      });
    });
  const shared = check === 'repeat' || check === 'overlap' || check === 'replaced';
  restore(shared);
  const button = (x: number) => {
    const cell = screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${x}"][data-y="0"][data-z="${-x}"]`);
    if (!cell) throw new Error('Missing region cell');
    return cell;
  };
  if (check === 'unavailable') {
    act(() => {
      socket.emit('player_choice_required', {
        gameId,
        playerNumber: 1,
        id: 'missing',
        type: 'region_order',
        options: [],
      });
    });
    expect(button(2)).not.toHaveClass('decision-pulse-territory');
    fireEvent.click(button(2));
    expect(sent).not.toHaveBeenCalled();
    return;
  }
  expect(button(0)).not.toHaveClass('decision-pulse-territory');
  fireEvent.click(button(0));
  expect(sent).not.toHaveBeenCalled();
  if (check === 'pulse') {
    expect(button(1)).toHaveClass('decision-pulse-territory');
    expect(button(2)).toHaveClass('decision-pulse-territory');
  }
  if (check === 'repeat') tapArea(button(2), 1000);
  else fireEvent.click(button(2));
  if (shared) {
    expect(sent).not.toHaveBeenCalled();
    const dialog = within(screen.getByTestId('territory-region-choice-overlay'));
    const [first, second] = dialog.getAllByRole('button');
    if (!first || !second) throw new Error('Missing territory choices');
    if (check === 'repeat') {
      tapArea(first, 1080);
      expect(sent).not.toHaveBeenCalled();
      tapArea(dialog.getByRole('button', { name: 'Back to the board' }), 1400);
      expect(screen.queryByTestId('territory-region-choice-overlay')).toBeNull();
      tapArea(button(1), 1480);
      expect(sent).not.toHaveBeenCalled();
      tapArea(button(1), 1800);
    } else if (check === 'replaced') {
      restore(false);
      expect(screen.queryByTestId('territory-region-choice-overlay')).toBeNull();
      fireEvent.click(second);
      expect(sent).not.toHaveBeenCalled();
      fireEvent.click(button(2));
    } else fireEvent.click(second);
  }
  expect(sent.mock.calls).toEqual([[{ gameId, moveId: check === 'overlap' ? 'other' : 'area' }]]);
  expect(replied).not.toHaveBeenCalled();
  expect(start).not.toHaveProperty('z');
});

it.each([
  ['hex8', 'pulse'],
  ['hex8', 'press'],
  ['hex8', 'mapped'],
  ['hex8', 'representative'],
  ['hex8', 'overlap'],
  ['hexagonal', 'press'],
] as const)('handles %s hex claims on return (%s)', (boardType, test) => {
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'territory_processing',
    numPlayers: 2,
  });
  addStack(game.board, { x: -1, y: 0, z: 1 }, 1, 2);
  const start = { x: 1, y: 0 };
  const end = { x: 2, y: 0 };
  const mapped = test === 'mapped' || test === 'representative';
  if (mapped) {
    game.board.territories.set(test === 'mapped' ? 'a' : 'old', {
      controllingPlayer: 1,
      isDisconnected: true,
      spaces:
        test === 'mapped'
          ? [start, end]
          : [
              { ...start, z: -1 },
              { ...end, z: -2 },
            ],
    });
  }
  const { gameId, socket, snapshot } = openReturningGame(undefined, game);
  snapshot(socket);
  const replied = jest.fn();
  const moved = jest.fn();
  socket.on('player_choice_response', replied);
  socket.on('player_move', moved);
  const claim = {
    regionId: 'a',
    moveId: 'claim-a',
    size: 2,
    representativePosition: start,
    ...(mapped ? {} : { spaces: [start, end] }),
  };
  const other = {
    regionId: 'b',
    moveId: 'claim-b',
    size: 1,
    representativePosition: { ...end, z: -2 },
    spaces: [{ ...end, z: -2 }],
  };
  const skip = {
    regionId: 'skip',
    moveId: 'skip',
    size: 0,
    representativePosition: { x: 0, y: 0 },
  };
  act(() => {
    socket.emit('player_choice_required', {
      gameId,
      id: 'claim',
      type: 'region_order',
      playerNumber: 1,
      prompt: 'Claim?',
      options: test === 'overlap' ? [claim, other, skip] : [claim, skip],
    });
  });
  const button = (x: number) => {
    const cell = screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${x}"][data-y="0"][data-z="${-x}"]`);
    if (!cell) throw new Error('Missing region cell');
    return cell;
  };
  expect(button(0)).not.toHaveClass('decision-pulse-territory');
  fireEvent.click(button(0));
  expect(replied).not.toHaveBeenCalled();
  if (test === 'pulse') {
    expect(button(1)).toHaveClass('decision-pulse-territory');
    expect(button(2)).toHaveClass('decision-pulse-territory');
  }
  fireEvent.click(button(2));
  if (test === 'overlap') {
    expect(replied).not.toHaveBeenCalled();
    const dialog = within(screen.getByTestId('territory-region-choice-overlay'));
    const [first] = dialog.getAllByRole('button');
    if (!first) throw new Error('Missing first claim');
    // These cells are neighbours on different rows of the hex grid.
    const picture = within(first).getByTestId('spaces-picture');
    const marked = Array.from(picture.querySelectorAll('rect[data-marked]'));
    expect(marked).toHaveLength(2);
    expect(marked[0]?.getAttribute('y')).not.toBe(marked[1]?.getAttribute('y'));
    fireEvent.click(first);
  }
  expect(replied).toHaveBeenCalledTimes(1);
  expect(replied.mock.calls[0][0].selectedOption).toBe(claim);
  expect(claim.representativePosition).not.toHaveProperty('z');
  expect(moved).not.toHaveBeenCalled();
});

describe.each(['square8', 'hex8'] as const)('%s line touch', (boardType) => {
  it.each([
    'late question',
    'new question',
    'new move',
    'different markers',
    'paid line',
    'same choices',
    'overlap',
  ])('only claims the markers touched after a reconnect (%s)', (change) => {
    const game = createTestGameState({
      boardType,
      currentPlayer: 1,
      currentPhase: 'line_processing',
      numPlayers: 2,
    });
    const hex = boardType === 'hex8';
    addStack(game.board, hex ? { x: 2, y: -1, z: -1 } : { x: 2, y: 1 }, 1, 2);
    const row = Array.from({ length: 6 }, (_, i) => ({ x: hex ? i - 3 : i, y: 0 }));
    const markers = row.map(({ x, y }) => (hex ? { x, y, z: -x } : { x, y }));
    for (const pos of markers) addMarker(game.board, pos, 1);
    const { gameId, socket, snapshot } = openReturningGame(undefined, game);
    snapshot(socket);
    const answer = jest.fn();
    socket.on('player_choice_response', answer);
    const offer = (fresh: boolean) => {
      const cells = fresh ? markers : row;
      const left = { optionId: 'left', positions: cells.slice(0, 4), isCollapseAll: false };
      const right = {
        optionId: fresh && change === 'new move' ? 'other' : 'right',
        positions: fresh && change === 'different markers' ? cells.slice(1, 5) : cells.slice(2),
        isCollapseAll: false,
      };
      const paid = { optionId: 'right', positions: cells, isCollapseAll: true };
      const segments =
        fresh && change === 'paid line'
          ? [paid]
          : change === 'overlap'
            ? [{ ...paid, optionId: 'all' }, left, right]
            : fresh
              ? [right, left]
              : [left, right];
      const id = fresh && change === 'new question' ? 'another' : 'line';
      act(() => {
        socket.emit('player_choice_required', {
          gameId,
          id,
          playerNumber: 1,
          prompt: 'Which markers?',
          type: 'line_reward_option',
          options: segments.map((segment) =>
            segment.isCollapseAll
              ? 'option_1_collapse_all_and_eliminate'
              : 'option_2_min_collapse_no_elimination'
          ),
          segments,
          linePositions: cells,
        });
      });
      return {
        choiceId: id,
        choiceType: 'line_reward_option',
        playerNumber: 1,
        selectedOption: right.optionId,
      };
    };
    if (change !== 'late question') offer(false);
    const target = () =>
      screen.getByTestId('board-view').querySelector(`button[data-x="${row[4].x}"][data-y="0"]`);
    const cell = target();
    if (!cell) throw new Error('Missing marker');
    const down = () => fireEvent.touchStart(cell, { touches: [{ clientX: 5, clientY: 5 }] });
    const up = () => fireEvent.touchEnd(cell, { touches: [] });
    const click = () => {
      const event = new MouseEvent('click', { bubbles: true, cancelable: true, detail: 1 });
      Object.defineProperty(event, 'pointerType', { value: 'touch' });
      fireEvent(cell, event);
    };
    down();
    const held = change === 'paid line' || change === 'new question';
    if (!held) up();
    const expected = offer(true);
    expect(target()).toBe(cell);
    if (held) up();
    act(() => {
      jest.advanceTimersByTime(350);
    });
    click();
    if (change !== 'same choices') {
      expect(answer).not.toHaveBeenCalled();
      if (change === 'overlap') return;
      down();
      up();
      click();
    }
    expect(answer.mock.calls).toEqual([[expected]]);
  });
});

it.each([
  ['hex8', 'order'],
  ['hex8', 'group'],
  ['hex8', 'overlap'],
  ['hexagonal', 'overlap'],
  ['hex8', 'one end'],
  ['hexagonal', 'one end'],
  ['hex8', 'context'],
] as const)('handles %s line markers on return (%s)', (boardType, test) => {
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'line_processing',
    numPlayers: 2,
  });
  addStack(game.board, { x: 2, y: -1, z: -1 }, 1, 2);
  const row = [-2, -1, 0, 1, 2].map((x) => ({ x, y: 0 }));
  const markers = row.map(({ x, y }) => ({ x, y, z: -x - y }));
  for (const pos of markers) addMarker(game.board, pos, 1);
  const lines = [
    { lineId: 'row', moveId: 'row-first', markerPositions: row },
    {
      lineId: 'column',
      moveId: 'column-first',
      markerPositions: [-1, 0, 1, 2].map((y) => ({ x: 0, y })),
    },
  ];
  if (test === 'order') {
    for (const { x, y } of lines[1].markerPositions) addMarker(game.board, { x, y, z: -x - y }, 1);
  }
  const { gameId, socket, snapshot } = openReturningGame(undefined, game);
  snapshot(socket);
  const replied = jest.fn();
  const moved = jest.fn();
  socket.on('player_choice_response', replied);
  socket.on('player_move', moved);
  const question = { gameId, id: 'line', playerNumber: 1, prompt: 'Which markers?' };
  const button = (x: number) => {
    const cell = screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${x}"][data-y="0"][data-z="${-x}"]`);
    if (!cell) throw new Error('Missing line marker');
    return cell;
  };
  if (test === 'order') {
    act(() => {
      socket.emit('player_choice_required', { ...question, type: 'line_order', options: lines });
    });
    expect(button(2)).toHaveClass('line-formation-burst');
    fireEvent.click(screen.getAllByRole('option')[0]);
    expect(replied.mock.calls[0][0].selectedOption).toBe(lines[0]);
    return;
  }
  const free = [
    { optionId: 'left', positions: row.slice(0, 4), isCollapseAll: false },
    { optionId: 'right', positions: row.slice(1), isCollapseAll: false },
  ];
  const segments =
    test === 'one end'
      ? free
      : test === 'context'
        ? [free[0]]
        : [{ optionId: 'paid', positions: markers, isCollapseAll: true }, ...free];
  act(() => {
    socket.emit('player_choice_required', {
      ...question,
      type: 'line_reward_option',
      options: segments.map((segment) =>
        segment.isCollapseAll
          ? 'option_1_collapse_all_and_eliminate'
          : 'option_2_min_collapse_no_elimination'
      ),
      segments,
      linePositions: row,
    });
  });
  if (test === 'group') {
    expect(button(1)).toHaveClass(
      'line-segment-collapse-all',
      'line-segment-min-1',
      'line-segment-min-2'
    );
    expect(button(1)).not.toHaveClass('line-segment-context');
  } else if (test === 'context') {
    expect(button(2)).toHaveClass('line-segment-context');
    fireEvent.click(button(2));
    expect(replied).not.toHaveBeenCalled();
  } else {
    if (test === 'overlap') {
      // The paid option uses cube cells. The free options describe the same cells as axial pairs.
      fireEvent.click(button(1));
      expect(replied).not.toHaveBeenCalled();
      const parts = screen.getAllByRole('button', { name: /4 .*free/i });
      expect(parts).toHaveLength(2);
      fireEvent.click(parts[1]);
    } else {
      fireEvent.click(button(2));
    }
    expect(replied.mock.calls).toEqual([
      [
        {
          choiceId: 'line',
          choiceType: 'line_reward_option',
          playerNumber: 1,
          selectedOption: 'right',
        },
      ],
    ]);
  }
  expect(row[4]).not.toHaveProperty('z');
  expect(moved).not.toHaveBeenCalled();
});

it.each([
  ['paid ID on a free segment', { optionId: 'whole' }],
  ['repeated free ID', { optionId: 'first' }],
  ['blank ID', { optionId: ' ' }],
  ['missing ID', { optionId: undefined }],
  ['wrong ring cost', { isCollapseAll: true }],
  ['missing ring cost', { isCollapseAll: undefined }],
  ['missing segment', 'missing'],
  ['empty markers', { positions: [] }],
  ['legacy without segments', 'absent'],
  ['legacy empty segments', 'empty'],
] as const)('handles a reissued line reward with %s', (_, damage) => {
  const game = createTestGameState({
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'line_processing',
    numPlayers: 2,
  });
  const row = [1, 2, 3, 4, 5].map((x) => ({ x, y: 2 }));
  for (const pos of row) addMarker(game.board, pos, 1);
  addStack(game.board, { x: 1, y: 3 }, 1, 2);
  const { gameId, socket, snapshot } = openReturningGame(undefined, game);
  snapshot(socket);
  const replied = jest.fn();
  socket.on('player_choice_response', replied);
  const all = 'option_1_collapse_all_and_eliminate';
  const part = 'option_2_min_collapse_no_elimination';
  const offer = {
    id: 'claim-line',
    gameId,
    playerNumber: 1,
    prompt: 'Which part?',
    type: 'line_reward_option',
    linePositions: row,
    options: [all, part, part],
  };
  const present = (data: object) => socket.emit('player_choice_required', { ...offer, ...data });
  if (damage === 'empty' || damage === 'absent') {
    act(() => {
      present({
        options: [all, part],
        ...(damage === 'empty' ? { segments: [] } : {}),
      });
    });
    fireEvent.click(screen.getByRole('button', { name: /take part of it for free/i }));
    expect(replied.mock.calls).toEqual([
      [
        {
          choiceId: 'claim-line',
          choiceType: 'line_reward_option',
          playerNumber: 1,
          selectedOption: part,
        },
      ],
    ]);
    return;
  }
  const whole = { optionId: 'whole', positions: row, isCollapseAll: true };
  const left = { optionId: 'first', positions: row.slice(0, 4), isCollapseAll: false };
  const right = { optionId: 'last', positions: row.slice(1), isCollapseAll: false };
  const segments = [whole, left, right];
  const freeButtons = () => screen.queryAllByRole('button', { name: /4 .*free/i });
  act(() => {
    present({ segments });
  });
  const [old] = freeButtons();
  expect(old).toBeEnabled();

  const broken = damage === 'missing' ? [whole, left] : [whole, left, { ...right, ...damage }];
  act(() => {
    present({ segments: broken });
    old.click();
  });
  expect(replied).not.toHaveBeenCalled();
  // The server resolves an ID to the first matching move. Never let a free button
  // select the whole line or a different free segment.
  const stale = freeButtons();
  if (stale[1]) fireEvent.click(stale[1]);
  expect(replied).not.toHaveBeenCalled();
  expect(stale).toHaveLength(0);

  act(() => {
    present({ segments });
  });
  const restored = freeButtons();
  expect(restored).toHaveLength(2);
  fireEvent.click(restored[1]);
  expect(replied.mock.calls).toEqual([
    [
      {
        choiceId: 'claim-line',
        choiceType: 'line_reward_option',
        playerNumber: 1,
        selectedOption: 'last',
      },
    ],
  ]);
});

it.each([
  ['hex8', 'capture', 'question'],
  ['hexagonal', 'chain_capture', 'question'],
  ['hex8', 'capture', 'pulses'],
  ['hex8', 'chain_capture', 'targets'],
  ['hex8', 'capture', 'press'],
  ['hex8', 'chain_capture', 'press'],
  ['hexagonal', 'capture', 'press'],
  ['hexagonal', 'chain_capture', 'press'],
  ['hex8', 'capture', 'cube'],
] as const)('plays a %s hex capture on return (%s, %s)', (boardType, currentPhase, check) => {
  const game = createTestGameState({ boardType, currentPlayer: 1, currentPhase, numPlayers: 2 });
  const cube = (x: number) => ({ x, y: 0, z: -x });
  const point = (x: number) => (check === 'cube' ? cube(x) : { x, y: 0 });
  addStack(game.board, cube(-1), 1, 2);
  addStack(game.board, cube(1), 2, 1);
  const { socket, gameId } = openReturningGame(undefined, game);
  const moves = jest.fn();
  socket.on('player_move', moves);
  const type = currentPhase === 'capture' ? 'overtaking_capture' : 'continue_capture_segment';
  const jumps = [2, 3].map((x) => ({
    type,
    id: 'jump-' + x,
    player: 1,
    moveNumber: 1,
    from: point(-1),
    captureTarget: point(1),
    to: point(x),
  }));
  const skip = { type: 'skip_capture', id: 'skip', player: 1, moveNumber: 1, to: cube(0) };
  act(() => {
    socket.emit('game_state', {
      type: 'game_update',
      data: {
        gameId,
        gameState: { ...game, board: serializeBoardState(game.board) },
        validMoves: currentPhase === 'capture' ? [...jumps, skip] : jumps,
      },
      timestamp: new Date().toISOString(),
    });
  });
  const cell = (x: number) => {
    const button = screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${x}"][data-y="0"][data-z="${-x}"]`);
    if (!button) throw new Error('Missing hex');
    return button;
  };
  expect(moves).not.toHaveBeenCalled();
  if (check === 'question') {
    const replies = jest.fn();
    socket.on('player_choice_response', replies);
    const options = jumps.map((jump) => ({
      targetPosition: jump.captureTarget,
      landingPosition: jump.to,
      capturedCapHeight: 1,
    }));
    act(() => {
      socket.emit('player_choice_required', {
        gameId,
        id: 'where',
        type: 'capture_direction',
        playerNumber: 1,
        prompt: 'Which landing?',
        options,
      });
    });
    expect(cell(1)).toHaveClass('capture-target-pulse');
    expect(cell(3)).toHaveClass('decision-pulse-capture');
    // A press behind the question cannot send a regular move.
    fireEvent.click(cell(3));
    expect(moves).not.toHaveBeenCalled();
    expect(replies).not.toHaveBeenCalled();
    fireEvent.click(screen.getAllByRole('option')[1]);
    expect(replies).toHaveBeenCalledTimes(1);
    expect(replies.mock.calls[0][0].selectedOption).toBe(options[1]);
    expect(moves).not.toHaveBeenCalled();
    return;
  }
  if (check === 'pulses') {
    expect(cell(1)).toHaveClass('capture-target-pulse');
    expect(cell(2)).toHaveClass('decision-pulse-capture');
    expect(cell(3)).toHaveClass('decision-pulse-capture');
  }
  if (check === 'targets') {
    expect(cell(-1)).toHaveAttribute('aria-pressed', 'true');
    for (const x of [2, 3]) expect(cell(x)).toHaveAccessibleName(/valid move target/i);
  }
  fireEvent.click(cell(3));
  expect(moves).toHaveBeenCalledTimes(1);
  const [answer] = moves.mock.calls[0];
  expect(answer.gameId).toBe(gameId);
  expect(answer.move.moveType).toBe(type);
  expect(JSON.parse(answer.move.position)).toEqual({
    from: point(-1),
    captureTarget: point(1),
    to: point(3),
  });
});

it.each([
  ['hex8', 'two-part key'],
  ['hex8', 'three-part key'],
  ['hex8', 'mixed origin'],
  ['hex8', 'pick'],
  ['hex8', 'jump'],
  ['hexagonal', 'pick'],
  ['hexagonal', 'jump'],
  ['hex8', 'cube'],
] as const)('plays a %s hex movement on return (%s)', (boardType, check) => {
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'movement',
    numPlayers: 2,
  });
  const cube = (x: number) => ({ x, y: 0, z: -x });
  const offer = (x: number) => (check === 'cube' ? cube(x) : { x, y: 0 });
  const other = { x: -1, y: 2, z: -1 };
  addStack(game.board, cube(-1), 1, 1);
  addStack(game.board, other, 1, 1);
  if (check === 'jump') addStack(game.board, cube(1), 2, 1);
  if (check !== 'pick' && check !== 'mixed origin')
    game.mustMoveFromStackKey = check === 'two-part key' ? '-1,0' : '-1,0,1';
  const { socket, gameId } = openReturningGame(undefined, game);
  const moves = jest.fn();
  socket.on('player_move', moves);
  const from = offer(-1);
  const to = offer(2);
  const jump = check === 'jump';
  const intended = {
    id: 'play',
    moveNumber: 1,
    player: 1,
    type: jump ? 'overtaking_capture' : 'move_stack',
    from,
    to,
    ...(jump ? { captureTarget: offer(1) } : {}),
  };
  const validMoves = [
    {
      id: 'other',
      moveNumber: 1,
      player: 1,
      type: 'move_stack',
      from: check === 'pick' ? other : check === 'mixed origin' ? cube(-1) : from,
      to: check === 'pick' ? { x: 1, y: 2, z: -3 } : offer(-2),
    },
    intended,
  ];
  act(() => {
    socket.emit('game_state', {
      type: 'game_update',
      data: { gameId, gameState: { ...game, board: serializeBoardState(game.board) }, validMoves },
      timestamp: new Date().toISOString(),
    });
  });
  const cell = (x: number) => {
    const button = screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${x}"][data-y="0"][data-z="${-x}"]`);
    if (!button) throw new Error('Missing hex');
    return button;
  };
  if (check === 'pick') fireEvent.click(cell(-1));
  if (check !== 'jump') {
    expect(cell(-1)).toHaveAttribute('aria-pressed', 'true');
    expect(cell(2)).toHaveAccessibleName(/valid move target/i);
  }
  expect(moves).not.toHaveBeenCalled();
  fireEvent.click(cell(2));
  expect(moves).toHaveBeenCalledTimes(1);
  const [answer] = moves.mock.calls[0];
  expect(answer.gameId).toBe(gameId);
  expect(answer.move.moveType).toBe(intended.type);
  expect(JSON.parse(answer.move.position)).toEqual({
    from,
    to,
    ...(jump ? { captureTarget: offer(1) } : {}),
  });
});

it('answers a refreshed line prompt only on the replacement socket after Retry', () => {
  const { gameId, socket } = openReturningGame();
  const oldReply = jest.fn();
  socket.on('player_choice_response', oldReply);
  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  const replacement = nextSocket();
  const reply = jest.fn();
  replacement.socket.on('player_choice_response', reply);
  fireEvent.click(retryButton());
  act(() => {
    replacement.socket.emit('connect');
  });
  expect(replacement.join).toHaveBeenCalledWith({ gameId });

  const state = createTestGameState({
    id: gameId,
    numPlayers: 3,
    currentPlayer: 1,
    currentPhase: 'line_processing',
  });
  const options = ['row', 'column'].map((lineId) => {
    const markerPositions = [1, 2, 3].map((i) =>
      lineId === 'row' ? { x: i, y: 2 } : { x: 2, y: i }
    );
    for (const pos of markerPositions) addMarker(state.board, pos, 1);
    return { lineId, moveId: 'line-' + lineId, markerPositions };
  });
  function resume(timeoutMs: number, offered = options) {
    replacement.socket.emit('game_state', {
      type: 'game_update',
      data: {
        gameId,
        gameState: { ...state, board: serializeBoardState(state.board) },
        validMoves: [],
      },
      timestamp: new Date().toISOString(),
    });
    replacement.socket.emit('player_choice_required', {
      gameId,
      id: 'lines',
      type: 'line_order',
      prompt: 'Choose a line',
      playerNumber: 1,
      options: offered,
      timeoutMs,
    } satisfies LineOrderChoice);
  }

  // A partial resend must not crash the board or leave just one answer.
  act(() => {
    resume(6000);
    replacement.socket.emit('player_choice_required', {
      gameId,
      id: 'lines',
      type: 'line_order',
      prompt: 'Choose a line',
      playerNumber: 1,
      options: [options[0], { ...options[1], markerPositions: null }],
      timeoutMs: 5500,
    });
  });
  expect(screen.queryByRole('option')).not.toBeInTheDocument();
  expect(screen.getByTestId('resign-button')).toBeInTheDocument();
  expect(reply).not.toHaveBeenCalled();

  // A prompt without any buttons must not trap the player in a modal.
  act(() => resume(5200, []));
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  expect(reply).not.toHaveBeenCalled();

  act(() => resume(5000));
  const [oldButton] = screen.getAllByRole('option');
  act(() => {
    // A fresh snapshot can arrive before the previous button leaves the screen.
    resume(1500);
    oldButton.click();
  });
  expect(reply).not.toHaveBeenCalled();
  const [first, second] = screen.getAllByRole('option');
  expect(first).toBeEnabled();
  expect(first).toHaveFocus();
  expect(second).toBeEnabled();
  fireEvent.click(second);
  expect(reply.mock.calls).toEqual([
    [{ choiceId: 'lines', choiceType: 'line_order', playerNumber: 1, selectedOption: options[1] }],
  ]);
  expect(oldReply).not.toHaveBeenCalled();
  expect(screen.queryByRole('option')).not.toBeInTheDocument();
});

async function reviewOpening(reason: 'timeout' | 'resignation', winner: number) {
  const { game, socket, gameId } = openReturningGame();
  const timestamp = new Date().toISOString();
  const result = { winner, reason };
  const history = jest.spyOn(gameApi, 'getGameHistory').mockResolvedValue({
    gameId,
    moves: [],
    totalMoves: 0,
    result,
  });
  jest.spyOn(gameApi, 'getGameDetails').mockResolvedValue({
    id: gameId,
    status: 'completed',
    boardType: game.boardType,
    maxPlayers: game.players.length,
    isRated: false,
    allowSpectators: true,
    players: game.players.map(({ id, username }) => ({ id, username, rating: 1500 })),
    winner: null,
    moveCount: 0,
    createdAt: timestamp,
    updatedAt: timestamp,
    startedAt: timestamp,
    endedAt: timestamp,
  });
  act(() => {
    const finalScore = { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} };
    socket.emit('game_over', {
      type: 'game_over',
      data: { gameId, gameResult: { ...result, finalScore } },
      timestamp,
    });
  });
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  expect(within(dialog).queryByRole('button', { name: 'Review game' })).toBeNull();
  function refresh(
    type: 'human' | 'ai',
    status: 'completed' | 'finished' | 'abandoned' = 'completed',
    firstId = game.players[0].id
  ) {
    act(() => {
      const gameState = {
        ...game,
        players: game.players.map((p) =>
          p.playerNumber === 1 ? { ...p, id: firstId, type, timeRemaining: 0 } : p
        ),
        currentPlayer: 1,
        winner,
        gameStatus: status,
        currentPhase: 'game_over',
        board: serializeBoardState(game.board),
      };
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    });
  }
  refresh('human');
  expect(history).not.toHaveBeenCalled();
  fireEvent.click(within(dialog).getByRole('button', { name: 'Review game' }));
  const step = await screen.findByTestId('review-step');
  expect(history).toHaveBeenCalledTimes(1);
  expect(history).toHaveBeenCalledWith(gameId, expect.any(AbortSignal), game.players[0].id);
  expect(gameApi.getGameDetails).toHaveBeenCalledWith(
    gameId,
    expect.any(AbortSignal),
    game.players[0].id
  );
  const announce = (finalScore: unknown) =>
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: { gameId, gameResult: { ...result, finalScore } },
        timestamp,
      });
    });
  return { step, refresh, history, announce };
}

it('withdraws a resignation review on a new human account and rejects stale details on retry', async () => {
  const { step, refresh, history } = await reviewOpening('resignation', 2);
  refresh('human', 'completed', 'another-user');
  expect(step).not.toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent(/changed/i);
  expect(history).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(await screen.findByText(/recorded players/i)).toBeVisible();
  expect(screen.queryByTestId('review-step')).toBeNull();
  refresh('human');
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(await screen.findByTestId('review-step')).toBeVisible();
  expect(history).toHaveBeenCalledTimes(3);
});

it('rechecks a corrected score without changing the timeout winner or repeating the request automatically', async () => {
  const { step, history, announce } = await reviewOpening('timeout', 2);
  announce({ ringsRemaining: { 1: 8 } });
  expect(step).toBeVisible();
  const score = {
    ringsEliminated: { 1: 0, 2: 0, 3: 0 },
    territorySpaces: { 1: 0, 2: 0, 3: 0 },
    ringsRemaining: { 1: 18, 2: 18, 3: 18 },
  };
  announce({ ...score, ringsRemaining: { 1: 18, 2: 17, 3: 18 } });
  expect(screen.queryByTestId('review-step')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent(/changed/i);
  expect(history).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(await screen.findByText(/announced score/i)).toBeVisible();
  expect(screen.queryByTestId('review-step')).toBeNull();
  announce(score);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  const verified = await screen.findByTestId('review-step');
  announce({
    ringsRemaining: score.ringsRemaining,
    territorySpaces: score.territorySpaces,
    ringsEliminated: score.ringsEliminated,
  });
  expect(verified).toBeVisible();
  expect(history).toHaveBeenCalledTimes(3);
});

it('reviews a hosted opening timeout only after the final board and an explicit click', async () => {
  const { step } = await reviewOpening('timeout', 2);
  expect(step).toHaveTextContent('Player 1 ran out of time before the first move. Player 2 won.');
});

it.each(['computer', 'abandonment'] as const)(
  'retires an opening timeout when corrected to %s despite an unchanged winner',
  async (change) => {
    const { step, refresh, history } = await reviewOpening('timeout', 2);
    refresh('human', 'finished');
    expect(step).toBeVisible();
    expect(history).toHaveBeenCalledTimes(1);
    if (change === 'computer') refresh('ai');
    else refresh('human', 'abandoned');
    expect(screen.queryByTestId('review-step')).toBeNull();
    expect(screen.getByRole('alert')).toHaveTextContent(/changed/i);
    expect(history).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    await screen.findByText(
      change === 'computer' ? /recorded clock differs/i : /no completed move record/i
    );
    expect(screen.queryByTestId('review-step')).toBeNull();
    expect(history).toHaveBeenCalledTimes(2);
  }
);

it('reviews a hosted opening resignation without guessing who left', async () => {
  const { step } = await reviewOpening('resignation', 1);
  expect(step).toHaveTextContent('Player 1 won by resignation before the first move.');
  expect(step).not.toHaveTextContent(/ran out of time|player [123] resigned/i);
});

it.each([
  ['timeout', 2],
  ['resignation', 1],
] as const)('exports a hosted opening %s without inventing a placement', async (reason, winner) => {
  const { replayGameNotation } = await import('../../../src/shared/engine/gameNotation');
  await reviewOpening(reason, winner);
  fireEvent.click(screen.getByRole('button', { name: 'Export notation' }));
  const text = screen.getByTestId('review-notation-text') as HTMLTextAreaElement;
  const imported = replayGameNotation(text.value);
  expect(imported.moves).toHaveLength(0);
  expect(imported.declaredOutcome).toBe(winner);
  expect(imported.finalState.winner).toBeUndefined();
});

function reviewRoom() {
  const { gameId, socket } = openReturningGame();
  const game = createTestGameState({ id: gameId, numPlayers: 3, currentPlayer: 2 });
  const move = {
    id: 'first',
    type: 'place_ring',
    player: 1,
    to: { x: 3, y: 3 },
    placementCount: 1,
    moveNumber: 1,
    timestamp: new Date(),
    thinkTime: 0,
  } as const;
  const timestamp = new Date().toISOString();
  const position = (
    gameStatus: 'active' | 'paused' | 'completed' | 'abandoned' | 'finished',
    winner?: number,
    correction?: 'original' | 'metadata' | 'landing' | 'count' | 'points'
  ) =>
    act(() => {
      const gameState = {
        ...game,
        gameStatus,
        winner,
        moveHistory: [
          {
            ...move,
            ...(correction === 'metadata' && { id: 'refreshed', thinkTime: 45 }),
            ...(correction === 'landing' && { to: { x: 4, y: 3 } }),
            ...(correction === 'count' && { placementCount: 2 }),
          },
        ],
        ...(correction && {
          rulesOptions: { scoring: 'multiplier', pointsTarget: 36 },
          turnPoints: { points: [0, correction === 'points' ? 9 : 3, 0], ringsAtTurnStart: 0 },
        }),
        board: serializeBoardState(game.board),
      };
      socket.emit('game_state', { type: 'game_update', data: { gameId, gameState }, timestamp });
    });
  const outcome = (
    winner: number | undefined,
    reason: 'timeout' | 'draw' | 'abandonment' = 'timeout'
  ) =>
    act(() => {
      const finalScore = { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} };
      const gameResult = { ...(winner !== undefined && { winner }), reason, finalScore };
      socket.emit('game_over', { type: 'game_over', data: { gameId, gameResult }, timestamp });
    });
  const read = jest.spyOn(gameReview, 'loadOnlineReview').mockResolvedValue({
    moves: [move],
    boardAt: () => game.board,
  });
  return { position, outcome, read };
}

it.each([
  ['active', 'completed'],
  ['paused', 'abandoned'],
  ['active', 'finished'],
] as const)('waits for the final board before review (%s to %s)', async (live, end) => {
  const { position, outcome, read } = reviewRoom();
  position(live);
  outcome(2);
  // Hosted playback can finish showing the last action before the result opens.
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  expect(within(dialog).queryByRole('button', { name: 'Review game' })).toBeNull();
  position(end);
  expect(within(dialog).getByRole('button', { name: 'Review game' })).toBeEnabled();
  expect(read).not.toHaveBeenCalled();
});

it.each([
  ['active', 'completed'],
  ['paused', 'abandoned'],
  ['active', 'finished'],
] as const)('labels the retained %s position until the %s board arrives', async (previous, end) => {
  const { position, outcome, read } = reviewRoom();
  position(previous);
  outcome(2, end === 'abandoned' ? 'abandonment' : 'timeout');
  const dialog = await screen.findByRole('dialog', {}, { timeout: 5000 });
  fireEvent.click(within(dialog).getByText('See the board'));

  const title = screen.getByRole('heading', { name: 'Last known position' });
  expect(title).toHaveFocus();
  expect(title).not.toHaveClass('sr-only');
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(screen.queryByRole('heading', { name: 'Final board' })).toBeNull();

  position(end, 2);
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(screen.getByRole('heading', { name: 'Final board' })).toBe(title);
  expect(title).toHaveFocus();
  expect(read).not.toHaveBeenCalled();
});

it.each([
  ['completed', 'draw', undefined],
  ['abandoned', 'abandonment', undefined],
  ['abandoned', 'abandonment', 3],
] as const)(
  'reviews the announced %s result (%s, winner %s) even after a stale board',
  async (end, reason, winner) => {
    const { position, outcome, read } = reviewRoom();
    position(end, 2);
    outcome(winner, reason);
    fireEvent.click(await screen.findByRole('button', { name: 'Review game' }, { timeout: 5000 }));
    await screen.findByRole('button', { name: 'Step forward' });
    expect(read).toHaveBeenCalledTimes(1);
    expect(read.mock.calls[0]?.[0].winner).toBe(winner);
    expect(read.mock.calls[0]?.[2]).toBe(reason);
  }
);

it.each(['landing', 'count', 'points'] as const)(
  'retires a correction to %s at the same move and winner but keeps a metadata refresh',
  async (change) => {
    const { position, outcome, read } = reviewRoom();
    position('completed', 2, 'original');
    outcome(2);
    fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Step forward' }));
    position('completed', 2, 'metadata');
    expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
    position('completed', 2, change);
    expect(screen.queryByTestId('review-step')).toBeNull();
    expect(read.mock.calls[0]?.[1]?.aborted).toBe(true);
    expect(read).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(read.mock.calls[1]?.[0].moveHistory[0]).toMatchObject({
      to: { x: change === 'landing' ? 4 : 3, y: 3 },
      placementCount: change === 'count' ? 2 : 1,
    });
    await screen.findByRole('button', { name: 'Step forward' });
  }
);

it('retires an open review on a new winner but preserves the step on duplicate results', async () => {
  const { position, outcome, read } = reviewRoom();
  position('completed');
  outcome(2);
  fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Step forward' }));
  outcome(2);
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
  expect(read.mock.calls[0]?.[1]?.aborted).toBe(false);
  fireEvent.click(screen.getByRole('button', { name: 'Export notation' }));
  expect(screen.getByTestId('review-notation-text')).toBeVisible();
  outcome(3);
  expect(screen.queryByTestId('review-step')).toBeNull();
  expect(screen.queryByTestId('review-notation-text')).toBeNull();
  expect(screen.getByText(/game result changed/i)).toBeVisible();
  expect(read.mock.calls[0]?.[1]?.aborted).toBe(true);
  expect(read).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(read.mock.calls[1]?.[0].winner).toBe(3);
  await screen.findByRole('button', { name: 'Step forward' });
});

it('ignores a late recording after the winner is cleared and waits for a new request', async () => {
  const { position, outcome, read } = reviewRoom();
  position('completed');
  outcome(2);
  let finish!: (recording: gameReview.GameReview) => void;
  read.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = resolve;
      })
  );
  fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
  outcome(undefined, 'draw');
  expect(read.mock.calls[0]?.[1]?.aborted).toBe(true);
  await act(async () => {
    finish({ moves: [], boardAt: () => createTestGameState().board, resignationWinner: 2 });
  });
  expect(screen.queryByTestId('review-step')).toBeNull();
  outcome(2);
  expect(read).toHaveBeenCalledTimes(1);
  expect(screen.getByText(/game result changed/i)).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Back to result' }));
  expect(screen.getByRole('button', { name: 'Review game' })).toBeVisible();
});

it('uses the corrected outcome only on explicit review retry without resetting a running review', async () => {
  const { position, outcome, read } = reviewRoom();
  position('completed');
  outcome(2);
  read.mockRejectedValueOnce(new Error('The recorded winner differs from the game result.'));
  fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
  expect(await screen.findByText(/recorded winner differs/i)).toBeVisible();
  expect(read.mock.calls[0]?.[0].winner).toBe(2);
  outcome(3);
  expect(read).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(read.mock.calls[1]?.[0].winner).toBe(3);
  expect(read.mock.calls[0]?.[1]?.aborted).toBe(true);
  expect(read.mock.calls[1]?.[1]?.aborted).toBe(false);
  await screen.findByRole('button', { name: 'Step forward' });
  fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
  position('completed');
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
  expect(read).toHaveBeenCalledTimes(2);
});

function writeDraft() {
  fireEvent.change(screen.getByLabelText('Chat message'), { target: { value: 'not sent yet' } });
}

it('keeps an unsent chat draft when Retry restores a stalled room', () => {
  const { snapshot } = openReturningGame(writeDraft);
  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  const replacement = nextSocket();
  fireEvent.click(retryButton());
  act(() => {
    replacement.socket.emit('connect');
  });
  snapshot(replacement.socket);
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
});

it('replaces the last board with recovery actions when the server withdraws room access', () => {
  const { socket, snapshot, gameId } = openReturningGame(writeDraft);
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
  act(() => {
    socket.emit('error', {
      type: 'error',
      event: 'join_game',
      code: 'ACCESS_DENIED',
      message: 'You are not allowed to join this game',
    });
  });
  expect(screen.queryByTestId('board-view')).toBeNull();
  expect(screen.getByText('You are not allowed to join this game')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Lobby' })).toBeEnabled();
  expect(screen.queryByLabelText('Chat message')).toBeNull();
  const next = nextSocket();
  const sent = jest.fn();
  next.socket.on('chat_message', sent);
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  act(() => {
    next.socket.emit('connect');
  });
  expect(next.join.mock.calls).toEqual([[{ gameId }]]);
  expect(screen.queryByTestId('board-view')).toBeNull();
  snapshot(next.socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  const input = screen.getByLabelText('Chat message');
  expect(input).toHaveValue('');
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(sent).not.toHaveBeenCalled();
  fireEvent.change(input, { target: { value: 'new message' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(sent.mock.calls).toEqual([[{ gameId, text: 'new message' }]]);
});

it('keeps chat editable until the server confirms the room after a reconnect', () => {
  const { socket, snapshot, gameId } = openReturningGame(writeDraft);
  const sent = jest.fn();
  socket.on('chat_message', sent);
  const send = () => fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  send();
  expect(sent).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
  act(() => {
    jest.advanceTimersByTime(10_000);
  });
  send();
  expect(sent).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Chat message')).toHaveValue('not sent yet');
  snapshot(socket);
  expect(sent).not.toHaveBeenCalled();
  send();
  expect(sent.mock.calls).toEqual([[{ gameId, text: 'not sent yet' }]]);
  expect(screen.getByLabelText('Chat message')).toHaveValue('');
});

it('preserves a started board when the server refuses a rejoin', () => {
  const { socket } = openReturningGame();
  act(() => {
    socket.emit('error', {
      type: 'error',
      event: 'join_game',
      code: 'GAME_NOT_FOUND',
      message: 'Game not found',
    });
  });
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(retryButton()).toBeEnabled();
});

describe('waiting room reconnect', () => {
  const game = createTestGameState({ numPlayers: 3, currentPlayer: 1 });
  const userId = game.players[0].id;
  const board = serializeBoardState(game.board);

  beforeEach(() => {
    localStorage.setItem('token', 'header.' + btoa(JSON.stringify({ userId })) + '.test');
    jest
      .mocked(useAuth)
      .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  });

  afterEach(() => localStorage.removeItem('token'));

  function send(target: EventEmitter, waiting: boolean) {
    target.emit('game_state', {
      type: 'game_update',
      data: {
        gameId: game.id,
        gameState: waiting
          ? { ...game, board, gameStatus: 'waiting', players: game.players.slice(0, 1) }
          : { ...game, board },
      },
      timestamp: new Date().toISOString(),
    });
  }

  async function returnToRoom() {
    const get = jest.spyOn(gameApi, 'getGame').mockResolvedValue({
      id: game.id,
      player1Id: userId,
      status: 'waiting',
      inviteCode: 'invite-a',
      maxPlayers: 3,
      allowSpectators: false,
    } as Awaited<ReturnType<typeof gameApi.getGame>>);
    const { socket, join } = nextSocket();
    render(
      <MemoryRouter>
        <GameProvider viewerId={userId}>
          <BackendGameHost gameId={game.id} />
        </GameProvider>
      </MemoryRouter>
    );
    await act(async () => {
      socket.emit('connect');
      send(socket, true);
    });
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
      socket.connected = true;
      socket.emit('connect');
    });
    expect(join).toHaveBeenCalledTimes(2);
    expect(retryButton()).toBeDisabled();
    return { get, socket, join };
  }

  it('keeps the details retry separate from a timed-out socket retry', async () => {
    const visible = jest.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible');
    try {
      const { get, join } = await returnToRoom();
      act(() => {
        jest.advanceTimersByTime(10_000);
      });
      expect(retryButton()).toBeEnabled();
      get.mockRejectedValueOnce(new Error('Details unavailable'));
      fireEvent(document, new Event('visibilitychange'));
      await act(async () => {});
      expect(screen.getAllByRole('button', { name: 'Retry' })).toHaveLength(1);
      fireEvent.click(screen.getByRole('button', { name: 'Retry game details' }));
      await act(async () => {});
      expect(get).toHaveBeenCalledTimes(3);
      expect(io).toHaveBeenCalledTimes(1);
      expect(join).toHaveBeenCalledTimes(2);
      expect(screen.queryByText(/join\//)).toBeNull();
      const retry = nextSocket();
      fireEvent.click(retryButton());
      act(() => {
        retry.socket.emit('connect');
        send(retry.socket, false);
      });
      expect(retry.join).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId('board-view')).toBeVisible();
      expect(get).toHaveBeenCalledTimes(3);
    } finally {
      visible.mockRestore();
    }
  });

  it.each([
    ['draw', undefined, 'Draw'],
    ['timeout', 2, 'Player 2 won'],
  ] as const)(
    'replaces the rejoined lobby with the %s result before the board',
    async (reason, winner, headline) => {
      const { get, socket, join } = await returnToRoom();
      const timestamp = new Date().toISOString();
      act(() => {
        socket.emit('game_over', {
          type: 'game_over',
          data: { gameId: game.id, gameResult: { reason: 'timeout', winner: 5 } },
          timestamp,
        });
      });
      expect(retryButton()).toBeDisabled();
      act(() => {
        socket.emit('game_over', {
          type: 'game_over',
          data: {
            gameId: game.id,
            gameResult: { reason, winner, finalScore: scorePosition(game) },
          },
          timestamp,
        });
      });
      expect(screen.queryByTestId('waiting-room')).toBeNull();
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      act(() => send(socket, true));
      expect(screen.getByRole('heading', { name: headline })).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Review game' })).toBeNull();
      expect(screen.getByText('The final board is unavailable.')).toBeVisible();
      expect(screen.getByRole('button', { name: 'Lobby' })).toBeEnabled();
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();

      act(() => {
        socket.emit('game_state', {
          type: 'game_update',
          data: {
            gameId: game.id,
            gameState: {
              ...game,
              board,
              players: game.players.map((p) =>
                winner && p.playerNumber === 1 ? { ...p, timeRemaining: 0 } : p
              ),
              gameStatus: 'completed',
              currentPhase: 'game_over',
              winner,
            },
          },
          timestamp,
        });
      });
      expect(screen.getByTestId('board-view')).toBeVisible();
      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveTextContent(winner ? 'TestPlayer2 (winner)' : 'A draw');
      const scores = within(dialog).getByRole('table');
      expect(within(scores).getAllByRole('row')).toHaveLength(4);
      expect(scores).toHaveTextContent('TestPlayer3');
      if (winner) expect(within(dialog).getByRole('button', { name: 'Review game' })).toBeEnabled();
      expect(screen.queryByText('The final board is unavailable.')).toBeNull();
      expect(join).toHaveBeenCalledTimes(2);
      expect(get).toHaveBeenCalledTimes(1);
    }
  );

  it('retires the invite until the returning game board arrives', async () => {
    const { get, socket, join } = await returnToRoom();
    expect(screen.queryByText(/join\/invite-a/)).toBeNull();
    act(() => send(socket, false));
    expect(screen.getByTestId('board-view')).toBeVisible();
    expect(screen.queryByTestId('waiting-room')).toBeNull();
    expect(join).toHaveBeenCalledTimes(2);
    expect(get).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['ACCESS_DENIED', 'You are not allowed to join this game'],
    ['GAME_NOT_FOUND', 'Game not found'],
  ])(
    'retires the previous roster on %s and recovers only on manual retry',
    async (code, message) => {
      const leave = jest.spyOn(gameApi, 'leaveGame').mockResolvedValue(undefined);
      const { socket, join, get } = await returnToRoom();
      act(() => {
        socket.emit('error', { type: 'error', event: 'join_game', code, message });
      });
      expect(screen.queryByTestId('waiting-room')).toBeNull();
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      expect(screen.queryByRole('button', { name: /cancel game|leave game/i })).toBeNull();
      expect(screen.getByRole('heading', { name: 'Unable to load game' })).toBeVisible();
      expect(screen.getByText(message)).toBeVisible();
      expect(screen.getByRole('button', { name: 'Lobby' })).toBeEnabled();
      // A buffered waiting snapshot from the failed socket cannot restore the invite.
      await act(async () => send(socket, true));
      expect(screen.queryByTestId('waiting-room')).toBeNull();
      expect(screen.getByText(message)).toBeVisible();
      act(() => {
        jest.advanceTimersByTime(20_000);
      });
      expect(join).toHaveBeenCalledTimes(2);
      expect(io).toHaveBeenCalledTimes(1);
      const retry = nextSocket();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(screen.queryByTestId('waiting-room')).toBeNull();
      act(() => {
        retry.socket.emit('connect');
        send(retry.socket, false);
      });
      expect(retry.join.mock.calls).toEqual([[{ gameId: game.id }]]);
      expect(screen.getByTestId('board-view')).toBeVisible();
      expect(screen.queryByText(message)).toBeNull();
      expect(get).toHaveBeenCalledTimes(1);
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('keeps the waiting roster for unrelated errors and transient join failures', async () => {
    const { socket } = await returnToRoom();
    act(() => {
      socket.emit('error', {
        type: 'error',
        event: 'chat_message',
        code: 'ACCESS_DENIED',
        message: 'Cannot chat',
      });
    });
    expect(screen.getByTestId('waiting-room')).toBeVisible();
    act(() => {
      socket.emit('error', {
        type: 'error',
        event: 'join_game',
        code: 'INTERNAL_ERROR',
        message: 'Failed to join game',
      });
    });
    expect(screen.getByTestId('waiting-room')).toBeVisible();
    expect(retryButton()).toBeEnabled();
  });

  it('keeps a newer waiting snapshot if a join refusal arrives late', async () => {
    const { socket } = await returnToRoom();
    await act(async () => {
      send(socket, true);
      socket.emit('error', {
        type: 'error',
        event: 'join_game',
        code: 'GAME_NOT_FOUND',
        message: 'Game not found',
      });
    });
    expect(screen.getByTestId('waiting-room')).toBeVisible();
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
  });
});

it('keeps the board through a reconnect with a missing history action and its correction', () => {
  const { game, snapshot, socket } = openReturningGame();
  const action = { type: 'no_territory_action', player: 1, moveNumber: 1, to: { x: 0, y: 0 } };
  const entry = { actor: 1, moveNumber: 1 };
  Object.assign(game, { moveHistory: [action], history: [entry] });
  snapshot(socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
  Object.assign(game, { history: [{ ...entry, action }] });
  snapshot(socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
});

it.each([
  ['missing move list', { moveHistory: undefined }],
  ['missing move', { moveHistory: [null] }],
  ['missing type', { moveHistory: [{ player: 1 }] }],
  ['blank type', { moveHistory: [{ player: 1, type: '  ' }] }],
  ['zero seat', { moveHistory: [{ player: 0, type: 'no_line_action' }] }],
  ['seat outside the room', { moveHistory: [{ player: 4, type: 'no_line_action' }] }],
  ['missing player', { moveHistory: [{ type: 'no_line_action' }] }],
  ['broken event log', { history: {} }],
] as const)('keeps the last usable board and Retry after a %s on rejoin', (_, change) => {
  const { game, snapshot, socket } = openReturningGame();
  Object.assign(game, change);
  snapshot(socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(retryButton()).toBeDisabled();
  act(() => {
    jest.advanceTimersByTime(10000);
  });
  expect(retryButton()).toBeEnabled();
  const action = { type: 'no_territory_action', player: 1, moveNumber: 1, to: { x: 0, y: 0 } };
  Object.assign(game, { moveHistory: [action], history: [{ actor: 1, moveNumber: 1, action }] });
  snapshot(socket);
  expect(screen.getByTestId('board-view')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
});

it.each([
  ['missing ranks', { left: [1] }],
  ['unreadable departures', { ranks: { 1: 3, 2: 1, 3: 2 }, left: {} }],
  ['unreadable ties', { ranks: { 1: 2, 2: 1, 3: 2 }, eliminationOrderUnknown: 3 }],
  ['a different first seat', { ranks: { 1: 1, 2: 3, 3: 2 } }],
] as const)('keeps the scores and accepts corrected hosted places after %s', (_, broken) => {
  const { gameId, socket } = openReturningGame();
  const finish = (finalRanking: unknown) =>
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: {
          gameId,
          gameResult: { reason: 'timeout', winner: 2, finalScore: completeScore, finalRanking },
        },
        timestamp: new Date().toISOString(),
      });
    });
  finish(broken);
  const dialog = screen.getByRole('dialog');
  expect(within(dialog).getByRole('table')).toHaveTextContent('TestPlayer2 (winner)');
  expect(within(dialog).getByRole('table')).toHaveTextContent('12');
  expect(within(dialog).queryByRole('columnheader', { name: 'Place' })).toBeNull();
  fireEvent.click(within(dialog).getByText('See the board'));
  expect(screen.queryByRole('dialog')).toBeNull();
  finish({ ranks: { 1: 3, 2: 1, 3: 2 }, left: [1] });
  const table = within(screen.getByRole('dialog')).getByRole('table');
  expect(table).toHaveTextContent('Place');
  expect(table).toHaveTextContent('left the game');
  expect(io).toHaveBeenCalledTimes(1);
});

describe('late room places', () => {
  function room() {
    const { socket, game, gameId } = openReturningGame();
    const end = (second: 2 | 3, left?: 'timeout' | 'resign') => {
      const { board } = createTestGameState();
      addMarker(board, { x: 3, y: 2 }, second);
      return {
        ...game,
        board: serializeBoardState(board),
        gameStatus: 'completed',
        currentPhase: 'game_over',
        winner: 1,
        rulesOptions: { departureProtocol: 'play-on-v1' },
        moveHistory: left ? [{ type: left, player: 3, moveNumber: 1, to: { x: 0, y: 0 } }] : [],
      };
    };
    const send = (
      gameState: ReturnType<typeof end> | undefined,
      reason?: string,
      hosted = false
    ) => {
      const timestamp = new Date().toISOString();
      act(() => {
        if (!reason) {
          socket.emit('game_state', {
            type: 'game_update',
            data: { gameId, gameState, validMoves: [] },
            timestamp,
          });
          return;
        }
        const gameResult = {
          reason,
          winner: 1,
          finalScore: scorePosition(game),
          ...(hosted && { finalRanking: { ranks: { 1: 1, 2: 2, 3: 3 }, left: [3] } }),
        };
        socket.emit('game_over', {
          type: 'game_over',
          data: { gameId, gameState, gameResult },
          timestamp,
        });
      });
    };
    return { end, send };
  }

  function dismiss() {
    fireEvent.click(within(screen.getByRole('dialog')).getByText('See the board'));
    expect(screen.queryByRole('dialog')).toBeNull();
  }
  const table = () => within(screen.getByRole('dialog')).getByRole('table');

  it('shows newly available places after a result without its final board', () => {
    const { end, send } = room();
    const calculate = jest.spyOn(ranking, 'rankingForResult');
    send(undefined, 'game_completed');
    expect(calculate).not.toHaveBeenCalled();
    expect(table()).not.toHaveTextContent('Place');
    dismiss();
    send(end(2));
    expect(table()).toHaveTextContent('Place');
    dismiss();
    // The dismissal hook and visible table share the same possible tiebreak replay.
    expect(calculate).toHaveBeenCalledTimes(1);
    send(end(2));
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it.each(['game_completed', 'draw'])(
    'shows a corrected marker tiebreak once for %s with a winner',
    (reason) => {
      const { end, send } = room();
      send(end(2), reason);
      expect(within(table()).getAllByRole('row')[2]).toHaveTextContent('TestPlayer2');
      dismiss();
      send(end(2));
      expect(screen.queryByRole('dialog')).toBeNull();
      send(end(3));
      expect(within(table()).getAllByRole('row')[2]).toHaveTextContent('TestPlayer3');
      dismiss();
      send(end(3), reason);
      expect(screen.queryByRole('dialog')).toBeNull();
    }
  );

  it('shows a restored departure after a timeout announcement', () => {
    const { end, send } = room();
    send(end(2), 'timeout');
    expect(table()).not.toHaveTextContent('Place');
    dismiss();
    send(end(2, 'timeout'));
    expect(table()).toHaveTextContent('ran out of time');
  });

  it('keeps supplied ranks through marker changes but shows a corrected departure note', () => {
    const { end, send } = room();
    send(end(2), 'timeout', true);
    expect(table()).toHaveTextContent('left the game');
    dismiss();
    send(end(3, 'resign'));
    expect(screen.queryByRole('dialog')).toBeNull();
    send(end(3, 'timeout'));
    expect(table()).toHaveTextContent('ran out of time');
    dismiss();
    send(end(3, 'timeout'));
    expect(screen.queryByRole('dialog')).toBeNull();
  });
});
