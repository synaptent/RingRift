/** @jest-environment jsdom */
import { addMarker, createTestGameState } from '../../utils/fixtures';
import { EventEmitter } from 'events';
import { act, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { reconstructStateAtMove } from '../../../src/shared/engine/replayHelpers';
import { shouldOfferSwapSides } from '../../../src/shared/engine/swapSidesHelpers';
import type { GameState } from '../../../src/shared/types/game';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import source from '../../fixtures/hosted-recovery-712.json';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  ...jest.requireActual('../../../src/client/utils/errorReporting'),
  isErrorReportingEnabled: () => false,
}));

const swap = () => screen.queryByRole('button', { name: 'Swap colours' });
function open(viewer = 2, opening?: GameState) {
  // Rebuild the exact offer before the recorded swap, including both no-actions.
  const record = source as unknown as GameRecord;
  const before = record.moves.findIndex((m) => m.type === 'swap_sides');
  const game = opening ?? reconstructStateAtMove(record, before);
  expect(shouldOfferSwapSides(game)).toBe(!opening);
  const user = game.players[viewer - 1];
  jest.mocked(useAuth).mockReturnValue({ user } as unknown as ReturnType<typeof useAuth>);
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  const sent = jest.fn();
  const answered = jest.fn();
  socket.on('player_move', sent);
  socket.on('player_choice_response', answered);
  const { container } = render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={game.id} />
      </GameProvider>
    </MemoryRouter>
  );
  const publish = (state: GameState) =>
    act(() => {
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: state.id,
          gameState: { ...state, board: serializeBoardState(state.board) },
          validMoves:
            state.players[state.currentPlayer - 1].id === user.id ? getValidMoves(state) : [],
        },
        timestamp: new Date(0).toISOString(),
      });
    });
  const ask = () =>
    act(() => {
      socket.emit('player_choice_required', {
        gameId: game.id,
        id: 'areas',
        type: 'region_order',
        playerNumber: 2,
        prompt: 'Choose an area',
        options: [
          { regionId: '0', size: 2, representativePosition: { x: 1, y: 1 }, moveId: 'take' },
          { regionId: 'skip', size: 0, representativePosition: { x: 0, y: 0 }, moveId: 'leave' },
        ],
      });
    });
  const cancel = () =>
    act(() => {
      socket.emit('player_choice_canceled', 'areas');
    });
  act(() => {
    socket.emit('connect');
  });
  publish(game);
  return {
    game,
    socket,
    sent,
    answered,
    publish,
    ask,
    cancel,
    container,
    after: () => publish(reconstructStateAtMove(record, before + 1)),
  };
}

it.each([
  [148, 72, 80],
  [40, 72, 0],
  [148, -10, 0],
])(
  'shows the swap with %i pixels above the board and %i missing below',
  async (room, hidden, shift) => {
    const descriptor = Object.getOwnPropertyDescriptor(document, 'scrollingElement');
    const page = document.createElement('div');
    Object.defineProperty(document, 'scrollingElement', { configurable: true, value: page });
    const bounds = jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        const top = this.getAttribute('role') === 'grid' ? room : window.innerHeight + hidden - 44;
        return { top, bottom: top + 44, height: 44 } as DOMRect;
      });
    try {
      const { game, publish, sent } = open();
      // The sandbox resets scroll when it mounts an opening.
      await act(async () => {
        page.scrollTop = 0;
      });
      expect(page.scrollTop).toBe(shift);
      expect(swap()).toHaveAccessibleDescription(/Player 1.*this turn only/i);
      expect(swap()).not.toHaveFocus();
      page.scrollTop = 16;
      publish({ ...game });
      expect(page.scrollTop).toBe(16);
      expect(sent).not.toHaveBeenCalled();
    } finally {
      bounds.mockRestore();
      if (descriptor) Object.defineProperty(document, 'scrollingElement', descriptor);
      else Reflect.deleteProperty(document, 'scrollingElement');
    }
  }
);

it('keeps the swap on the leading side, away from a second tap on undo', () => {
  const { sent } = open();
  const offer = screen.getByRole('button', { name: 'Swap colours' });
  const description = screen.getByText(/Take Player 1’s position/);
  expect(offer).toHaveAttribute('aria-describedby', description.id);
  expect(description).toHaveTextContent(/Player 1.*this turn only/i);
  expect(
    offer.compareDocumentPosition(description) & Node.DOCUMENT_POSITION_FOLLOWING
  ).toBeTruthy();
  expect(sent).not.toHaveBeenCalled();
});

it('shows the swap before the placement instructions and move recap without displacing undo', () => {
  const { container, sent } = open();
  const offer = screen.getByRole('button', { name: 'Swap colours' });
  const beforeProse = () => {
    const instruction = screen.getByText(/Press any marked space/);
    expect(
      offer.compareDocumentPosition(instruction) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
  };
  beforeProse();
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  fireEvent.click(cell);
  const undo = screen.getByRole('button', { name: 'Take it back' });
  expect(undo.compareDocumentPosition(offer) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  fireEvent.click(undo);
  expect(swap()).toBe(offer);
  beforeProse();
  expect(sent).not.toHaveBeenCalled();
});

it('offers recovery with rings in hand and sends only the voluntary placement skip', () => {
  const game = createTestGameState({ currentPlayer: 1, currentPhase: 'ring_placement' });
  const { board } = game;
  board.stacks.set('5,2', {
    position: { x: 5, y: 2 },
    controllingPlayer: 2,
    rings: [2, 1],
    stackHeight: 2,
    capHeight: 1,
  });
  addMarker(board, { x: 3, y: 4 }, 1);
  const { sent } = open(1, game);
  expect(screen.getByText(/skip placing to slide a marker/i)).toBeVisible();
  expect(sent).not.toHaveBeenCalled();
  const skip = screen.getByRole('button', { name: 'Skip placing' });
  fireEvent.click(skip);
  fireEvent.click(skip);
  expect(sent).toHaveBeenCalledTimes(1);
  expect(sent.mock.calls[0][0].move.moveType).toBe('skip_placement');
});

it('never offers the first player the other seat’s swap', () => {
  open(1);
  expect(swap()).toBeNull();
});

it('follows the engine phase and retires the offer after a swap', () => {
  const { game, publish, after, sent } = open();
  expect(swap()).toBeEnabled();
  const moved = { ...game, currentPhase: 'movement' as const };
  expect(shouldOfferSwapSides(moved)).toBe(false);
  publish(moved);
  expect(swap()).toBeNull();
  publish(game);
  fireEvent.click(screen.getByRole('button', { name: 'Swap colours' }));
  expect(sent).toHaveBeenCalledTimes(1);
  expect(sent.mock.calls[0][0].move.moveType).toBe('swap_sides');
  after();
  expect(swap()).toBeNull();
});

it('requires a fresh Enter to retry a swap that never left the browser', async () => {
  const user = userEvent.setup();
  const { socket, sent } = open();
  const offer = screen.getByRole('button', { name: 'Swap colours' });
  offer.focus();
  // The socket can drop before the disconnect event reaches the host.
  socket.connected = false;
  await user.keyboard('{Enter>}');
  expect(sent).not.toHaveBeenCalled();
  expect(offer).toHaveFocus();

  socket.connected = true;
  expect(fireEvent.keyDown(offer, { key: 'Enter', repeat: true })).toBe(false);
  await user.keyboard('{/Enter}');
  expect(sent).not.toHaveBeenCalled();
  await user.keyboard('{Enter}');
  expect(sent).toHaveBeenCalledTimes(1);
  expect(sent.mock.calls[0][0].move.moveType).toBe('swap_sides');
});

it('withdraws the swap on disconnect and rechecks whose turn it is on return', () => {
  const { game, socket, publish, sent } = open();
  const offer = screen.getByRole('button', { name: 'Swap colours' });
  offer.focus();
  act(() => {
    socket.connected = false;
    socket.emit('disconnect', 'transport close');
  });
  expect(swap()).toBeNull();
  act(() => {
    socket.connected = true;
    socket.emit('connect');
  });
  expect(swap()).toBeNull();
  publish({ ...game, currentPlayer: 1 });
  expect(swap()).toBeNull();
  fireEvent.click(offer);
  expect(sent).not.toHaveBeenCalled();
  publish(game);
  expect(swap()).toBeEnabled();
});

it('yields to an incoming question until it is cancelled', () => {
  const { ask, cancel, sent } = open();
  expect(swap()).toBeEnabled();
  ask();
  expect(swap()).toBeNull();
  cancel();
  expect(swap()).toBeEnabled();
  expect(sent).not.toHaveBeenCalled();
});

it('lets an incoming question replace a placement preview and keeps its own decline', () => {
  const { ask, container, sent, answered } = open();
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  fireEvent.click(cell);
  fireEvent.click(cell);
  expect(sent).not.toHaveBeenCalled();
  const preview = () => screen.queryByRole('button', { name: /^(Place 2 rings|Take it back)$/ });
  expect(preview()).toBeEnabled();
  ask();
  expect(preview()).toBeNull();
  fireEvent.doubleClick(cell);
  expect(sent).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: /^(Leave it for now|Skip Territory)$/ }));
  expect(answered).toHaveBeenCalledWith(
    expect.objectContaining({
      choiceId: 'areas',
      selectedOption: expect.objectContaining({ moveId: 'leave' }),
    })
  );
  fireEvent.keyDown(document.body, { key: 'Enter' });
  expect(sent).not.toHaveBeenCalled();
});

it.each(['Enter', 'Escape'])('returns to the placed cell after %s in the preview', (key) => {
  const { container, sent } = open();
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  act(() => cell.focus());
  fireEvent.keyDown(cell, { key: 'Enter' });
  const back = screen.getByRole('button', { name: 'Take it back' });
  const control = key === 'Escape' ? screen.getByRole('button', { name: '2' }) : back;
  control.focus();
  if (key === 'Escape') fireEvent.keyDown(control, { key });
  else fireEvent.click(control, { detail: 0 });

  expect(back).not.toBeInTheDocument();
  expect(cell).toHaveFocus();
  expect(cell).not.toHaveAttribute('aria-pressed', 'true');
  fireEvent.keyDown(cell, { key: 'Enter', repeat: true });
  expect(cell).not.toHaveAttribute('aria-pressed', 'true');
  fireEvent.keyDown(cell, { key: 'ArrowRight' });
  expect(container.querySelector('[data-x="4"][data-y="4"]')).toHaveFocus();
  expect(sent).not.toHaveBeenCalled();
});

it('leaves the board unfocused after a pointer withdraws a placement', () => {
  const { container, sent } = open();
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  fireEvent.click(cell);
  const back = screen.getByRole('button', { name: 'Take it back' });
  back.focus();
  fireEvent.click(back, { detail: 1 });
  expect(back).not.toBeInTheDocument();
  expect(cell).not.toHaveFocus();
  expect(sent).not.toHaveBeenCalled();
});

it('can undo a tentative stack before swapping without committing any rings', () => {
  const { container, sent } = open();
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  fireEvent.click(cell);
  fireEvent.click(cell);
  const cancel = screen.getByRole('button', { name: 'Take it back' });
  const count = screen.getByRole('group', { name: 'Rings to place' });
  expect(count.parentElement).toContainElement(cancel);
  expect(screen.getByRole('button', { name: '2' })).toHaveAttribute('aria-pressed', 'true');
  fireEvent.click(cancel);
  expect(cancel).not.toBeInTheDocument();
  expect(sent).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Swap colours' }));
  expect(sent).toHaveBeenCalledTimes(1);
  expect(sent.mock.calls[0][0].move.moveType).toBe('swap_sides');
});

it('keeps a full-length opponent name readable alongside the turn and clock', () => {
  const { game, publish, sent } = open(1);
  const name = 'RhythmAndBluesPlayerOfTheYear123';
  publish({
    ...game,
    players: game.players.map((player) =>
      player.playerNumber === 2 ? { ...player, username: name, timeRemaining: 600000 } : player
    ),
  });
  const heading = screen.getByRole('heading', { name: 'Waiting for ' + name });
  const panel = screen.getByTestId('player-panel-2');
  expect(panel).toHaveAccessibleName(name);
  expect(panel).toContainElement(screen.getByTitle(name));
  expect(panel).toContainElement(screen.getByTestId('player-clock-2'));
  expect(heading.closest('[data-testid="turn-guide"]')).toHaveClass('[overflow-wrap:anywhere]');
  expect(sent).not.toHaveBeenCalled();
});

it.each([1, 2])('brings only my running clock to the turn guide when I am seat %i', (viewer) => {
  const { game, publish, sent } = open(viewer);
  const timed = {
    ...game,
    players: game.players.map((player) => ({ ...player, timeRemaining: 600000 })),
  };
  publish(timed);
  const mine = screen.getByTestId('player-clock-' + viewer);
  expect(screen.getByTestId('player-panel-' + viewer)).toContainElement(mine);
  expect(screen.getAllByRole('timer')).toHaveLength(2);
  if (viewer === game.currentPlayer) {
    expect(mine).toHaveAttribute('data-turn-clock');
  } else {
    expect(mine).not.toHaveAttribute('data-turn-clock');
  }
  expect(screen.getByTestId('player-clock-' + (3 - viewer))).not.toHaveAttribute('data-turn-clock');
  publish({ ...timed, timeControl: { ...game.timeControl, initialTime: 0 } });
  expect(screen.queryByTestId('player-clock-' + viewer)).not.toBeInTheDocument();
  expect(sent).not.toHaveBeenCalled();
});

it('recovers the opening swap after turning a phone but leaves deliberate scrolling alone', async () => {
  const descriptor = Object.getOwnPropertyDescriptor(document, 'scrollingElement');
  const page = document.createElement('div');
  const width = window.innerWidth;
  const height = window.innerHeight;
  Object.defineProperty(document, 'scrollingElement', { configurable: true, value: page });
  let hidden = 0;
  let room = 124;
  const bounds = jest
    .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
    .mockImplementation(function (this: HTMLElement) {
      const board = this.getAttribute('role') === 'grid';
      const top = board ? room : window.innerHeight + hidden - 44;
      return { top, bottom: top + 44, height: 44 } as DOMRect;
    });
  const resize = async (w: number) => {
    window.innerWidth = w;
    await act(async () => {
      fireEvent.resize(window);
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    });
  };
  try {
    const { sent, container } = open();
    await act(async () => {
      page.scrollTop = 7;
    });
    // A shorter viewport can hide a visible offer even without rotating.
    window.innerHeight = height - 64;
    hidden = 56;
    await resize(width);
    expect(page.scrollTop).toBe(71);
    window.innerHeight = height;
    hidden = -8;
    await resize(width);
    expect(page.scrollTop).toBe(71);

    // The player moved the page. Do not undo that when the bar comes back.
    page.scrollTop = 7;
    window.innerHeight = height - 90;
    hidden = 86;
    await resize(width);
    expect(page.scrollTop).toBe(7);
    await resize(320);
    expect(page.scrollTop).toBe(101);
    room = 12;
    page.scrollTop = 32;
    await resize(450);
    expect(page.scrollTop).toBe(32);
    // A return to portrait can put the first row above the screen.
    room = -30;
    hidden = -110;
    page.scrollTop = 100;
    await resize(375);
    expect(page.scrollTop).toBe(62);

    room = 124;
    hidden = 86;
    page.scrollTop = 32;
    const edit = document.createElement('input');
    container.append(edit);
    edit.focus();
    await resize(568);
    expect(page.scrollTop).toBe(32);
    expect(edit).toHaveFocus();
    expect(sent).not.toHaveBeenCalled();
  } finally {
    window.innerWidth = width;
    window.innerHeight = height;
    bounds.mockRestore();
    if (descriptor) Object.defineProperty(document, 'scrollingElement', descriptor);
    else Reflect.deleteProperty(document, 'scrollingElement');
  }
});

it('keeps a lost opponent notice after the opening controls until they return', () => {
  const { game, socket, container, sent } = open();
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  const player = game.players[0];
  const data = { gameId: game.id, player, playerNumber: player.playerNumber };
  fireEvent.click(cell);
  fireEvent.click(cell);
  const undo = screen.getByRole('button', { name: 'Take it back' });
  undo.focus();
  act(() => {
    socket.emit('player_disconnected', { data });
  });
  const waiting = screen.getByText(/Waiting for them to come back/);
  expect(waiting.closest('[role="status"]')).toHaveTextContent(player.username);
  // A new row above the board or placement buttons moves the next tap.
  expect(undo.compareDocumentPosition(waiting) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(undo).toHaveFocus();
  act(() => {
    socket.emit('player_reconnected', { data });
  });
  expect(waiting).not.toBeInTheDocument();
  expect(undo).toHaveFocus();
  expect(screen.getByRole('button', { name: '2' })).toHaveAttribute('aria-pressed', 'true');
  expect(sent).not.toHaveBeenCalled();
});

it('warns in the header without inserting a row above the opening move when a check is late', () => {
  jest.useFakeTimers();
  try {
    const { socket, sent } = open();
    const offer = screen.getByRole('button', { name: 'Swap colours' });
    offer.focus();
    const warning = () => screen.queryByText(/this picture may be out of date/i);
    act(() => {
      jest.advanceTimersByTime(25_000);
    });
    const clock = screen.getByTestId('player-clock-2');
    expect(warning()).toBeNull();
    expect(screen.queryByText('No update')).toBeNull();
    act(() => {
      jest.advanceTimersByTime(11_000);
    });
    const notice = screen.getByText(/this picture may be out of date/i);
    expect(notice.closest('[role="status"]')).toBeInTheDocument();
    expect(offer.compareDocumentPosition(notice) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const cue = screen.getByText('Server quiet');
    expect(screen.getByRole('banner')).toContainElement(cue);
    expect(cue).toBeVisible();
    // The header and full message may both have scrolled off a phone.
    const delay = screen.getByText('No update');
    expect(clock).toContainElement(delay);
    expect(delay).toHaveAttribute('aria-hidden', 'true');
    expect(offer).toHaveFocus();
    act(() => {
      socket.io.emit('ping');
    });
    expect(warning()).toBeNull();
    expect(screen.getByText('Server quiet')).toBe(cue);
    expect(cue).not.toBeVisible();
    expect(clock).toBeInTheDocument();
    expect(screen.queryByText('No update')).toBeNull();
    expect(offer).toHaveFocus();
    expect(sent).not.toHaveBeenCalled();
  } finally {
    jest.useRealTimers();
  }
});

it.each([
  [2, 1, 0, 142],
  [2, 1, 0, 12, -4],
  [2, 1, 0, 0, -24],
  [2, 2, 0, 0],
  [2, 1, 29, 29],
  [4, 1, 0, 142],
  [3, 1, 0, 142],
  [4, 2, 0, 0],
  [3, 1, 29, 29],
])(
  'shows the first move at a %i-seat table for viewer %i with scroll %i',
  (numPlayers, viewer, scroll, expected, overflow = 126) => {
    const descriptor = Object.getOwnPropertyDescriptor(document, 'scrollingElement');
    const page = document.createElement('div');
    page.scrollTop = scroll;
    Object.defineProperty(document, 'scrollingElement', { configurable: true, value: page });
    const bounds = jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        if (this.getAttribute('role') === 'grid')
          return { top: 280, bottom: window.innerHeight + overflow - 144 } as DOMRect;
        return {
          top: window.innerHeight + overflow - 134,
          bottom: window.innerHeight + overflow,
        } as DOMRect;
      });
    try {
      const first = createTestGameState({ numPlayers, currentPlayer: 1 });
      const { publish, sent } = open(viewer, first);
      expect(swap()).toBeNull();
      expect(page.scrollTop).toBe(expected);
      page.scrollTop = 0;
      publish({ ...first });
      expect(page.scrollTop).toBe(0);
      expect(sent).not.toHaveBeenCalled();
    } finally {
      bounds.mockRestore();
      if (descriptor) Object.defineProperty(document, 'scrollingElement', descriptor);
      else Reflect.deleteProperty(document, 'scrollingElement');
    }
  }
);
