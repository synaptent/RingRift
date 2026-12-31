/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import type { GameState, Move, Position } from '../../../src/shared/types/game';
import { addMarker, addStack, createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

const from = { x: 2, y: 2 };
const landing = { x: 2, y: 5 };
const slide = (start: Position, to: Position) =>
  ({
    id: `${start.x},${start.y}-${to.x},${to.y}`,
    type: 'move_stack',
    player: 1,
    from: start,
    to,
  }) as Move;
const place = { id: 'place', type: 'place_ring', player: 1, to: from, placementCount: 1 } as Move;

function open(overrides: Partial<GameState>, validMoves: Move[]) {
  const game = createTestGameState({ currentPlayer: 1, currentPhase: 'movement', ...overrides });
  if (game.currentPhase === 'movement') addStack(game.board, from, 1, 2);
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  // Node's emitter throws on an 'error' event that nobody listens to.
  socket.on('error', () => undefined);
  const sent = jest.fn();
  socket.on('player_move', sent);
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  const snapshot = (state: Partial<GameState> = {}, moves = validMoves) =>
    act(() => {
      const next = { ...game, ...state };
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: game.id,
          gameState: { ...next, board: serializeBoardState(next.board) },
          validMoves: moves,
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
  snapshot();
  return { game, socket, sent, snapshot };
}

const guide = () => screen.getByTestId('turn-guide');
const press = ({ x, y }: Position) => {
  const space = screen
    .getByTestId('board-view')
    .querySelector(`button[data-x="${x}"][data-y="${y}"]`);
  if (!space) throw new Error(`No space at ${x},${y}`);
  fireEvent.click(space);
};
const refuse = (socket: EventEmitter, event?: string) =>
  act(() => {
    socket.emit('error', { type: 'error', code: 'MOVE_REJECTED', message: 'No', event });
  });

/** A ring has just been placed, so this one stack has to move. */
const mustMove = () => open({ mustMoveFromStackKey: '2,2' }, [slide(from, landing)]);

beforeEach(() => {
  jest.mocked(io).mockReset();
  jest.spyOn(console, 'warn').mockImplementation(() => undefined);
});
afterEach(() => {
  jest.restoreAllMocks();
});

describe('the turn guide while a move is on its way to the server', () => {
  const landingCell = () =>
    screen
      .getByTestId('board-view')
      .querySelector(`button[data-x="${landing.x}"][data-y="${landing.y}"]`)!;

  function tap(target: Element, time: number, x = 61) {
    for (const type of ['pointerdown', 'click']) {
      const event = new MouseEvent(type, { bubbles: true, detail: 1, clientX: x, clientY: 190 });
      Object.defineProperty(event, 'timeStamp', { value: time });
      fireEvent(target, event);
    }
  }

  it('keeps a second tap closing How this works from moving the selected stack', () => {
    const { sent } = mustMove();
    const opener = screen.getByTestId('turn-guide-help');
    opener.focus();
    fireEvent.click(opener);
    const close = screen.getByRole('button', { name: 'Close' });
    tap(close, 1000);
    expect(close.isConnected).toBe(false);
    expect(opener).toHaveFocus();
    tap(landingCell(), 1080, 62);
    expect(sent).not.toHaveBeenCalled();
    tap(landingCell(), 1430);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it.each(['button', 'backdrop'])(
    'does not send a move on a second tap closing the controls via the %s',
    (via) => {
      const { sent } = mustMove();
      fireEvent.click(screen.getByTestId('board-controls-button'));
      const overlay = screen.getByTestId('board-controls-overlay');
      tap(
        via === 'button'
          ? screen.getByTestId('board-controls-close-button')
          : overlay.firstElementChild!,
        1000
      );
      expect(overlay.isConnected).toBe(false);
      const cell = landingCell();
      tap(cell, 1080, 62);
      expect(sent).not.toHaveBeenCalled();
      tap(cell, 1430);
      expect(sent).toHaveBeenCalledTimes(1);
    }
  );

  it('lets a player tap a different landing immediately after closing controls', () => {
    const { sent } = mustMove();
    fireEvent.click(screen.getByTestId('board-controls-button'));
    tap(screen.getByTestId('board-controls-close-button'), 1000);
    tap(landingCell(), 1080, 99);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('lets a keyboard user move immediately after closing controls', () => {
    const { sent } = mustMove();
    fireEvent.click(screen.getByTestId('board-controls-button'));
    fireEvent.keyDown(screen.getByTestId('board-controls-close-button'), { key: 'Escape' });
    expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('respects hidden move marks without disabling the legal landing', () => {
    const key = 'ringrift_backend_show_valid_targets';
    localStorage.setItem(key, 'false');
    try {
      const { sent } = mustMove();
      const board = screen.getByTestId('board-view');
      expect(board.querySelector('.valid-move-cell')).toBeNull();
      expect(guide()).not.toHaveTextContent('marked space');
      fireEvent.click(screen.getByTestId('board-controls-button'));
      expect(screen.getByTestId('board-controls-basic-section')).toHaveTextContent(
        'Move marks are off. Press where you want to land'
      );
      fireEvent.click(screen.getByTestId('board-controls-close-button'));
      fireEvent.click(screen.getByText('More'));
      fireEvent(screen.getByTestId('backend-advanced-sidebar-panels'), new Event('toggle'));
      const marks = screen.getByLabelText('Mark the spaces I can use');
      fireEvent.click(marks);
      expect(board.querySelector('.valid-move-cell')).not.toBeNull();
      expect(guide()).toHaveTextContent('marked space');
      fireEvent.click(screen.getByTestId('board-controls-button'));
      expect(screen.getByTestId('board-controls-basic-section')).toHaveTextContent(
        'Press a marked space'
      );
      fireEvent.click(screen.getByTestId('board-controls-close-button'));
      fireEvent.click(marks);
      expect(board.querySelector('.valid-move-cell')).toBeNull();
      press({ x: 3, y: 4 });
      expect(sent).not.toHaveBeenCalled();
      expect(guide()).toHaveTextContent('That stack cannot land there');
      expect(guide()).not.toHaveTextContent('marked space');
      press(landing);
      expect(sent).toHaveBeenCalledTimes(1);
    } finally {
      localStorage.removeItem(key);
    }
  });

  it('explains an out-of-turn tap without carrying the hint into later turns', () => {
    const move = slide(from, landing);
    const { sent, snapshot } = open({ currentPlayer: 2 }, []);
    press(from);
    press(landing);
    expect(sent).not.toHaveBeenCalled();
    expect(guide()).toHaveTextContent('It is not your turn yet.');

    snapshot({ currentPlayer: 1, mustMoveFromStackKey: '2,2' }, [move]);
    expect(guide()).not.toHaveTextContent('not your turn');
    expect(guide()).toHaveTextContent('Now move 2 or more spaces');
    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
    snapshot({ currentPlayer: 2, moveHistory: [move] }, []);
    expect(guide()).toHaveTextContent('Waiting for');
    expect(guide()).not.toHaveTextContent('not your turn');
  });

  it('says the move is being sent, not that the stack cannot move', () => {
    const { game, sent, snapshot } = mustMove();
    expect(guide()).toHaveTextContent('Now move 2 or more spaces');

    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
    expect(guide()).not.toHaveTextContent('cannot move');
    expect(guide()).toHaveTextContent('Sending your move');

    snapshot({ currentPlayer: 2, moveHistory: [...game.moveHistory, slide(from, landing)] }, []);
    expect(guide()).toHaveTextContent('Waiting for');
  });

  it('says so too for a stack the player picked', () => {
    const other = { x: 6, y: 6 };
    open({}, [slide(from, landing), slide(other, { x: 6, y: 4 })]);
    press(from);
    press(landing);
    expect(guide()).toHaveTextContent('Sending your move');
  });

  it('keeps one Enter from both opening and closing Controls as focus moves', () => {
    mustMove();
    const opener = screen.getByTestId('board-controls-button');
    opener.focus();
    fireEvent.click(opener);
    const close = screen.getByTestId('board-controls-close-button');
    expect(close).toHaveFocus();
    expect(fireEvent.keyDown(close, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyDown(close, { key: 'Enter' })).toBe(true);
    fireEvent.click(close);
    expect(opener).toHaveFocus();
    expect(fireEvent.keyDown(opener, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyDown(opener, { key: 'Enter' })).toBe(true);
  });

  it.each(['1', 'Take it back'])(
    'protects the pending rings when Enter returns from Controls to %s',
    (name) => {
      const { sent } = open({ currentPhase: 'ring_placement' }, [
        place,
        { ...place, id: 'place-2', placementCount: 2 } as Move,
        { ...place, id: 'place-3', placementCount: 3 } as Move,
      ]);
      press(from);
      const three = screen.getByRole('button', { name: '3', pressed: false });
      fireEvent.click(three);
      const target = screen.getByRole('button', { name });
      target.focus();
      fireEvent.keyDown(target, { key: '?' });
      fireEvent.click(screen.getByTestId('board-controls-close-button'));
      expect(target).toHaveFocus();
      expect(fireEvent.keyDown(target, { key: 'Enter', repeat: true })).toBe(false);
      expect(three).toHaveAttribute('aria-pressed', 'true');
      expect(fireEvent.keyDown(target, { key: 'Enter' })).toBe(true);
      fireEvent.click(target);
      if (name === '1') expect(target).toHaveAttribute('aria-pressed', 'true');
      else expect(three).not.toBeInTheDocument();
      expect(sent).not.toHaveBeenCalled();
    }
  );

  it.each(['button', 'stack'])(
    'clears a missed landing when changing the pending count by %s',
    (method) => {
      const { game, sent, snapshot } = open({ currentPhase: 'ring_placement' }, [
        place,
        { ...place, id: 'place-2', placementCount: 2 } as Move,
        { ...place, id: 'place-3', placementCount: 3 } as Move,
      ]);
      // A marker can be a landing but cannot start another placement.
      const near = { x: 2, y: 3 };
      addMarker(game.board, near, 2);
      snapshot();
      const choose = (name: string) =>
        fireEvent.click(screen.getByRole('button', { name, pressed: false }));
      press(from);
      choose('3');
      press(near);
      expect(screen.getByTestId('invalid-move-reason')).toBeVisible();
      expect(guide().querySelector('button[aria-pressed="true"]')).toHaveTextContent('3');
      fireEvent.click(screen.getByRole('button', { name: '3', pressed: true }));
      expect(screen.getByTestId('invalid-move-reason')).toBeVisible();

      if (method === 'stack') press(from);
      else choose('1');
      expect(sent).not.toHaveBeenCalled();
      expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
      const target = screen
        .getByTestId('board-view')
        .querySelector('button[data-x="2"][data-y="3"]');
      expect(target).not.toHaveClass('invalid-move-shake');
      expect(target).toHaveClass('valid-move-cell');
      press(near);
      expect(screen.getByRole('alertdialog', { name: /costs you your last stack/ })).toBeVisible();
      expect(sent).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Move anyway' }));
      expect(sent).toHaveBeenCalledTimes(1);
      expect(guide()).toHaveTextContent('Sending your move');
    }
  );

  it('says so for a ring, and for the move that follows it by itself', () => {
    const { game, sent, snapshot } = open({ currentPhase: 'ring_placement' }, [
      place,
      { ...place, id: 'place-2', placementCount: 2 } as Move,
    ]);
    press(from);
    press({ x: 2, y: 3 });
    expect(sent).toHaveBeenCalledTimes(1);
    expect(guide()).toHaveTextContent('Sending your move');

    addStack(game.board, from, 1, 1);
    snapshot({ currentPhase: 'movement', mustMoveFromStackKey: '2,2', moveHistory: [place] }, [
      slide(from, { x: 2, y: 3 }),
    ]);
    expect(sent).toHaveBeenCalledTimes(2);
    expect(guide()).toHaveTextContent('Sending your move');
  });

  it.each(['player_move', undefined])(
    'offers the same stack again after a refusal (%s)',
    (event) => {
      const { socket, sent } = mustMove();
      press(landing);
      refuse(socket, event);
      expect(guide()).toHaveTextContent('Now move 2 or more spaces');
      press(landing);
      expect(sent).toHaveBeenCalledTimes(2);
      expect(guide()).toHaveTextContent('Sending your move');
    }
  );

  it('keeps waiting when only a chat message was refused', () => {
    const { socket } = mustMove();
    press(landing);
    refuse(socket, 'chat_message');
    expect(guide()).toHaveTextContent('Sending your move');
  });

  it('gives way to a lost connection, and does not come back with the board', () => {
    const { socket, snapshot } = mustMove();
    press(landing);
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
    });
    expect(guide()).toHaveTextContent('Moves are paused');
    act(() => {
      socket.connected = true;
      socket.emit('connect');
    });
    snapshot();
    expect(guide()).toHaveTextContent('Now move 2 or more spaces');
  });

  it('does not claim to send a move that never left', () => {
    const { socket, sent } = mustMove();
    socket.connected = false;
    press(landing);
    expect(sent).not.toHaveBeenCalled();
    expect(guide()).not.toHaveTextContent('Sending your move');
  });

  it('waits for the server choice to clear before advancing an automatic pass', () => {
    jest.useFakeTimers();
    try {
      const { sent, socket, game } = open({ currentPhase: 'line_processing' }, [
        { id: 'pass', type: 'no_line_action', player: 1, to: from } as Move,
      ]);
      act(() => {
        jest.advanceTimersByTime(100);
        socket.emit('player_choice_required', {
          gameId: game.id,
          id: 'lines',
          type: 'line_order',
          prompt: 'Choose a line',
          playerNumber: 1,
          options: ['row', 'column'].map((lineId) => ({
            lineId,
            moveId: 'line-' + lineId,
            markerPositions: [1, 2, 3, 4].map((i) =>
              lineId === 'row' ? { x: i, y: 2 } : { x: 2, y: i }
            ),
          })),
          timeoutMs: 5000,
        });
      });
      act(() => {
        jest.advanceTimersByTime(300);
      });
      expect(sent).not.toHaveBeenCalled();
      act(() => {
        socket.emit('player_choice_canceled', 'lines');
      });
      act(() => {
        jest.advanceTimersByTime(200);
      });
      expect(sent).toHaveBeenCalledTimes(1);
    } finally {
      jest.useRealTimers();
    }
  });

  it('keeps the automatic pass paused while a broken choice awaits correction', () => {
    jest.useFakeTimers();
    try {
      const { sent, socket, game } = open({ currentPhase: 'line_processing' }, [
        { id: 'pass', type: 'no_line_action', player: 1, to: from } as Move,
      ]);
      act(() => {
        socket.emit('player_choice_required', {
          gameId: game.id,
          id: 'lines',
          type: 'line_order',
          playerNumber: 1,
          prompt: 'Choose a line',
          options: [{ markerPositions: null }],
        });
      });
      act(() => {
        jest.advanceTimersByTime(300);
      });
      expect(sent).not.toHaveBeenCalled();
      act(() => {
        socket.emit('player_choice_canceled', 'lines');
      });
      act(() => {
        jest.advanceTimersByTime(200);
      });
      expect(sent).toHaveBeenCalledTimes(1);
    } finally {
      jest.useRealTimers();
    }
  });

  it('stays quiet about a step the rules pass over', () => {
    jest.useFakeTimers();
    try {
      const { sent } = open({ currentPhase: 'ring_placement' }, [
        { id: 'pass', type: 'no_placement_action', player: 1, to: { x: 0, y: 0 } } as Move,
      ]);
      act(() => {
        jest.advanceTimersByTime(200);
      });
      expect(sent).toHaveBeenCalledTimes(1);
      expect(guide()).not.toHaveTextContent('Sending your move');
    } finally {
      jest.useRealTimers();
    }
  });

  it.each(['square8', 'hex8'] as const)(
    'clears an old warning when picking a stack and keeps the next miss (%s)',
    (boardType) => {
      const hex = boardType === 'hex8';
      const start = hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
      const near = hex ? { x: 1, y: 0, z: -1 } : { x: 1, y: 0 };
      const { game, sent, snapshot } = open({ currentPhase: 'ring_placement', boardType }, [
        { id: 'pass', type: 'skip_placement', player: 1, to: start } as Move,
        { ...place, to: hex ? { x: 2, y: 1, z: -3 } : { x: 2, y: 1 } } as Move,
      ]);
      addStack(game.board, start, 1, 2);
      addMarker(game.board, near, 2);
      snapshot();
      const marker = () =>
        screen.getByTestId('board-view').querySelector('button[data-x="1"][data-y="0"]');

      press(near);
      expect(guide()).toHaveTextContent('You cannot place a ring there');
      expect(marker()).toHaveClass('invalid-move-shake');
      press(start);
      expect(guide()).toHaveTextContent('Now move 2 or more spaces');
      expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
      expect(marker()).not.toHaveClass('invalid-move-shake');

      press(near);
      expect(screen.getByTestId('invalid-move-reason')).toBeVisible();
      snapshot();
      expect(screen.getByTestId('invalid-move-reason')).toBeVisible();
      expect(sent).not.toHaveBeenCalled();
      press({ x: 0, y: 3 });
      expect(sent).toHaveBeenCalledTimes(1);
      expect(sent.mock.calls[0][0].move.moveType).toBe('skip_placement');
    }
  );

  it('does not warn against a landing the newly picked stack can reach', () => {
    const other = { x: 5, y: 2 };
    const target = { x: 5, y: 4 };
    const { game, snapshot, sent } = open({}, [slide(from, landing), slide(other, target)]);
    addStack(game.board, other, 1, 2);
    snapshot();
    press(from);
    press(target);
    expect(guide()).toHaveTextContent('That stack cannot land there');
    press(other);
    expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
    press(target);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('clears the old warning when a freely chosen stack is put back', () => {
    const { sent } = open({}, [slide(from, landing), slide({ x: 6, y: 6 }, { x: 6, y: 4 })]);
    press(from);
    press({ x: 2, y: 3 });
    expect(screen.getByTestId('invalid-move-reason')).toBeVisible();
    press(from);
    expect(guide()).toHaveTextContent('Your turn: pick a stack');
    expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
    expect(sent).not.toHaveBeenCalled();
  });

  it('keeps the warning when the same stack still has to move', () => {
    const { sent, snapshot } = mustMove();
    press({ x: 2, y: 3 });
    expect(screen.getByTestId('invalid-move-reason')).toBeVisible();
    press(from);
    snapshot();
    expect(screen.getByTestId('invalid-move-reason')).toBeVisible();
    expect(sent).not.toHaveBeenCalled();
  });

  it('keeps the stack that has to move picked when it is pressed again', () => {
    const { sent } = mustMove();
    press(from);
    expect(guide()).toHaveTextContent('Now move 2 or more spaces');
    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('still puts back a stack the player picked freely', () => {
    open({}, [slide(from, landing), slide({ x: 6, y: 6 }, { x: 6, y: 4 })]);
    press(from);
    expect(guide()).toHaveTextContent('Now move 2 or more spaces');
    press(from);
    expect(guide()).toHaveTextContent('Your turn: pick a stack');
  });

  it.each([
    ['square8', 'new'],
    ['hex8', 'new'],
    ['square8', 'existing'],
    ['hex8', 'existing'],
  ] as const)(
    'distinguishes a landing from placing on a marker (%s, %s stack)',
    (boardType, stack) => {
      const hex = boardType === 'hex8';
      const start = hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
      const near = hex ? { x: 1, y: 0, z: -1 } : { x: 1, y: 0 };
      const placing = stack === 'new';
      const offered = placing
        ? [
            { ...place, to: start } as Move,
            { ...place, id: 'double', to: start, placementCount: 2 } as Move,
          ]
        : [
            { id: 'pass', type: 'skip_placement', player: 1, to: start } as Move,
            { ...place, to: hex ? { x: 2, y: 1, z: -3 } : { x: 2, y: 1 } } as Move,
          ];
      const { game, sent, snapshot } = open({ currentPhase: 'ring_placement', boardType }, offered);
      if (!placing) addStack(game.board, start, 1, 2);
      game.board.markers.set(hex ? '1,0,-1' : '1,0', {
        position: near,
        player: 2,
        type: 'regular',
      });
      snapshot();
      press(near);
      expect(guide()).toHaveTextContent('You cannot place a ring there');

      press(start);
      if (placing) press(start);
      expect(guide()).toHaveTextContent('Now move 2 or more spaces');
      press(near);
      expect(guide()).toHaveTextContent('That stack cannot land there');
      expect(guide()).not.toHaveTextContent('cannot place');
      expect(sent).not.toHaveBeenCalled();
      press({ x: 0, y: 3 });
      expect(sent).toHaveBeenCalledTimes(1);
      const { moveType, position } = sent.mock.calls[0][0].move;
      expect(moveType).toBe(placing ? 'place_ring' : 'skip_placement');
      if (placing) expect(JSON.parse(position)).toMatchObject({ to: start, placementCount: 2 });
    }
  );

  it('takes a fresh placement on a legal empty space too close for the pending stack', () => {
    const near = { x: 2, y: 3 };
    const { sent } = open({ currentPhase: 'ring_placement' }, [
      place,
      { ...place, id: 'double', placementCount: 2 } as Move,
      { ...place, id: 'other', to: near } as Move,
    ]);
    press(from);
    press(from);
    press(near);
    expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
    expect(sent).toHaveBeenCalledTimes(1);
    const { moveType, position } = sent.mock.calls[0][0].move;
    expect(moveType).toBe('place_ring');
    expect(JSON.parse(position)).toMatchObject({ to: near, placementCount: 1 });
  });

  it('still says when a stack really cannot move', () => {
    const pass = { id: 'pass', type: 'no_placement_action', player: 1, to: from } as Move;
    const { game, snapshot } = open({ currentPhase: 'ring_placement' }, [
      pass,
      { ...pass, id: 'b' },
    ]);
    // Ten rings high, so every landing is off the board.
    addStack(game.board, from, 1, 10);
    snapshot();
    press(from);
    expect(guide()).toHaveTextContent('That stack cannot move');
    expect(guide()).toHaveTextContent('Pick another one.');
  });
});

describe('presses on the board while a jump is on its way to the server', () => {
  const jump = (start: Position, over: Position, to: Position, type = 'overtaking_capture') =>
    ({ ...slide(start, to), type, captureTarget: over }) as Move;
  const over = { x: 2, y: 3 };
  const further = { x: 2, y: 6 };
  const elsewhere = { x: 7, y: 7 };
  const jumps = [jump(from, over, landing), jump(from, over, further)];

  function jumping(phase: 'movement' | 'capture' | 'chain_capture' = 'capture') {
    const type = phase === 'chain_capture' ? 'continue_capture_segment' : 'overtaking_capture';
    const moves = jumps.map((move) => ({ ...move, type }) as Move);
    const page = open({ currentPhase: phase }, moves);
    // Only the movement phase puts the first stack down by itself.
    if (phase !== 'movement') addStack(page.game.board, from, 1, 2);
    addStack(page.game.board, over, 2, 1);
    page.snapshot();
    return page;
  }
  const lose = (socket: EventEmitter & { connected: boolean }) =>
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
    });
  const comeBack = (socket: EventEmitter & { connected: boolean }) =>
    act(() => {
      socket.connected = true;
      socket.emit('connect');
    });
  const pressKey = (key: string) => fireEvent.keyDown(screen.getByTestId('board-view'), { key });

  it.each(['movement', 'capture', 'chain_capture'] as const)(
    'sends one move for a double press and blames nobody (%s)',
    (phase) => {
      const { sent } = jumping(phase);
      press(landing);
      press(landing);
      press(further);
      press(elsewhere);
      press(from);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(guide()).toHaveTextContent('Sending your move');
      expect(guide()).not.toHaveTextContent('cannot land');
      expect(guide()).not.toHaveTextContent('have to keep jumping');
    }
  );

  it.each(['square8', 'hex8'] as const)(
    'explains a missed mandatory jump and accepts the next landing on %s',
    (boardType) => {
      const cell = (x: number) => (boardType === 'hex8' ? { x, y: 0, z: -x } : { x, y: 0 });
      const start = boardType === 'hex8' ? -2 : 1;
      const stack = cell(start);
      const target = cell(start + 2);
      const to = cell(start + 4);
      const moves = [to, cell(start + 5)].map((end) =>
        jump(stack, target, end, 'continue_capture_segment')
      );
      const { game, sent, snapshot } = open({ currentPhase: 'chain_capture', boardType }, moves);
      addStack(game.board, stack, 1, 2);
      addStack(game.board, target, 2, 1);
      snapshot();

      // A new player taps the stack to jump over instead of a space beyond it.
      press(target);
      expect(sent).not.toHaveBeenCalled();
      expect(guide()).toHaveTextContent('You have to keep jumping');
      press(to);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(sent.mock.calls[0][0].move).toMatchObject({ moveType: 'continue_capture_segment' });
      expect(guide()).toHaveTextContent('Sending your move');
      expect(guide()).not.toHaveTextContent('You have to keep jumping');
    }
  );

  it('waits for the current player’s jump offers before explaining a missed landing', () => {
    const { snapshot, sent } = open({ currentPhase: 'chain_capture' }, []);
    press(elsewhere);
    snapshot({}, [{ ...jumps[0], player: 2 }, slide(from, landing)]);
    press(elsewhere);
    expect(sent).not.toHaveBeenCalled();
    expect(guide()).not.toHaveTextContent('You have to keep jumping');
  });

  it.each(['capture', 'chain_capture'] as const)(
    'explains the price of a marker only while it is a jump landing (%s)',
    (phase) => {
      const { game, sent, snapshot } = jumping(phase);
      const warning = 'Landing on a marker costs your top ring.';
      addMarker(game.board, elsewhere, 1);
      snapshot();
      expect(guide()).not.toHaveTextContent(warning);
      addMarker(game.board, landing, 2);
      snapshot();
      expect(guide()).toHaveTextContent(warning);
      press(further);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(guide()).not.toHaveTextContent(warning);
    }
  );

  it('drops the complaint about an earlier press once the jump leaves', () => {
    const { sent } = jumping();
    press(elsewhere);
    expect(guide()).toHaveTextContent('Press beyond the stack.');
    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
    expect(guide()).not.toHaveTextContent('Press beyond the stack.');
  });

  it.each(['player_move', undefined])('takes a new press after a refusal (%s)', (event) => {
    const { socket, sent } = jumping('chain_capture');
    press(landing);
    refuse(socket, event);
    expect(guide()).toHaveTextContent('Keep jumping');
    expect(sent).toHaveBeenCalledTimes(1);
    press(further);
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('takes a new press after a reconnect, once the board is back', () => {
    const { socket, sent, snapshot } = jumping();
    press(landing);
    lose(socket);
    comeBack(socket);
    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
    snapshot();
    press(landing);
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('takes a new press when the answer never comes', () => {
    jest.useFakeTimers();
    try {
      const { sent } = jumping();
      press(landing);
      act(() => {
        jest.advanceTimersByTime(9_000);
      });
      press(landing);
      expect(sent).toHaveBeenCalledTimes(1);
      act(() => {
        jest.advanceTimersByTime(1_000);
      });
      expect(sent).toHaveBeenCalledTimes(1);
      expect(guide()).toHaveTextContent('Jump a stack');
      press(landing);
      expect(sent).toHaveBeenCalledTimes(2);
    } finally {
      jest.useRealTimers();
    }
  });

  function nextJump({ game, snapshot }: ReturnType<typeof jumping>, first = jumps[0]) {
    const next = { x: 5, y: 5 };
    game.board.stacks.clear();
    addStack(game.board, landing, 1, 3);
    addStack(game.board, { x: 3, y: 5 }, 2, 1);
    snapshot({ currentPhase: 'chain_capture', moveHistory: [first] }, [
      jump(landing, { x: 3, y: 5 }, next, 'continue_capture_segment'),
    ]);
    return next;
  }

  it.each(['capture', 'chain_capture'] as const)(
    'clears the jump lesson only when the server advances from %s to the next landing',
    (phase) => {
      const page = jumping(phase);
      fireEvent.click(screen.getByTestId('turn-guide-help'));
      const lesson = screen.getByRole('dialog');
      press(landing);
      expect(lesson).toBeVisible();
      refuse(page.socket, 'player_move');
      page.snapshot();
      expect(lesson).toBeVisible();
      press(landing);
      const first =
        phase === 'capture' ? jumps[0] : jump(from, over, landing, 'continue_capture_segment');
      nextJump(page, first);
      expect(guide()).toHaveTextContent('Keep jumping');
      expect(lesson).not.toBeInTheDocument();
      expect(page.sent).toHaveBeenCalledTimes(2);
      fireEvent.click(screen.getByTestId('turn-guide-help'));
      expect(screen.getByRole('dialog', { name: 'Jumping again' })).toBeVisible();
    }
  );

  it('plays a chain of jumps, one press for each board', () => {
    const page = jumping();
    const { sent } = page;
    press(landing);
    press(landing);
    const next = nextJump(page);
    expect(guide()).toHaveTextContent('Keep jumping');
    press(next);
    press(next);
    expect(sent).toHaveBeenCalledTimes(2);
    expect(sent.mock.calls[1][0].move).toMatchObject({ moveType: 'continue_capture_segment' });
  });

  it.each(['timer', 'press', 'replace'])('answers only a live, sole payment by %s', (via) => {
    jest.useFakeTimers();
    try {
      const { game, sent, socket } = jumping();
      const answered = jest.fn();
      socket.on('player_choice_response', answered);
      press(landing);
      const option = {
        stackPosition: from,
        capHeight: 2,
        totalHeight: 2,
        moveId: 'pay-1',
        ringsToEliminate: 1,
      };
      const question = {
        gameId: game.id,
        id: 'pay',
        type: 'ring_elimination',
        eliminationContext: 'line',
        playerNumber: 1,
        prompt: 'Pay',
        options: [option],
      };
      act(() => {
        socket.emit('player_choice_required', question);
        jest.advanceTimersByTime(100);
      });
      expect(answered).not.toHaveBeenCalled();
      if (via === 'press') press(from);
      if (via === 'replace') {
        act(() => {
          socket.emit('player_choice_required', {
            ...question,
            options: [option, { ...option, stackPosition: over, moveId: 'pay-2' }],
          });
        });
      }
      act(() => {
        jest.advanceTimersByTime(2000);
      });
      expect(sent).toHaveBeenCalledTimes(1);
      if (via === 'replace') {
        expect(answered).not.toHaveBeenCalled();
        return;
      }
      expect(answered).toHaveBeenCalledTimes(1);
      expect(answered.mock.calls[0][0]).toMatchObject({
        choiceId: 'pay',
        choiceType: 'ring_elimination',
        selectedOption: option,
      });
    } finally {
      jest.useRealTimers();
    }
  });

  it('cancels both the press and timer until the server repairs the payment terms', () => {
    jest.useFakeTimers();
    try {
      const { game, sent, socket } = jumping();
      const answered = jest.fn();
      socket.on('player_choice_response', answered);
      const offer = (cost: number | string, stackPosition: Position = from) =>
        act(() => {
          socket.emit('player_choice_required', {
            gameId: game.id,
            id: 'pay',
            type: 'ring_elimination',
            eliminationContext: 'line',
            playerNumber: 1,
            prompt: 'Pay',
            options: [
              {
                stackPosition,
                capHeight: 2,
                totalHeight: 2,
                moveId: 'pay-1',
                ringsToEliminate: cost,
              },
            ],
          });
        });
      offer(1);
      act(() => {
        jest.advanceTimersByTime(100);
      });
      offer('1');
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(answered).not.toHaveBeenCalled();
      press(from);
      expect(answered).not.toHaveBeenCalled();
      expect(sent).not.toHaveBeenCalled();

      for (const invalid of [
        { x: 8, y: 0 },
        { x: 0, y: 1, z: 0 },
      ]) {
        offer(1, invalid);
        act(() => {
          jest.advanceTimersByTime(1000);
        });
        expect(answered).not.toHaveBeenCalled();
      }

      offer(1);
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(answered).toHaveBeenCalledTimes(1);
      expect(answered.mock.calls[0][0].selectedOption.ringsToEliminate).toBe(1);
    } finally {
      jest.useRealTimers();
    }
  });

  it('waits for distinct payment targets before sending the second stack on a press', () => {
    const { game, socket, sent, snapshot } = open({ currentPhase: 'line_processing' }, []);
    addStack(game.board, from, 1, 2);
    addStack(game.board, elsewhere, 1, 2);
    snapshot();
    const answered = jest.fn();
    socket.on('player_choice_response', answered);
    const offer = (secondId: string) =>
      act(() => {
        socket.emit('player_choice_required', {
          gameId: game.id,
          id: 'pay',
          type: 'ring_elimination',
          eliminationContext: 'line',
          playerNumber: 1,
          prompt: 'Pay',
          options: [from, elsewhere].map((stackPosition, index) => ({
            stackPosition,
            moveId: index === 0 ? 'one' : secondId,
            capHeight: 2,
            totalHeight: 2,
            ringsToEliminate: 1,
          })),
        });
      });
    offer('one');
    press(elsewhere);
    expect(answered).not.toHaveBeenCalled();
    offer('two');
    press(elsewhere);
    expect(answered).toHaveBeenCalledTimes(1);
    expect(answered.mock.calls[0][0].selectedOption).toMatchObject({
      moveId: 'two',
      stackPosition: elsewhere,
    });
    expect(sent).not.toHaveBeenCalled();
  });

  it('answers a decision that the server asks for before it shows the jump', () => {
    const { game, sent, socket } = jumping();
    const answered = jest.fn();
    socket.on('player_choice_response', answered);
    press(landing);
    act(() => {
      socket.emit('player_choice_required', {
        gameId: game.id,
        id: 'pay',
        type: 'ring_elimination',
        eliminationContext: 'line',
        playerNumber: 1,
        prompt: 'Pay',
        options: [{ stackPosition: from, capHeight: 2, totalHeight: 2, moveId: 'pay-1' }],
      });
    });
    press(from);
    expect(answered).toHaveBeenCalledTimes(1);
    press(landing);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('holds and releases the keyboard too', () => {
    const { socket, sent } = jumping();
    fireEvent.focus(screen.getByTestId('board-view'));
    const cell = () =>
      screen
        .getByTestId('board-view')
        .querySelector<HTMLElement>(`button[data-x="${landing.x}"][data-y="${landing.y}"]`);
    act(() => cell()?.focus());
    pressKey('Enter');
    pressKey('Enter');
    pressKey(' ');
    expect(sent).toHaveBeenCalledTimes(1);
    refuse(socket, 'player_move');
    pressKey('Enter');
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('shows the same refusal once, however often it comes', () => {
    const note = jest.spyOn(toast, 'error');
    const { socket } = jumping();
    refuse(socket, 'player_move');
    refuse(socket, 'player_move');
    const ids = note.mock.results.map((shown) => shown.value);
    expect(ids).toHaveLength(2);
    expect(new Set(ids).size).toBe(1);
  });
});
