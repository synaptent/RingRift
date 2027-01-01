/** @jest-environment jsdom */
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
import { getMovementDirectionsForBoardType } from '../../../src/shared/engine/core';
import type { GameState, Move } from '../../../src/shared/types/game';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { addCollapsedSpace, addStack, createTestGameState } from '../../utils/fixtures';
import { setUpSoleJump } from '../../helpers/soleJump';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

const advance = (ms: number) =>
  act(() => {
    jest.advanceTimersByTime(ms);
  });
const tick = () => advance(500);
const retry = () => screen.queryByRole('button', { name: 'Retry pass' });
const press = () => fireEvent.click(screen.getByRole('button', { name: 'Retry pass' }));

function open(boardType: 'square8' | 'hex8', initial?: GameState) {
  const game =
    initial ??
    createTestGameState({
      boardType,
      currentPlayer: 1,
      currentPhase: 'line_processing',
    });
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: game.players[0] } as unknown as ReturnType<typeof useAuth>);
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  const sent = jest.fn();
  socket.on('player_move', sent);
  const { container } = render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={game.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    socket.emit('connect');
  });
  const publish = (
    player = 1,
    id = 'pass',
    moveHistory: Move[] = [],
    currentPhase = game.currentPhase,
    moves?: Move[]
  ) =>
    act(() => {
      const pass = { id, type: 'no_line_action', player, to: { x: 0, y: 0 } } as Move;
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: game.id,
          gameState: {
            ...game,
            currentPlayer: player,
            currentPhase,
            moveHistory,
            board: serializeBoardState(game.board),
          },
          validMoves: moves ?? [pass],
        },
        timestamp: new Date(0).toISOString(),
      });
    });
  const refuse = (event = 'player_move') =>
    act(() => {
      socket.emit('error', { type: 'error', code: 'MOVE_REJECTED', event, message: 'Try again' });
    });
  const ask = () =>
    act(() => {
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
        timeoutMs: 30_000,
      });
    });
  if (initial) publish(1, 'initial', [], initial.currentPhase, getValidMoves(initial));
  else publish();
  return { socket, sent, publish, refuse, ask, container };
}

beforeEach(() => {
  jest.useFakeTimers();
  jest.mocked(io).mockReset();
});
afterEach(() => {
  jest.useRealTimers();
});

describe.each(['square8', 'hex8'] as const)('%s automatic pass', (boardType) => {
  it.each(['timer', 'press'])('sends the only initial jump once by %s', (via) => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    const jump = setUpSoleJump(state);
    const moves = getValidMoves(state);
    expect(moves).toMatchObject([{ type: 'overtaking_capture', ...jump }]);
    const { sent, container, publish, refuse } = open(boardType, state);
    expect(screen.getByText('Only one jump')).toBeVisible();
    advance(149);
    expect(sent).not.toHaveBeenCalled();
    if (via === 'press') {
      fireEvent.click(container.querySelector<HTMLElement>('[data-x="2"][data-y="0"]')!);
      expect(sent).toHaveBeenCalledTimes(1);
    }
    tick();
    publish(1, 'refresh', [], 'movement', [{ ...moves[0], id: 'refreshed' }]);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent.mock.calls[0][0].move).toEqual({
      moveType: 'overtaking_capture',
      moveNumber: 1,
      position: JSON.stringify(jump),
    });
    refuse();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Retry move' }));
    expect(sent.mock.calls[1]).toEqual(sent.mock.calls[0]);
  });

  it('does not start a jump on a wrong target, filtered offer or optional capture', () => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    setUpSoleJump(state);
    const [jump] = getValidMoves(state);
    const { sent, publish } = open(boardType, state);
    publish(1, 'optional', [], 'capture', [jump]);
    tick();
    publish(1, 'wrong', [], 'movement', [{ ...jump, captureTarget: jump.to }]);
    tick();
    state.rulesOptions = { ...state.rulesOptions, leaveRing: 'either' };
    expect(getValidMoves(state)).toHaveLength(2);
    publish(1, 'ring', [], 'movement', [jump]);
    tick();
    delete state.rulesOptions.leaveRing;
    state.board.collapsedSpaces.clear();
    expect(getValidMoves(state).some((m) => m.type === 'move_stack')).toBe(true);
    publish(1, 'filtered', [], 'movement', [jump]);
    tick();
    expect(sent).not.toHaveBeenCalled();
  });

  function singleJump() {
    const state = createTestGameState({
      boardType,
      currentPlayer: 1,
      currentPhase: 'chain_capture',
    });
    const at = (x: number) => (boardType === 'square8' ? { x: x + 5, y: 0 } : { x, y: 0, z: -x });
    const from = at(0);
    const captureTarget = at(1);
    const to = at(2);
    state.chainCapturePosition = from;
    addStack(state.board, from, 1, 2);
    addStack(state.board, captureTarget, 2);
    if (boardType === 'hex8') addCollapsedSpace(state.board, at(3), 2);
    const moves = getValidMoves(state);
    expect(moves).toMatchObject([{ type: 'continue_capture_segment', from, to, captureTarget }]);
    return {
      state,
      move: moves[0],
      captureTarget,
      position: JSON.stringify({ from, to, captureTarget }),
    };
  }

  it.each(['timer', 'press'] as const)(
    'does not replace automatic jump or retry instructions after a missed tap (%s)',
    (via) => {
      const { state, move, captureTarget } = singleJump();
      const { sent, container, refuse } = open(boardType, state);
      const pressCell = ({ x, y }: { x: number; y: number }) => {
        const cell = container.querySelector<HTMLElement>(`[data-x="${x}"][data-y="${y}"]`);
        if (!cell) throw new Error(`No board cell at ${x},${y}`);
        fireEvent.click(cell);
      };
      const guide = screen.getByTestId('turn-guide');
      pressCell(captureTarget);
      expect(sent).not.toHaveBeenCalled();
      if (via === 'press') pressCell(move.to);
      tick();
      expect(sent).toHaveBeenCalledTimes(1);
      pressCell(captureTarget);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(guide).toHaveTextContent('The chain continues automatically.');
      refuse();
      expect(guide).toHaveTextContent('The jump was not confirmed. Try again.');
      fireEvent.click(screen.getByRole('button', { name: 'Retry move' }));
      tick();
      expect(sent).toHaveBeenCalledTimes(2);
      expect(sent.mock.calls[1]).toEqual(sent.mock.calls[0]);
    }
  );

  it.each(['timer', 'press'])('sends a mandatory jump once by %s, including the target', (via) => {
    const { state, move, position } = singleJump();
    const { sent, container, publish, refuse } = open(boardType, state);
    expect(screen.getByText('Only one jump')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Why is this forced?' })).toBeVisible();
    advance(149);
    expect(sent).not.toHaveBeenCalled();
    if (via === 'press') {
      fireEvent.click(container.querySelector<HTMLElement>(`[data-x="${move.to.x}"][data-y="0"]`)!);
      expect(sent).toHaveBeenCalledTimes(1);
    }
    tick();
    publish(1, 'refresh', [], 'chain_capture', [{ ...move, id: 'new' }]);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent.mock.calls[0][0].move).toEqual({
      moveType: 'continue_capture_segment',
      moveNumber: 1,
      position,
    });
    refuse();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Retry move' }));
    expect(sent.mock.calls[1]).toEqual(sent.mock.calls[0]);
  });

  it('never trusts a lone jump offer with a wrong target or a hidden ring choice', () => {
    const { state, move } = singleJump();
    const { sent, publish } = open(boardType, state);
    publish(1, 'wrong', [], 'chain_capture', [{ ...move, captureTarget: move.to }]);
    tick();
    state.rulesOptions = { ...state.rulesOptions, leaveRing: 'either' };
    expect(getValidMoves(state).length).toBeGreaterThan(1);
    publish(1, 'filtered', [], 'chain_capture', [move]);
    tick();
    expect(sent).not.toHaveBeenCalled();
  });

  function singleLanding() {
    const state = createTestGameState({ boardType, currentPlayer: 1, currentPhase: 'movement' });
    const east = (x: number) => (boardType === 'square8' ? { x, y: 0 } : { x, y: 0, z: -x });
    addStack(state.board, east(0), 1);
    for (const dir of getMovementDirectionsForBoardType(boardType)) {
      if (dir.x === 1 && dir.y === 0) continue;
      if (boardType === 'square8' && (dir.x < 0 || dir.y < 0)) continue;
      addCollapsedSpace(state.board, dir, 2);
    }
    addCollapsedSpace(state.board, east(2), 2);
    const moves = getValidMoves(state);
    const from = east(0);
    const to = east(1);
    expect(moves).toMatchObject([{ type: 'move_stack', from, to }]);
    return { state, move: moves[0], position: JSON.stringify({ from, to }) };
  }

  it.each(['timer', 'press'])('sends the same single landing once by %s', (via) => {
    const { state, move, position } = singleLanding();
    const { sent, container, publish, refuse } = open(boardType, state);
    expect(screen.getByText('Only one legal move')).toBeInTheDocument();
    advance(149);
    expect(sent).not.toHaveBeenCalled();
    if (via === 'press') {
      fireEvent.click(container.querySelector<HTMLElement>('[data-x="1"][data-y="0"]')!);
      expect(sent).toHaveBeenCalledTimes(1);
    }
    tick();
    publish(1, 'refresh', [], 'movement', [{ ...move, id: 'changed' }]);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent.mock.calls[0][0].move).toEqual({ moveType: 'move_stack', moveNumber: 1, position });
    refuse();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Retry move' }));
    expect(sent).toHaveBeenCalledTimes(2);
    expect(sent.mock.calls[1]).toEqual(sent.mock.calls[0]);
  });

  it('does not play through a decision or follow a stale or partial movement offer', () => {
    const { state, move } = singleLanding();
    const { sent, ask, socket, publish } = open(boardType, state);
    ask();
    tick();
    expect(sent).not.toHaveBeenCalled();
    act(() => {
      socket.emit('player_choice_canceled', 'lines');
    });
    publish(1, 'stale', [], 'movement', [{ ...move, moveNumber: 2 }]);
    tick();
    publish(1, 'wrong', [], 'movement', [{ ...move, to: move.from! }]);
    tick();
    state.board.collapsedSpaces.clear();
    expect(getValidMoves(state).length).toBeGreaterThan(1);
    publish(1, 'filtered', [], 'movement', [move]);
    tick();
    expect(sent).not.toHaveBeenCalled();
  });

  function quickLanding() {
    const game = createTestGameState({
      boardType,
      currentPlayer: 1,
      currentPhase: 'ring_placement',
    });
    const point = (x: number) => (boardType === 'square8' ? { x, y: 3 } : { x, y: 0, z: -x });
    game.players[0].ringsInHand = 0;
    addStack(game.board, point(0), 1);
    addStack(game.board, point(boardType === 'square8' ? 7 : -4), 1, 17);
    const [pass] = getValidMoves(game);
    expect(pass.type).toBe('no_placement_action');
    const { sent, container, refuse, publish } = open(boardType, game);
    const click = (x: number) => {
      const cell = container.querySelector<HTMLElement>(
        '[data-x="' + x + '"][data-y="' + point(x).y + '"]'
      );
      if (!cell) throw new Error('Missing landing cell');
      fireEvent.click(cell);
    };
    click(0);
    click(1);
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent.mock.calls[0][0].move.moveType).toBe('no_placement_action');
    const confirm = () => {
      const state = processTurn(game, pass).nextState;
      expect(state.currentPhase).toBe('movement');
      publish(1, 'confirmed', [pass], state.currentPhase, getValidMoves(state));
    };
    return { sent, refuse, confirm, click };
  }

  it('waits for a quick empty-hand shortcut without offering an early retry', () => {
    const { sent, confirm } = quickLanding();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeNull();
    confirm();
    expect(sent.mock.calls.map(([payload]) => payload.move.moveType)).toEqual([
      'no_placement_action',
      'move_stack',
    ]);
  });

  it('drops a timed-out landing and waits for a deliberate new one', () => {
    const { sent, click, confirm } = quickLanding();
    advance(9_999);
    expect(retry()).toBeNull();
    advance(1);
    expect(retry()).toBeEnabled();
    expect(sent).toHaveBeenCalledTimes(1);
    click(2);
    expect(retry()).toBeNull();
    tick();
    expect(sent).toHaveBeenCalledTimes(2);
    confirm();
    expect(sent).toHaveBeenCalledTimes(3);
    expect(JSON.parse(sent.mock.calls[2][0].move.position).to.x).toBe(2);
  });

  it('never silently repeats an empty-hand pass refused before the timer', () => {
    const { sent, refuse, confirm } = quickLanding();
    refuse();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeEnabled();
    press();
    confirm();
    expect(sent.mock.calls.map(([payload]) => payload.move.moveType)).toEqual([
      'no_placement_action',
      'no_placement_action',
    ]);
  });

  it('offers an explicit retry when the server refused the only move', () => {
    const { sent, publish, refuse } = open(boardType);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    refuse('chat_message');
    expect(retry()).toBeNull();
    refuse();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeEnabled();
    expect(screen.queryByText('Play continues automatically.')).toBeNull();
    press();
    expect(sent).toHaveBeenCalledTimes(2);
    expect(sent.mock.calls[1]).toEqual(sent.mock.calls[0]);
    expect(retry()).toBeNull();
    refuse();
    expect(retry()).toBeEnabled();
    publish(2);
    tick();
    expect(retry()).toBeNull();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('recovers a pass that never left without silently trying it again', () => {
    const { sent, socket } = open(boardType);
    socket.connected = false;
    tick();
    expect(sent).not.toHaveBeenCalled();
    socket.connected = true;
    tick();
    expect(sent).not.toHaveBeenCalled();
    expect(retry()).toBeEnabled();
    press();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeNull();
  });

  it('waits for a fresh board and a press after an interrupted pass', () => {
    const { socket, sent, publish } = open(boardType);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
    });
    expect(retry()).toBeNull();
    act(() => {
      socket.connected = true;
      socket.emit('connect');
    });
    expect(retry()).toBeNull();
    publish();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeEnabled();
    press();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it.each([false, true])('requires a press after ten silent seconds (refresh %s)', (refresh) => {
    const { sent, publish } = open(boardType);
    advance(150);
    expect(sent).toHaveBeenCalledTimes(1);
    advance(5_000);
    if (refresh) publish(1, 'replacement');
    advance(4_999);
    expect(retry()).toBeNull();
    advance(1);
    expect(retry()).toBeEnabled();
    advance(30_000);
    expect(sent).toHaveBeenCalledTimes(1);
    press();
    expect(sent).toHaveBeenCalledTimes(2);
    expect(retry()).toBeNull();
    advance(10_000);
    expect(retry()).toBeEnabled();
    publish(2);
    expect(retry()).toBeNull();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it('does not expire a later pass at the previous deadline', () => {
    const { sent, publish } = open(boardType);
    advance(8_000);
    publish(1, 'next', [{ type: 'no_line_action', player: 1 } as Move]);
    advance(3_000);
    expect(sent).toHaveBeenCalledTimes(2);
    expect(retry()).toBeNull();
    advance(10_000);
    expect(retry()).toBeEnabled();
    expect(sent).toHaveBeenCalledTimes(2);
  });

  it.each(['timer', 'retry'] as const)(
    'recovers a %s overtaken by a same-position refresh',
    (source) => {
      const { sent, publish, refuse } = open(boardType);
      const previous = source === 'retry' ? 1 : 0;
      if (previous) {
        tick();
        refuse();
      }
      act(() => {
        publish(1, 'replacement');
        if (source === 'retry') press();
        else jest.advanceTimersByTime(150);
      });
      advance(15_000);
      expect(sent).toHaveBeenCalledTimes(previous);
      expect(retry()).toBeEnabled();
      press();
      tick();
      expect(sent).toHaveBeenCalledTimes(previous + 1);
      expect(retry()).toBeNull();
    }
  );

  it('does not offer an overtaken pass after the turn advances', () => {
    const { sent, publish } = open(boardType);
    act(() => {
      publish(2);
      jest.advanceTimersByTime(150);
    });
    advance(15_000);
    expect(sent).not.toHaveBeenCalled();
    expect(retry()).toBeNull();
    publish(1, 'next', [{ type: 'no_line_action', player: 1 } as Move]);
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeNull();
  });

  it('does not send through a question arriving as the timer fires', () => {
    const { sent, socket, ask } = open(boardType);
    act(() => {
      ask();
      jest.advanceTimersByTime(150);
    });
    expect(sent).not.toHaveBeenCalled();
    expect(retry()).toBeNull();
    act(() => {
      socket.emit('player_choice_canceled', 'lines');
    });
    tick();
    expect(sent).not.toHaveBeenCalled();
    expect(retry()).toBeEnabled();
    press();
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it.each(['movement', 'territory_processing'] as const)(
    'allows a retry after a stale %s phase hid the same pass',
    (phase) => {
      const { sent, publish } = open(boardType);
      tick();
      publish(1, 'stale', [], phase);
      tick();
      expect(retry()).toBeNull();
      publish();
      advance(15_000);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(retry()).toBeEnabled();
      press();
      expect(sent).toHaveBeenCalledTimes(2);
    }
  );

  it('waits for a server question to close before counting the timeout', () => {
    const { socket, sent, ask } = open(boardType);
    tick();
    ask();
    advance(12_000);
    act(() => {
      socket.emit('player_choice_canceled', 'lines');
    });
    expect(retry()).toBeNull();
    advance(10_000);
    expect(retry()).toBeEnabled();
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('keeps waiting for an unacknowledged pass', () => {
    const { sent, publish } = open(boardType);
    tick();
    publish();
    tick();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(retry()).toBeNull();
  });
});

async function retryOffline(
  button: HTMLElement,
  { socket, sent }: ReturnType<typeof open>,
  move: Move['type']
) {
  const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
  socket.connected = false;
  button.focus();
  await user.keyboard('{Enter>}');
  expect(sent).not.toHaveBeenCalled();
  expect(button).toHaveFocus();

  socket.connected = true;
  expect(fireEvent.keyDown(button, { key: 'Enter', repeat: true })).toBe(false);
  await user.keyboard('{/Enter}');
  expect(sent).not.toHaveBeenCalled();
  await user.keyboard('{Enter}');
  expect(sent).toHaveBeenCalledTimes(1);
  expect(sent.mock.calls[0][0].move.moveType).toBe(move);
}

it('requires a fresh Enter after an offline pass retry', async () => {
  const game = open('hex8');
  game.socket.connected = false;
  tick(); // The automatic pass fails first, leaving Retry pass available.
  await retryOffline(screen.getByRole('button', { name: 'Retry pass' }), game, 'no_line_action');
});

function optionalMoves(skip: Move['type'], action: Move['type']) {
  return [
    { id: 'leave', type: skip, player: 1, to: { x: 0, y: 0 } },
    {
      id: 'play',
      type: action,
      player: 1,
      from: { x: 2, y: 2 },
      to: { x: 2, y: 5 },
      captureTarget: { x: 2, y: 3 },
    },
  ] as Move[];
}

describe('optional passes during an online decision', () => {
  const optionalSteps = [
    ['capture', 'capture', 'skip_capture', 'overtaking_capture'],
    ['recovery', 'movement', 'skip_recovery', 'recovery_slide'],
    ['territory', 'territory_processing', 'skip_territory_processing', 'choose_territory_option'],
  ] as const;

  it.each(optionalSteps)(
    'requires a fresh Enter after an offline %s decline',
    async (step, phase, skip, action) => {
      const game = open('square8');
      game.publish(1, 'optional', [], phase, optionalMoves(skip, action));
      await retryOffline(screen.getByTestId('backend-skip-' + step + '-button'), game, skip);
    }
  );

  it.each(optionalSteps)(
    'retires the %s button as soon as a server prompt arrives',
    (step, phase, skip, action) => {
      const { sent, publish, socket, ask } = open('square8');
      const button = () => screen.queryByTestId('backend-skip-' + step + '-button');
      publish(1, 'optional', [], phase, optionalMoves(skip, action));
      tick();
      expect(sent).not.toHaveBeenCalled();
      const prior = button();
      if (!prior) throw new Error('Missing ' + step + ' button');
      expect(prior).toBeEnabled();
      act(() => {
        ask();
        fireEvent.click(prior);
      });
      expect(sent).not.toHaveBeenCalled();
      expect(button()).toBeNull();
      act(() => {
        socket.emit('player_choice_canceled', 'lines');
      });
      const restored = button();
      if (!restored) throw new Error('Missing ' + step + ' after cancellation');
      fireEvent.click(restored);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(sent.mock.calls[0][0].move.moveType).toBe(skip);
    }
  );
});
