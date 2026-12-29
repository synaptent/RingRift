/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, renderHook } from '@testing-library/react';
import { GameProvider, useGame } from '../../../src/client/contexts/GameContext';
import { useGameActions } from '../../../src/client/hooks/useGameActions';
import { usePlacementGesture } from '../../../src/client/hooks/usePlacementGesture';
import { useBackendBoardHandlers } from '../../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../../src/client/hooks/useBackendBoardSelection';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import type { Position } from '../../../src/shared/types/game';
import { addStack, createTestGameState } from '../../utils/fixtures';

const mockOpen = jest.fn();
jest.mock('socket.io-client', () => ({ io: () => mockOpen() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'player-1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({ refreshAccessToken: jest.fn() }));
jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn() }),
}));

function table(
  boardType: 'square8' | 'hex8',
  type: 'place_ring' | 'skip_placement' | 'no_placement_action'
) {
  const state = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'ring_placement',
  });
  const point = (x: number): Position =>
    boardType === 'square8' ? { x, y: 3 } : { x, y: 0, z: -x };
  const from = point(0);
  if (type !== 'place_ring') {
    addStack(state.board, from, 1);
    state.players[0].ringsInHand = type === 'skip_placement' ? 17 : 0;
    if (type === 'no_placement_action')
      addStack(state.board, point(boardType === 'square8' ? 7 : -4), 1, 17);
  }
  const placement = getValidMoves(state).find(
    (m) =>
      m.type === type &&
      (type !== 'place_ring' || (m.to.x === from.x && m.to.y === from.y && m.placementCount === 1))
  );
  if (!placement) throw new Error('Expected legal placement or skip');
  const next = processTurn(state, placement).nextState;
  expect(next.currentPhase).toBe('movement');
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    disconnect: jest.fn(),
    connected: true,
  });
  const sent = jest.fn();
  socket.on('player_move', sent);
  mockOpen.mockReturnValueOnce(socket);
  const { result } = renderHook(
    () => {
      const room = useGame();
      const actions = useGameActions();
      const gesture = usePlacementGesture(actions.submitMove);
      const selection = useBackendBoardSelection(room.gameState, room.validMoves);
      const handlers = useBackendBoardHandlers({
        ...selection,
        gameState: room.gameState,
        validMoves: room.validMoves,
        pendingChoice: room.pendingChoice,
        isPlayer: true,
        isMyTurn: true,
        isConnectionActive: room.connectionStatus === 'connected',
        submitMove: gesture.submit,
        submitMoveById: actions.submitMoveById,
        triggerInvalidMove: jest.fn(),
      });
      return { room, handlers };
    },
    { wrapper: GameProvider }
  );
  const publish = (s: typeof state) => {
    socket.emit('game_state', {
      type: 'game_update',
      data: {
        gameId: state.id,
        gameState: { ...s, board: serializeBoardState(s.board) },
        validMoves: getValidMoves(s),
      },
      timestamp: new Date(0).toISOString(),
    });
  };
  act(() => {
    void result.current.room.connectToGame(state.id);
  });
  act(() => {
    socket.emit('connect');
    publish(state);
  });
  const choose = (x: number) =>
    act(() => {
      const board = result.current.room.gameState?.board;
      if (!board) throw new Error('No active board');
      result.current.handlers.handleCellClick(point(x), board);
    });
  const refuse = () => {
    socket.emit('error', {
      type: 'error',
      event: 'player_move',
      code: 'MOVE_REJECTED',
      message: 'Try again',
    });
  };
  const confirm = () => act(() => publish({ ...next, moveHistory: [placement] }));
  const reconnect = () =>
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
      socket.connected = true;
      socket.emit('connect');
      publish({ ...next, moveHistory: [placement] });
    });
  const moves = () => sent.mock.calls.map(([data]) => data.move.moveType);
  const landings = () =>
    sent.mock.calls
      .filter(([data]) => data.move.moveType === 'move_stack')
      .map(([data]) => JSON.parse(data.move.position).to.x);
  choose(0);
  choose(1);
  expect(moves()).toEqual([type]);
  const refresh = () => act(() => publish(state));
  const ask = () =>
    socket.emit('player_choice_required', {
      gameId: state.id,
      id: 'lines',
      type: 'line_order',
      prompt: 'Choose a line',
      playerNumber: 1,
      options: ['row', 'column'].map((lineId) => ({
        lineId,
        moveId: 'line-' + lineId,
        markerPositions: [1, 2, 3, 4].map((i) =>
          lineId === 'row'
            ? point(i)
            : boardType === 'square8'
              ? { x: 2, y: i }
              : { x: 0, y: i, z: -i }
        ),
      })),
    });
  return { choose, refuse, confirm, reconnect, refresh, moves, landings, socket, ask };
}

describe.each(['square8', 'hex8'] as const)('%s online shortcut', (boardType) => {
  it.each(['skip_placement', 'no_placement_action'] as const)(
    'keeps the first landing when a second %s is suppressed',
    (type) => {
      const game = table(boardType, type);
      game.choose(2);
      expect(game.moves()).toEqual([type]);
      game.confirm();
      expect(game.landings()).toEqual([1]);
    }
  );

  it('keeps an empty-hand landing across an unconfirmed placement refresh', () => {
    const game = table(boardType, 'no_placement_action');
    game.refresh();
    game.confirm();
    expect(game.moves()).toEqual(['no_placement_action', 'move_stack']);
    expect(game.landings()).toEqual([1]);
  });

  it.each(['place_ring', 'skip_placement', 'no_placement_action'] as const)(
    'forgets a rejected %s even if another tab then plays the same action',
    (type) => {
      const game = table(boardType, type);
      act(game.refuse);
      game.confirm();
      expect(game.moves()).toEqual([type]);
    }
  );

  it('forgets the shortcut even when reconnect and the next board render together', () => {
    const game = table(boardType, 'skip_placement');
    game.reconnect();
    expect(game.moves()).toEqual(['skip_placement']);
  });

  it.each(['place_ring', 'skip_placement', 'no_placement_action'] as const)(
    'retires the queued %s landing even if a question and next board arrive together',
    (type) => {
      const game = table(boardType, type);
      act(() => {
        game.ask();
        game.confirm();
      });
      expect(game.moves()).toEqual([type]);
    }
  );

  it('forgets a shortcut refused during an explicit retry', () => {
    const game = table(boardType, 'skip_placement');
    act(game.refuse);
    game.socket.once('player_move', game.refuse);
    game.choose(2);
    game.confirm();
    expect(game.moves()).toEqual(['skip_placement', 'skip_placement']);
  });

  it('keeps a new, deliberate landing after a refused skip', () => {
    const game = table(boardType, 'skip_placement');
    act(game.refuse);
    game.choose(2);
    expect(game.moves()).toEqual(['skip_placement', 'skip_placement']);
    game.confirm();
    expect(game.landings()).toEqual([2]);
  });

  it('keeps an accepted placement through a chat error', () => {
    const game = table(boardType, 'place_ring');
    act(() => {
      game.socket.emit('error', {
        type: 'error',
        event: 'chat_message',
        code: 'INVALID_PAYLOAD',
        message: 'No chat',
      });
    });
    game.confirm();
    expect(game.landings()).toEqual([1]);
  });
});
