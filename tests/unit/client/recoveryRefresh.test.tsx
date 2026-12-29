/** @jest-environment jsdom */

import { EventEmitter } from 'events';
import { act, renderHook } from '@testing-library/react';
import { GameProvider, useGame } from '../../../src/client/contexts/GameContext';
import { useRecoveryChoice } from '../../../src/client/hooks/useRecoveryChoice';
import { useGameActions } from '../../../src/client/hooks/useGameActions';
import { usePlacementGesture } from '../../../src/client/hooks/usePlacementGesture';
import { useBackendBoardHandlers } from '../../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../../src/client/hooks/useBackendBoardSelection';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { positionToString, type Move, type Position } from '../../../src/shared/types/game';
import { addMarker, addStack, createTestGameState } from '../../utils/fixtures';

const mockOpen = jest.fn();
jest.mock('socket.io-client', () => ({ io: () => mockOpen() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'player-1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({ refreshAccessToken: jest.fn() }));
jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn() }),
}));

function table(boardType: 'square8' | 'hex8', longLine = false) {
  const state = createTestGameState({ boardType, currentPlayer: 1, currentPhase: 'movement' });
  const point = (x: number): Position =>
    boardType === 'square8' ? { x, y: 3 } : { x, y: 0, z: -x };
  state.players[0].ringsInHand = 0;
  addMarker(state.board, point(0), 1);
  for (const x of [3, 4]) {
    const position = point(x);
    state.board.stacks.set(positionToString(position), {
      position,
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
      rings: [2, 1],
    });
  }
  if (longLine) {
    for (const d of [-2, -1, 1, 2]) {
      const position = boardType === 'square8' ? { x: 1, y: 3 + d } : { x: 1, y: d, z: -1 - d };
      addMarker(state.board, position, 1);
    }
  }
  const moves = getValidMoves(state);
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    disconnect: jest.fn(),
    connected: true,
  });
  const sent = jest.fn();
  socket.on('player_move_by_id', sent);
  socket.on('player_move', sent);
  mockOpen.mockReturnValueOnce(socket);
  const { result } = renderHook(
    () => {
      const room = useGame();
      const actions = useGameActions();
      const gesture = usePlacementGesture(actions.submitMove);
      const selection = useBackendBoardSelection(room.gameState, room.validMoves);
      const dialogs = useRecoveryChoice(room.boardSession, room.gameState?.moveHistory.length);
      const handlers = useBackendBoardHandlers({
        ...selection,
        gameState: room.gameState,
        validMoves: room.validMoves,
        isPlayer: true,
        isMyTurn: true,
        isConnectionActive: room.connectionStatus === 'connected',
        submitMove: gesture.submit,
        submitMoveById: actions.submitMoveById,
        triggerInvalidMove: jest.fn(),
        requestRecoveryChoice: dialogs.requestRecoveryChoice,
      });
      return { room, handlers, dialogs };
    },
    { wrapper: GameProvider }
  );
  const publish = (choices: Move[], snapshot = state) =>
    act(() => {
      socket.emit('game_state', {
        type: 'game_update',
        data: {
          gameId: state.id,
          gameState: { ...snapshot, board: serializeBoardState(snapshot.board) },
          validMoves: choices,
        },
        timestamp: new Date(0).toISOString(),
      });
    });
  act(() => {
    void result.current.room.connectToGame(state.id);
  });
  act(() => {
    socket.emit('connect');
  });
  publish(moves);
  const tap = (x: number) =>
    act(() => {
      const board = result.current.room.gameState?.board;
      if (!board) throw new Error('Missing board');
      result.current.handlers.handleCellClick(point(x), board);
    });
  tap(0);
  tap(1);
  const options = result.current.dialogs.recoveryChoices;
  expect(options).toHaveLength(longLine ? 4 : 2);
  const paid = options.filter((m) => m.recoveryOption !== 2)[1];
  const choose = (choice = paid) =>
    act(async () => {
      result.current.dialogs.resolveRecoveryChoice(choice);
    });
  return { choose, paid, publish, sent, state, moves, point, socket, result };
}

describe.each(['square8', 'hex8'] as const)('%s recovery payment', (boardType) => {
  it('sends the selected stack once without a refresh', async () => {
    const { choose, sent, paid, state } = table(boardType);
    await choose();
    expect(sent.mock.calls).toEqual([[{ gameId: state.id, moveId: paid.id }]]);
  });
  it.each(['unchanged', 'reissued'])(
    'keeps the chosen payment after a board update (%s IDs)',
    async (version) => {
      const { choose, sent, paid, state, moves, publish } = table(boardType);
      const currentId = version === 'unchanged' ? paid.id : 'new-payment';
      publish(moves.map((m) => (m.id === paid.id ? { ...m, id: currentId } : m)).reverse());
      await choose();
      expect(sent.mock.calls).toEqual([[{ gameId: state.id, moveId: currentId }]]);
    }
  );
  it('uses the chosen free segment when its old ID is given to the other segment', async () => {
    const { choose, sent, state, moves, publish, result } = table(boardType, true);
    const free = result.current.dialogs.recoveryChoices.filter((m) => m.recoveryOption === 2);
    expect(free).toHaveLength(2);
    const [first, second] = free;
    publish(
      moves.map((move) => {
        if (move.id === first.id) return { ...move, id: second.id };
        if (move.id === second.id && move.collapsePositions)
          return {
            ...move,
            id: first.id,
            collapsePositions: move.collapsePositions.slice().reverse(),
          };
        return move;
      })
    );
    await choose(second);
    expect(sent.mock.calls).toEqual([[{ gameId: state.id, moveId: first.id }]]);
  });

  it('closes the old dialog when a correction changes the position at the same move number', async () => {
    const { state, point, moves, publish, result, sent, choose } = table(boardType);
    addStack(state.board, point(2), 2);
    publish(moves);
    expect(result.current.dialogs.recoveryChoices).toEqual([]);
    await choose();
    expect(sent).not.toHaveBeenCalled();
  });

  it('retires the dialog when disconnect and rejoin render together', async () => {
    const { socket, publish, moves, result, sent, choose } = table(boardType);
    act(() => {
      socket.connected = false;
      socket.emit('disconnect', 'transport close');
      socket.io.emit('reconnect_attempt', 1);
      socket.connected = true;
      socket.emit('connect');
      publish(moves);
    });
    expect(result.current.room.connectionStatus).toBe('connected');
    expect(result.current.dialogs.recoveryChoices).toEqual([]);
    await choose();
    expect(sent).not.toHaveBeenCalled();
  });

  it.each([
    'removed payment',
    'changed payment',
    'changed stack',
    'new occupant',
    'duplicate id',
    'duplicate choice',
    'changed line',
    'changed mode',
    'missing id',
    'changed buried ring',
    'changed cost',
  ])('refuses stale recovery after refresh (%s)', async (change) => {
    const { choose, sent, paid, state, moves, publish, point } = table(boardType);
    let options = moves;
    if (change === 'removed payment') options = moves.filter((m) => m.id !== paid.id);
    if (change === 'changed payment')
      options = moves.map((m) => (m.id === paid.id ? { ...m, extractionStacks: ['9,9'] } : m));
    if (change === 'changed stack') addStack(state.board, point(2), 2);
    if (change === 'new occupant') state.players[0] = { ...state.players[0], id: 'substitute' };
    if (change === 'duplicate id') options = [...moves, { ...paid, extractionStacks: ['1,1'] }];
    if (change === 'duplicate choice') options = [...moves, { ...paid, id: 'copy' }];
    if (change === 'changed line')
      options = moves.map((m) => (m.id === paid.id ? { ...m, collapsePositions: [point(1)] } : m));
    if (change === 'changed mode')
      options = moves.map((m) => (m.id === paid.id ? { ...m, recoveryMode: 'stack_strike' } : m));
    if (change === 'changed cost')
      options = moves.map((m) => (m.id === paid.id ? { ...m, recoveryOption: 2 } : m));
    if (change === 'missing id')
      options = moves.map((m) => (m.id === paid.id ? { ...m, id: '' } : m));
    if (change === 'changed buried ring') {
      const stack = state.board.stacks.get(positionToString(point(4)));
      if (!stack) throw new Error('No payment stack');
      stack.rings[1] = 2;
    }
    publish(options);
    await choose();
    expect(sent).not.toHaveBeenCalled();
  });
});
