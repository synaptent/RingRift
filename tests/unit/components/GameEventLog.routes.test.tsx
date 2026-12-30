import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { toEventLogViewModel } from '../../../src/client/adapters/gameViewModels';
import { GameEventLog } from '../../../src/client/components/GameEventLog';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import type { GameState, Move } from '../../../src/shared/types/game';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { addMarker, addStack, createTestGameState, createTestMove } from '../../utils/fixtures';

function log(before: GameState, move: Move, after = before) {
  const viewModel = toEventLogViewModel([createHistoryEntry(before, after, move)], [], null, {
    boardType: before.boardType,
    squareRankFromBottom: true,
    rulesOptions: before.rulesOptions,
  });
  render(<GameEventLog viewModel={viewModel} />);
  return screen.getByRole('log');
}

it.each(['overtaking_capture', 'continue_capture_segment'] as const)(
  'keeps the endpoints when a recorded %s has no jump target',
  (type) => {
    const state = createTestGameState({ boardType: 'square8' });
    const move: Move = {
      ...createTestMove(1, { from: { x: 0, y: 0 }, to: { x: 5, y: 0 } }),
      type,
    };
    expect(log(state, move)).toHaveTextContent('capture from a8 to f8');
  }
);

it('follows the same Hex8 notation for every part of a continuation', () => {
  const state = createTestGameState({ boardType: 'hex8' });
  const move: Move = {
    ...createTestMove(1),
    type: 'continue_capture_segment',
    from: { x: 0, y: -1, z: 1 },
    captureTarget: { x: 0, y: 0, z: 0 },
    to: { x: 0, y: 2, z: -2 },
  };
  expect(log(state, move)).toHaveTextContent('continued capture from d5 over e5 to g5');
});

it.each([
  [-1, 'h8', 1],
  [1, 'b8', 2],
] as const)('names the route that decides who owns g8 (%i)', (direction, via, owner) => {
  const game = createTestGameState({
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
    rulesOptions: { boardEdges: 'joined' },
  });
  game.board.edges = 'joined';
  addStack(game.board, { x: 0, y: 0 }, 1, 2);
  addMarker(game.board, { x: 6, y: 0 }, 2);
  const move = getValidMoves(game).find(
    (m) => m.type === 'move_stack' && m.to.x === 4 && m.to.y === 0 && m.direction?.x === direction
  );
  if (!move) throw new Error('Missing route');
  const after = processTurn(game, move).nextState;
  expect(after.board.markers.get('6,0')?.player).toBe(owner);
  expect(log(game, move, after)).toHaveTextContent('moved from a8 via ' + via + ' to e8');
});

it.each(['top', 'bottom'] as const)('identifies the %s ring left on a chain jump', (leaves) => {
  const game = createTestGameState({
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
    rulesOptions: { leaveRing: 'either' },
  });
  addStack(game.board, { x: 0, y: 3 }, 1);
  addStack(game.board, { x: 0, y: 2 }, 2);
  addStack(game.board, { x: 3, y: 0 }, 2);
  const first = getValidMoves(game).find(
    (m) => m.type === 'overtaking_capture' && m.to.x === 0 && m.to.y === 0
  );
  if (!first) throw new Error('Missing opening jump');
  const next = processTurn(game, first).nextState;
  const move = getValidMoves(next).find(
    (m) =>
      m.type === 'continue_capture_segment' && m.to.x === 5 && m.to.y === 0 && m.leaves === leaves
  );
  if (!move) throw new Error('Missing continuation');
  const after = processTurn(next, move).nextState;
  expect(after.board.stacks.get('0,0')?.controllingPlayer).toBe(leaves === 'top' ? 1 : 2);
  expect(log(next, move, after)).toHaveTextContent('continued capture from a8 over d8 to f8');
  expect(screen.getByRole('log')).toHaveTextContent('left the ' + leaves + ' ring behind');
});

it('keeps axial Hex8 coordinates visible but never labels an endpoint as jumped', () => {
  const state = createTestGameState({ boardType: 'hex8' });
  const to = { x: 0, y: 2 };
  const move: Move = {
    ...createTestMove(1),
    type: 'overtaking_capture',
    from: { x: 0, y: -1 },
    captureTarget: to,
    to,
  };
  expect(log(state, move)).toHaveTextContent('capture from d5 to g5');
});

it('does not infer a joined route from its endpoints alone', () => {
  const state = createTestGameState({
    boardType: 'square8',
    rulesOptions: { boardEdges: 'joined' },
  });
  const move: Move = {
    ...createTestMove(1, { from: { x: 0, y: 0 }, to: { x: 4, y: 0 } }),
    type: 'move_stack',
  };
  expect(log(state, move)).toHaveTextContent('moved from a8 to e8');
});
