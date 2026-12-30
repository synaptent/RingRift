import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { type Move, type GameState } from '../../../src/shared/types/game';
import { addMarker, addStack, createTestGameState } from '../../utils/fixtures';

function start() {
  const game = createTestGameState({
    boardType: 'square8',
    currentPhase: 'movement',
    currentPlayer: 1,
    rulesOptions: { boardEdges: 'joined' },
  });
  game.board.edges = 'joined';
  addStack(game.board, { x: 0, y: 0 }, 1, 2);
  addMarker(game.board, { x: 6, y: 0 }, 2);
  return game;
}

async function review(game: GameState, move: Move, after = game) {
  render(
    <GameReviewDialog
      load={async () => ({
        moves: [move],
        boardAt: (step) => (step ? after : game).board,
        stateAt: (step) => (step ? after : game),
      })}
      offline
      onBack={jest.fn()}
    />
  );
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  return screen.getByTestId('review-step');
}

it.each([
  [-1, 'h8', 1],
  [1, 'b8', 2],
] as const)(
  'shows the actual route from a8 to e8 in direction %i',
  async (direction, via, owner) => {
    const game = start();
    const both = getValidMoves(game).filter(
      (m) => m.type === 'move_stack' && m.to.x === 4 && m.to.y === 0
    );
    expect(both).toHaveLength(2);
    const step = both.find((m) => m.direction?.x === direction);
    if (!step) throw new Error('Missing route');
    const after = processTurn(game, step).nextState;
    expect(after.board.markers.get('6,0')?.player).toBe(owner);
    expect(await review(game, step, after)).toHaveTextContent(
      'moved a stack from a8 via ' + via + ' to e8.'
    );
    const route = screen.getByLabelText(/Move passed through here/);
    expect(route).toHaveAccessibleName(new RegExp('^Cell ' + via + '\\.'));
    expect(route).toHaveAttribute('data-decision-highlight', 'secondary');
    fireEvent.click(screen.getByLabelText('Jump to start'));
    expect(screen.queryByLabelText(/Move passed through here/)).toBeNull();
  }
);

it('does not infer the shorter route when the direction is absent', async () => {
  const game = start();
  const step = getValidMoves(game).find(
    (m) => m.type === 'move_stack' && m.to.x === 6 && m.to.y === 0
  );
  if (!step) throw new Error('Missing move');
  const { direction: _absent, ...older } = step;
  expect(await review(game, older)).toHaveTextContent('moved a stack from a8 to g8.');
  expect(screen.queryByLabelText(/Move passed through here/)).toBeNull();
});

it.each(['ordinary board', 'unrelated direction', 'one step'] as const)(
  'omits intermediate squares for %s',
  async (reason) => {
    const game = start();
    const x = reason === 'one step' ? 7 : 4;
    if (reason === 'one step') addStack(game.board, { x: 0, y: 0 }, 1, 1);
    const step = getValidMoves(game).find(
      (m) => m.type === 'move_stack' && m.to.x === x && m.to.y === 0 && m.direction?.x === -1
    );
    if (!step) throw new Error('Missing move');
    if (reason === 'ordinary board') {
      delete game.board.edges;
      game.rulesOptions = {};
    }
    const recorded =
      reason === 'unrelated direction' ? { ...step, direction: { x: 0, y: 1 } } : step;
    expect(await review(game, recorded)).not.toHaveTextContent('via');
    expect(screen.queryByLabelText(/Move passed through here/)).toBeNull();
  }
);
