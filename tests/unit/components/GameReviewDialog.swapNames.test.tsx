import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import { applySwapSidesIdentitySwap } from '../../../src/shared/engine/swapSidesHelpers';
import type { Move } from '../../../src/shared/types/game';
import { createTestGameState, createTestMove, createTestPlayer } from '../../utils/fixtures';

jest.mock('../../../src/client/services/api', () => ({
  __esModule: true,
  default: { post: jest.fn().mockResolvedValue({}) },
}));

// A short UI fixture. The actor of a swap still occupies the second seat
// when they choose it. Afterwards the opening player plays the second colour.
function recording(swap: boolean) {
  const opening = [
    createTestPlayer(1, { username: 'Alice' }),
    createTestPlayer(2, { username: 'Bob' }),
  ];
  const players = swap ? applySwapSidesIdentitySwap(opening) : opening;
  const game = createTestGameState({ players, gameStatus: 'completed', winner: 1 });
  const moves: Move[] = [
    { ...createTestMove(1, { moveNumber: 1 }), type: 'place_ring' },
    {
      ...createTestMove(1, { moveNumber: 2, from: { x: 3, y: 3 }, to: { x: 4, y: 3 } }),
      type: 'move_stack',
    },
  ];
  if (swap) moves.push({ ...createTestMove(2, { moveNumber: 3 }), type: 'swap_sides' });
  moves.push({ ...createTestMove(2, { moveNumber: moves.length + 1 }), type: 'place_ring' });
  return { players, game, load: async () => ({ moves, boardAt: () => game.board }) };
}

async function fromResult(swap: boolean) {
  const { players, game, load } = recording(swap);
  render(
    <VictoryModal
      isOpen
      gameState={game}
      players={players}
      gameResult={{
        winner: 1,
        reason: 'ring_elimination',
        finalScore: {
          ringsEliminated: { 1: 18, 2: 0 },
          ringsRemaining: { 1: 18, 2: 0 },
          territorySpaces: { 1: 0, 2: 0 },
        },
      }}
      onClose={jest.fn()}
      onReturnToLobby={jest.fn()}
      onReview={load}
    />
  );
  fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
  await screen.findByLabelText('Move scrubber');
}

function goTo(step: number) {
  fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: String(step) } });
  return screen.getByTestId('review-step');
}

it.each([
  [1, 'Alice placed a ring'],
  [2, 'Alice moved a stack'],
  [3, 'Bob swapped colours.'],
] as const)('attributes step %i to the person playing at that step', async (step, text) => {
  await fromResult(true);
  expect(goTo(4)).toHaveTextContent('Alice placed a ring');
  expect(goTo(step)).toHaveTextContent(text);
  expect(goTo(4)).toHaveTextContent('Alice placed a ring');
});

it('keeps the original names without a swap', async () => {
  await fromResult(false);
  expect(goTo(1)).toHaveTextContent('Alice placed a ring');
  expect(goTo(3)).toHaveTextContent('Bob placed a ring');
});

it('keeps seat numbers in an anonymous review', async () => {
  render(<GameReviewDialog load={recording(true).load} onBack={jest.fn()} offline />);
  await screen.findByLabelText('Move scrubber');
  expect(goTo(1)).toHaveTextContent('Player 1 placed a ring');
  expect(goTo(3)).toHaveTextContent('Player 2 swapped colours.');
  expect(goTo(4)).toHaveTextContent('Player 2 placed a ring');
});
