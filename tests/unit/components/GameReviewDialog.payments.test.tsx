import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { toEventLogViewModel } from '../../../src/client/adapters/gameViewModels';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import type { GameState, Move } from '../../../src/shared/types/game';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import hosted from '../../fixtures/hosted-recovery-712.json';
import { createTestBoard, createTestMove } from '../../utils/fixtures';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

function seek(step: number) {
  fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: String(step) } });
  return screen.getByTestId('review-step');
}

it('explains the recorded cap and marker sacrifice when seeking through the swapped game', async () => {
  // Resolve the synthetic game once. Use the same actions for the log
  // and the review, including the four-ring cap and the later strike.
  const states: GameState[] = [];
  const final = reconstructStateAtMoveWithOptions(
    hosted as unknown as GameRecord,
    hosted.totalMoves,
    {
      skipAutoLineProcessing: true,
      skipSingleTerritoryAutoProcess: true,
      onBeforeMove(state, step) {
        states[step] = state;
      },
    }
  );
  states.push(final);
  expect(states[152].board.markers.has('0,6')).toBe(true);
  expect(states[153].board.markers.has('0,6')).toBe(false);
  expect(states[153].board.markers.has('0,7')).toBe(false);
  const review = {
    moves: final.moveHistory,
    boardAt: (step: number) => states[step]?.board ?? null,
  };
  const history = review.moves.map((move, i) => createHistoryEntry(states[i], states[i + 1], move));
  const log = toEventLogViewModel(history, [], null, {
    boardType: 'square8',
    squareRankFromBottom: true,
  });
  render(
    <GameReviewDialog
      load={async () => review}
      nameOf={(seat) => (seat === 2 ? 'Ada' : 'Bo')}
      onBack={jest.fn()}
      offline
    />
  );
  await screen.findByLabelText('Move scrubber');
  const steps = [
    [
      153,
      'sacrificed the marker on a2 to strike the stack on a1 and gave up 1 buried ring from d8',
    ],
    [131, 'was blocked and had to remove 4 rings from b7'],
    [137, 'slid a marker from d6 to c6 for recovery and gave up 1 buried ring from a1'],
    [145, 'slid a marker from b6 to c5 for recovery and gave up 1 buried ring from b7'],
  ] as const;
  for (const [step, action] of steps) {
    const caption = seek(step);
    expect(caption).toHaveTextContent('Ada ' + action);
    expect(log.entries.find((row) => row.moveNumber === step)?.text).toContain('P2 ' + action);
  }
});

it('distinguishes Hex8 payments for the same strike without assuming a missing stack', async () => {
  const strike: Move = {
    ...createTestMove(2),
    type: 'recovery_slide',
    recoveryMode: 'stack_strike',
    from: { x: -3, y: 4, z: -1 },
    to: { x: -4, y: 4, z: 0 },
  };
  const moves: Move[] = [['-2,3,-1'], ['1,1,-2'], ['-3,0,3'], [], ['0,0'], ['0,0,0', '1,1,-2']].map(
    (extractionStacks, index) => ({ ...strike, moveNumber: index + 1, extractionStacks })
  );
  moves.push({
    ...strike,
    moveNumber: 7,
    recoveryMode: 'line',
    recoveryOption: 2,
    extractionStacks: [],
  });
  render(
    <GameReviewDialog
      load={async () => ({ moves, boardAt: () => createTestBoard('hex8') })}
      onBack={jest.fn()}
      offline
    />
  );
  await screen.findByLabelText('Move scrubber');
  for (const [index, stack] of ['h7', 'f4', 'e8'].entries()) {
    expect(seek(index + 1)).toHaveTextContent(
      'Player 2 sacrificed the marker on i8 to strike the stack on i9 and gave up 1 buried ring from ' +
        stack
    );
  }
  for (const step of [4, 5, 6]) {
    expect(seek(step)).toHaveTextContent('strike the stack on i9');
    expect(screen.getByTestId('review-step')).not.toHaveTextContent('buried ring');
  }
  expect(seek(7)).toHaveTextContent('slid a marker from i8 to i9 for recovery');
  expect(screen.getByTestId('review-step')).not.toHaveTextContent(/buried ring|strike/);
});

it('distinguishes a one-ring line payment from a full cap at the same stack', async () => {
  const payment: Move = {
    ...createTestMove(1),
    type: 'eliminate_rings_from_stack',
    to: { x: 1, y: 1 },
    eliminationFromStack: { position: { x: 1, y: 1 }, capHeight: 3, totalHeight: 5 },
  };
  const moves: Move[] = [
    { ...payment, eliminationContext: 'line', eliminatedRings: [{ player: 1, count: 1 }] },
    {
      ...payment,
      moveNumber: 2,
      eliminationContext: 'territory',
      eliminatedRings: [{ player: 1, count: 3 }],
    },
    {
      ...payment,
      moveNumber: 3,
      type: 'forced_elimination',
      eliminatedRings: [{ player: 1, count: 2 }],
    },
  ];
  render(
    <GameReviewDialog
      load={async () => ({ moves, boardAt: () => createTestBoard('square8') })}
      onBack={jest.fn()}
      offline
    />
  );
  await screen.findByLabelText('Move scrubber');
  expect(seek(1)).toHaveTextContent('gave up 1 ring from b7 to score a line');
  expect(seek(2)).toHaveTextContent('gave up 3 rings from b7 to claim territory');
  expect(seek(3)).toHaveTextContent('had to remove a cap from b7');
  expect(screen.getByTestId('review-step')).not.toHaveTextContent('2 rings');
});

it('uses the displayed name for a blocked player and keeps the recorded cost', async () => {
  const loss: Move = {
    ...createTestMove(1),
    type: 'forced_elimination',
    moveNumber: 1,
    to: { x: 1, y: 1 },
    eliminatedRings: [{ player: 1, count: 1 }],
  };
  const moves: Move[] = [
    loss,
    { ...loss, moveNumber: 2, player: 2, eliminatedRings: [{ player: 2, count: 2 }] },
    { ...loss, moveNumber: 3, type: 'eliminate_rings_from_stack', eliminationContext: 'forced' },
  ];
  render(
    <GameReviewDialog
      load={async () => ({ moves, boardAt: () => createTestBoard('square8') })}
      nameOf={(seat) => (seat === 1 ? 'You' : 'Young')}
      onBack={jest.fn()}
      offline
    />
  );
  await screen.findByLabelText('Move scrubber');
  expect(seek(1)).toHaveTextContent('You were blocked and had to remove 1 ring from b7.');
  expect(seek(2)).toHaveTextContent('Young was blocked and had to remove 2 rings from b7.');
  expect(seek(3)).toHaveTextContent('You were blocked and had to remove 1 ring from b7.');
});

it('avoids conflicting payment labels on line and buried-ring steps in review', async () => {
  const to = { x: 1, y: 1 };
  const payment: Move = {
    ...createTestMove(1),
    type: 'eliminate_rings_from_stack',
    to,
    eliminationFromStack: { position: to, capHeight: 3, totalHeight: 4 },
    eliminatedRings: [{ player: 1, count: 3 }],
  };
  const moves: Move[] = [
    { ...payment, eliminationContext: 'line' },
    { ...payment, moveNumber: 2, eliminationContext: 'recovery' },
    {
      ...payment,
      moveNumber: 3,
      eliminationContext: 'recovery',
      eliminatedRings: [{ player: 1, count: 1 }],
    },
  ];
  render(
    <GameReviewDialog
      load={async () => ({ moves, boardAt: () => createTestBoard('square8') })}
      onBack={jest.fn()}
      offline
    />
  );
  await screen.findByLabelText('Move scrubber');
  expect(seek(1)).toHaveTextContent('gave up rings from b7 to score a line');
  expect(seek(2)).toHaveTextContent('gave up buried rings from b7 to claim territory');
  expect(seek(3)).toHaveTextContent('gave up 1 buried ring from b7 to claim territory');
});
