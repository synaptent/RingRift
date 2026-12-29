import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { reviewStepHighlights } from '../../../src/client/adapters/decisionHistory';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { positionToString, type Move } from '../../../src/shared/types/game';
import { addMarker, addStack, createTestGameState, createTestMove } from '../../utils/fixtures';

const hex = (x: number, y: number) => ({ x, y, z: -x - y });
const source = hex(-3, 4);
const target = hex(-4, 4);
const payers = [
  ['h7', hex(-2, 3)],
  ['f4', hex(1, 1)],
  ['e8', hex(-3, 0)],
] as const;

function strikes() {
  const state = createTestGameState({
    boardType: 'hex8',
    currentPlayer: 2,
    currentPhase: 'movement',
  });
  addMarker(state.board, source, 2);
  addStack(state.board, target, 1);
  for (const [, position] of payers) {
    state.board.stacks.set(positionToString(position), {
      position,
      controllingPlayer: 1,
      rings: [1, 2],
      stackHeight: 2,
      capHeight: 1,
    });
  }
  const moves = getValidMoves(state).filter(
    (move) =>
      move.recoveryMode === 'stack_strike' && positionToString(move.to) === positionToString(target)
  );
  expect(moves).toHaveLength(3);
  return { state, moves };
}

describe('reviewing a Hex8 stack strike', () => {
  const flag = 'RINGRIFT_RECOVERY_STACK_STRIKE_V1';
  const previous = process.env[flag];
  beforeAll(() => {
    process.env[flag] = '1';
  });
  afterAll(() => {
    if (previous === undefined) delete process.env[flag];
    else process.env[flag] = previous;
  });

  it.each(payers)('marks the specific stack that paid at %s', async (name, payer) => {
    const { state, moves } = strikes();
    const key = positionToString(payer);
    const move = moves.find((m) => m.extractionStacks?.[0] === key);
    if (!move) throw new Error('Missing strike paid by ' + name);
    const after = processTurn(state, move).nextState;
    expect(after.board.stacks.get(key)?.rings).toEqual([1]);
    expect(after.board.stacks.has(positionToString(target))).toBe(false);
    render(
      <GameReviewDialog
        load={async () => ({
          moves: [move],
          boardAt: (step) => (step ? after.board : state.board),
        })}
        onBack={jest.fn()}
      />
    );
    const scrubber = await screen.findByLabelText('Move scrubber');
    fireEvent.change(scrubber, { target: { value: '1' } });
    expect(screen.getByTestId('review-step')).toHaveTextContent('buried ring from ' + name);
    const marks = (level: string) =>
      Array.from(
        screen
          .getByRole('dialog')
          .querySelectorAll<HTMLButtonElement>('[data-decision-highlight="' + level + '"]'),
        ({ dataset: d }) => [d.x, d.y, d.z].join(',')
      ).sort();
    expect(marks('primary')).toEqual([positionToString(target)]);
    expect(marks('secondary')).toEqual([positionToString(source), key].sort());
    expect(screen.getByLabelText(/Buried ring taken here/)).toHaveAccessibleName(
      new RegExp('^Cell ' + name + '.*Buried ring taken here')
    );
    expect(screen.getByLabelText(/Stack struck here/)).toHaveAccessibleName(/^Cell i9/);
    expect(screen.queryByLabelText(/valid move target|elimination candidate/i)).toBeNull();
    fireEvent.change(scrubber, { target: { value: '0' } });
    expect(marks('secondary')).toEqual([]);
    expect(screen.queryByLabelText(/Buried ring taken here|Stack struck here/)).toBeNull();
  });
});

it('keeps the selected line and omits a payer on a free or ambiguous recovery', () => {
  const slide: Move = {
    ...createTestMove(1),
    type: 'recovery_slide',
    recoveryMode: 'line',
    recoveryOption: 1,
    from: { x: 1, y: 1 },
    to: { x: 1, y: 0 },
    collapsePositions: [0, 1, 2, 3].map((x) => ({ x, y: 0 })),
  };
  const marks = (move: Move) => reviewStepHighlights(move, 'square8')?.highlights;
  const paid = { ...slide, extractionStacks: ['7,7'] };
  const bare = marks(slide);
  expect(bare?.filter((m) => m.intensity === 'primary')).toHaveLength(4);
  expect(marks({ ...paid, recoveryOption: 2 })).toEqual(bare);
  for (const extractionStacks of [[], ['0,0,0'], ['9,9'], ['7,7', '6,6']])
    expect(marks({ ...slide, extractionStacks })).toEqual(bare);
  expect(marks(paid)?.filter((m) => m.intensity === 'primary')).toEqual(
    bare?.filter((m) => m.intensity === 'primary')
  );
  expect(marks(paid)).toContainEqual({
    positionKey: '7,7',
    intensity: 'secondary',
    reviewLabel: 'Buried ring taken here',
  });
});

it('marks a fallback payment once and keeps a strike on the paying stack primary', () => {
  const slide: Move = {
    ...createTestMove(1),
    type: 'recovery_slide',
    recoveryMode: 'fallback',
    from: { x: 2, y: 1 },
    to: { x: 2, y: 2 },
    extractionStacks: ['7,7'],
  };
  const sourceMark = {
    positionKey: '2,1',
    intensity: 'secondary',
    reviewLabel: 'Marker started here',
  };
  const destination = {
    positionKey: '2,2',
    intensity: 'primary',
    reviewLabel: 'Marker moved here',
  };
  expect(reviewStepHighlights(slide, 'square8')?.highlights).toEqual([
    sourceMark,
    { positionKey: '7,7', intensity: 'secondary', reviewLabel: 'Buried ring taken here' },
    destination,
  ]);
  const strike: Move = { ...slide, recoveryMode: 'stack_strike', extractionStacks: ['2,2'] };
  expect(reviewStepHighlights(strike, 'square8')?.highlights).toEqual([
    sourceMark,
    { ...destination, reviewLabel: 'Stack struck here. Buried ring taken here' },
  ]);
});
