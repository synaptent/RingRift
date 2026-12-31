import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { reviewStepHighlights } from '../../../src/client/adapters/decisionHistory';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { readStoredMove } from '../../../src/shared/replay/storedMove';
import { positionToString, type Move } from '../../../src/shared/types/game';
import { addStack, createTestGameState, createTestMove } from '../../utils/fixtures';

function jumps(boardType: 'square8' | 'hex8') {
  const pos = (x: number) => (boardType === 'square8' ? { x, y: 0 } : { x: x - 3, y: 0, z: 3 - x });
  let state = createTestGameState({ boardType, currentPlayer: 1, currentPhase: 'movement' });
  addStack(state.board, pos(0), 1);
  addStack(state.board, pos(1), 2);
  addStack(state.board, pos(5), 2);
  const boards = [state.board];
  const moves = [2, 6].map((end, i) => {
    const type = i ? 'continue_capture_segment' : 'overtaking_capture';
    const jump = getValidMoves(state).find((m) => m.type === type && m.to.x === pos(end).x);
    if (!jump) throw new Error('Missing jump to ' + end);
    state = processTurn(state, jump).nextState;
    boards.push(state.board);
    const moveNumber = i + 1;
    const record = readStoredMove(
      { moveNumber, moveType: type, moveData: JSON.stringify({ ...jump, moveNumber }) },
      moveNumber,
      2
    );
    if (!record.captureTarget) throw new Error('Missing recorded jump target');
    expect(state.board.stacks.has(positionToString(record.captureTarget))).toBe(false);
    return { ...jump, captureTarget: record.captureTarget };
  });
  return { moves, boardAt: (step: number) => boards[step] };
}

it.each(['square8', 'hex8'] as const)(
  'marks the jumped cell after its last ring is gone on %s',
  async (boardType) => {
    const review = jumps(boardType);
    render(<GameReviewDialog load={async () => review} onBack={jest.fn()} />);
    const slider = await screen.findByLabelText('Move scrubber');
    const marked = (kind: string) =>
      Array.from(
        screen
          .getByRole('dialog')
          .querySelectorAll<HTMLButtonElement>('[data-decision-highlight="' + kind + '"]'),
        (cell) => Number(cell.dataset.x)
      ).sort((a, b) => a - b);
    const offset = boardType === 'square8' ? 0 : -3;
    for (const step of [1, 2, 1]) {
      fireEvent.change(slider, { target: { value: String(step) } });
      // The longer jump from 2 to 6 removes the stack at 5.
      const target = step === 1 ? 1 : 5;
      expect(screen.getByTestId('review-step')).toHaveTextContent(
        (boardType === 'square8' ? ['b8', 'f8'] : ['e7', 'e3'])[step - 1]
      );
      expect(marked('primary')).toEqual([offset + (step === 1 ? 2 : 6)]);
      expect(marked('secondary')).toEqual([offset + (step === 1 ? 0 : 2), offset + target]);
      const cell = (x: number) =>
        screen
          .getByRole('dialog')
          .querySelector('button[data-x="' + (offset + x) + '"][data-y="0"]');
      expect(cell(target)).toHaveAccessibleName(/Empty cell.*Jumped over this cell/);
      expect(cell(step === 1 ? 0 : 2)).toHaveAccessibleName(/Move started here/);
      expect(cell(step === 1 ? 2 : 6)).toHaveAccessibleName(/Move ended here/);
      expect(screen.getAllByLabelText(/Jumped over this cell/)).toHaveLength(1);
      expect(screen.queryByLabelText(/Capture target stack|valid move target/i)).toBeNull();
    }
    fireEvent.change(slider, { target: { value: '0' } });
    expect(marked('secondary')).toEqual([]);
    expect(marked('primary')).toEqual([]);
    expect(
      screen.queryByLabelText(/Jumped over this cell|Move started here|Move ended here/)
    ).toBeNull();
  }
);

it('does not infer a target or use unrelated or invalid capture metadata', () => {
  const from = { x: 0, y: 0 };
  const jump: Move = {
    ...createTestMove(1),
    type: 'overtaking_capture',
    from,
    to: { x: 4, y: 0 },
  };
  const endpoints = reviewStepHighlights(jump, 'square8');
  expect(endpoints?.highlights).toHaveLength(2);
  expect(
    reviewStepHighlights({ ...jump, type: 'move_stack', captureTarget: { x: 1, y: 0 } }, 'square8')
  ).toEqual(endpoints);
  for (const captureTarget of [from, jump.to, { x: 8, y: 0 }, { x: 1, y: 0, z: -1 }]) {
    expect(reviewStepHighlights({ ...jump, captureTarget }, 'square8')).toEqual(endpoints);
  }
});

it('puts each axial recording on the same Hex8 cells as the original two jumps', async () => {
  const review = jumps('hex8');
  const moves = review.moves.map((jump, i) => {
    const moveNumber = i + 1;
    const moveData = JSON.stringify({ ...jump, moveNumber }, (key, value) =>
      key === 'z' ? undefined : value
    );
    const step = readStoredMove({ moveNumber, moveType: jump.type, moveData }, moveNumber, 2);
    if (!step.from || !step.to || !step.captureTarget) throw new Error('Incomplete jump');
    return { ...jump, from: step.from, to: step.to, captureTarget: step.captureTarget };
  });
  render(<GameReviewDialog load={async () => ({ ...review, moves })} onBack={jest.fn()} />);
  const slider = await screen.findByLabelText('Move scrubber');
  for (const step of [1, 2, 1]) {
    fireEvent.change(slider, { target: { value: String(step) } });
    const [x, over, to] = step === 1 ? [-3, -2, -1] : [-1, 2, 3];
    expect(screen.getByTestId('review-step')).toHaveTextContent(step === 1 ? 'e7' : 'e3');
    expect(screen.getByLabelText(/Move started here/)).toHaveAttribute('data-x', String(x));
    expect(screen.getByLabelText(/Jumped over this cell/)).toHaveAttribute('data-x', String(over));
    expect(screen.getByLabelText(/Move ended here/)).toHaveAttribute('data-x', String(to));
    expect(moves[step - 1].captureTarget.z).toBeUndefined();
  }
});

it.each([
  { x: -2, y: 0, z: -2 },
  { x: -3, y: 0 },
  { x: -1, y: 0 },
])('does not give an axial recording a false jump target at %p', async (captureTarget) => {
  const review = jumps('hex8');
  const moves = [{ ...review.moves[0], captureTarget }];
  render(<GameReviewDialog load={async () => ({ ...review, moves })} onBack={jest.fn()} />);
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  const text = screen.getByTestId('review-step').textContent ?? '';
  expect(text.match(/e8/g)).toHaveLength(1);
  expect(text.match(/e6/g)).toHaveLength(1);
  expect(text).not.toContain('e7');
  expect(screen.queryByLabelText(/Jumped over this cell/)).toBeNull();
});
