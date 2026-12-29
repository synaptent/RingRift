import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { MoveHistory } from '../../../src/client/components/MoveHistory';
import type { Move } from '../../../src/shared/types/game';
import { createTestMove } from '../../utils/fixtures';

const strike: Move = {
  ...createTestMove(2),
  type: 'recovery_slide',
  recoveryMode: 'stack_strike',
  from: { x: -3, y: 4, z: -1 },
  to: { x: -4, y: 4, z: 0 },
};

it('distinguishes three payments for the same Hex8 strike, including when selecting the row', () => {
  const onMoveClick = jest.fn();
  const moves = ['-2,3,-1', '1,1,-2', '-3,0,3'].map((key, i) => ({
    ...strike,
    id: String(i),
    moveNumber: i + 1,
    extractionStacks: [key],
  }));
  render(<MoveHistory boardType="hex8" moves={moves} onMoveClick={onMoveClick} />);
  for (const [i, payer] of ['h7', 'f4', 'e8'].entries()) {
    const name = new RegExp('Strike i8→i9.*Pay 1 from ' + payer, 'i');
    const row = screen.getByRole('button', { name });
    expect(row).toHaveTextContent(name);
    expect(row.title).toMatch(name);
    fireEvent.click(row);
    expect(onMoveClick).toHaveBeenLastCalledWith(i);
  }
});

it('never invents a payer from an empty, ambiguous, malformed or off-board record', () => {
  const moves = [[], ['1,1,-2', '-3,0,3'], ['0,0'], ['1,1,1'], ['-8,4,4'], ['1,1,-2,0']].map(
    (extractionStacks, i) => ({
      ...strike,
      id: String(i),
      moveNumber: i + 1,
      extractionStacks,
    })
  );
  render(<MoveHistory boardType="hex8" moves={moves} />);
  for (const row of screen.getAllByRole('button')) {
    expect(row).toHaveTextContent('Strike i8→i9');
    expect(row.textContent + row.title).not.toMatch(/pay|buried/i);
  }
});

it('uses the selected orientation for the path and payer, and separates a free segment', () => {
  const slide: Move = {
    ...createTestMove(1),
    type: 'recovery_slide',
    from: { x: 3, y: 2 },
    to: { x: 2, y: 2 },
    recoveryMode: 'fallback',
    extractionStacks: ['0,7'],
  };
  const free: Move = {
    ...slide,
    id: 'free',
    moveNumber: 2,
    recoveryMode: 'line',
    recoveryOption: 2,
    extractionStacks: [],
  };
  const rows = (bottom: boolean) => (
    <MoveHistory
      boardType="square8"
      moves={[slide, free]}
      notationOptions={{ squareRankFromBottom: bottom }}
    />
  );
  const view = render(rows(true));
  const [paid, segment] = screen.getAllByRole('button');
  expect(paid).toHaveTextContent(/d6→c6.*Pay 1 from a1/);
  expect(segment).toHaveTextContent(/d6→c6.*free segment/i);
  expect(segment.textContent + segment.title).not.toMatch(/pay|strike/i);
  view.rerender(rows(false));
  expect(screen.getByTitle(/^Move 1:/)).toHaveTextContent(/d3→c3.*Pay 1 from a8/);
});

it('does not label a contradictory fallback as free or name an unconfirmed payer', () => {
  const move: Move = {
    ...strike,
    recoveryMode: 'fallback',
    recoveryOption: 2,
    extractionStacks: ['1,1,-2'],
  };
  render(<MoveHistory boardType="hex8" moves={[move]} />);
  const row = screen.getByRole('button');
  expect(row).toHaveTextContent('i8→i9');
  expect(row.textContent + row.title).not.toMatch(/free|pay|f4/i);
});

it('shows a forced cap loss without treating the entire stack as paid', () => {
  const to = { x: 1, y: 1 };
  const cap: Move = {
    ...createTestMove(2),
    type: 'forced_elimination',
    to,
    eliminationFromStack: { position: to, capHeight: 4, totalHeight: 5 },
  };
  const list = (move: Move) => (
    <MoveHistory
      boardType="square8"
      notationOptions={{ squareRankFromBottom: true }}
      moves={[move]}
    />
  );
  const view = render(list(cap));
  expect(screen.getByRole('button')).toHaveTextContent('b7 · Forced loss of 4 rings');
  expect(screen.getByRole('button').title).toContain('b7 · Forced loss of 4 rings');
  view.rerender(list({ ...cap, eliminatedRings: [{ player: 2, count: 3 }] }));
  const row = screen.getByRole('button');
  expect(row).toHaveTextContent('b7 · Forced cap loss');
  expect(row.textContent + row.title).not.toMatch(/\d rings|forced_elimination/);
  view.rerender(
    list({
      ...createTestMove(2),
      to,
      type: 'forced_elimination',
      eliminatedRings: [{ player: 2, count: 1 }],
    })
  );
  expect(screen.getByRole('button')).toHaveTextContent('b7 · Forced loss of 1 ring');
  expect(screen.getByRole('button')).not.toHaveTextContent('rings');
});
