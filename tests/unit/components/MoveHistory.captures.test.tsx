import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MoveHistory } from '../../../src/client/components/MoveHistory';
import type { Move } from '../../../src/shared/types/game';
import { addStack, createTestGameState } from '../../utils/fixtures';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';

function display(move: Move) {
  render(
    <MoveHistory
      moves={[move]}
      boardType="square8"
      notationOptions={{ squareRankFromBottom: true }}
    />
  );
  return screen.getByRole('button');
}

// Jump from a5 over a6 to a8. The next jump starts with a mixed stack.
function opening() {
  const state = createTestGameState({
    boardType: 'square8',
    currentPhase: 'movement',
    currentPlayer: 1,
  });
  addStack(state.board, { x: 0, y: 3 }, 1);
  addStack(state.board, { x: 0, y: 2 }, 2);
  addStack(state.board, { x: 3, y: 0 }, 2);
  return state;
}

function continuations(state: ReturnType<typeof opening>) {
  const first = getValidMoves(state).find(
    (m) =>
      m.type === 'overtaking_capture' && m.to.x === 0 && m.to.y === 0 && m.captureTarget?.y === 2
  );
  if (!first) throw new Error('Missing opening jump');
  const next = processTurn(state, first).nextState;
  expect(next.currentPhase).toBe('chain_capture');
  const jumps = getValidMoves(next).filter(
    (m) => m.type === 'continue_capture_segment' && m.to.x === 5 && m.to.y === 0
  );
  return { jumps, after: (move: Move) => processTurn(next, move).nextState.board };
}

it('names the jumped stack in the continuation title as well as the row', () => {
  const [move] = continuations(opening()).jumps;
  const row = display(move);
  expect(row).toHaveTextContent('a8×d8→f8');
  expect(row.title).toContain('Continue Capture a8×d8→f8');
});

it.each(['overtaking_capture', 'continue_capture_segment'] as const)(
  'does not label the landing as the jumped stack when %s has no recorded target',
  (type) => {
    const [move] = continuations(opening()).jumps;
    const { captureTarget: _missing, ...older } = move;
    const row = display({ ...older, type });
    expect(row).toHaveTextContent('a8×?→f8');
    expect(row.title).toContain('a8×?→f8');
  }
);

it.each([
  [-1, 'h8', '←'],
  [1, 'd8', '→'],
] as const)(
  'identifies which stack was jumped to reach f8 on joined edges (%i)',
  (direction, over, arrow) => {
    const state = opening();
    state.rulesOptions = { boardEdges: 'joined' };
    state.board.edges = 'joined';
    addStack(state.board, { x: 7, y: 0 }, 2);
    const { jumps, after } = continuations(state);
    expect(jumps).toHaveLength(2);
    const step = jumps.find((m) => m.direction?.x === direction);
    if (!step) throw new Error('Missing continuation');
    const board = after(step);
    expect(board.stacks.has('7,0')).toBe(direction === 1);
    expect(board.stacks.has('3,0')).toBe(direction === -1);
    const row = display(step);
    const path = 'a8×' + over + '→f8 ' + arrow;
    expect(row).toHaveTextContent(path);
    expect(row.title).toContain(path);
  }
);

it.each(['top', 'bottom'] as const)(
  'shows the %s ring left at the start of the next jump',
  (leaves) => {
    const state = opening();
    state.rulesOptions = { leaveRing: 'either' };
    const { jumps, after } = continuations(state);
    const step = jumps.find((m) => m.leaves === leaves);
    if (!step) throw new Error('Missing ring choice');
    expect(after(step).stacks.get('0,0')?.controllingPlayer).toBe(leaves === 'top' ? 1 : 2);
    const row = display(step);
    const path = 'a8×d8→f8 [' + leaves + ']';
    expect(row).toHaveTextContent(path);
    expect(row.title).toContain(path);
  }
);

it.each(['start', 'landing'])('hides a jump endpoint recorded as the crossed stack (%s)', (end) => {
  const [move] = continuations(opening()).jumps;
  const target = end === 'start' ? move.from : move.to;
  if (!target) throw new Error('Missing jump endpoint');
  const row = display({ ...move, captureTarget: { ...target } });
  expect(row).toHaveTextContent('a8×?→f8');
  expect(row.title).toContain('a8×?→f8');
});
