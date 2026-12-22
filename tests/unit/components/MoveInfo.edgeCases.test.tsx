import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';

describe('MoveInfo edge cases', () => {
  const baseMove: ReplayMoveRecord = {
    moveNumber: 3,
    turnNumber: 3,
    timestamp: null,
    player: 1,
    phase: 'movement',
    moveType: 'move_stack',
    move: {
      from: { x: 1, y: 1 },
      to: { x: 2, y: 2 },
    },
    thinkTimeMs: 250,
    engineEval: 0.5,
    engineEvalType: 'cp',
    engineDepth: 6,
    enginePV: ['a1', 'b2'],
    timeRemainingMs: 12000,
  };

  it('hides non-finite or negative thinkTimeMs instead of rendering NaNms or negative ms', () => {
    const { rerender } = render(
      <MoveInfo move={{ ...baseMove, thinkTimeMs: Number.NaN }} moveNumber={3} />
    );
    expect(screen.queryByText(/NaNms/i)).not.toBeInTheDocument();

    rerender(<MoveInfo move={{ ...baseMove, thinkTimeMs: -150 }} moveNumber={3} />);
    expect(screen.queryByText(/-150ms/i)).not.toBeInTheDocument();
  });

  it('hides non-finite engineEval and invalid engineDepth values', () => {
    const { rerender } = render(
      <MoveInfo move={{ ...baseMove, engineEval: Number.NaN, engineDepth: -2 }} moveNumber={3} />
    );
    expect(screen.queryByText(/Eval:/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();

    rerender(
      <MoveInfo
        move={{ ...baseMove, engineEval: Number.POSITIVE_INFINITY, engineDepth: Number.NaN }}
        moveNumber={3}
      />
    );
    expect(screen.queryByText(/Infinity/)).not.toBeInTheDocument();
    expect(screen.queryByText(/dNaN/)).not.toBeInTheDocument();
  });

  it('clamps negative timeRemainingMs to 0s and omits non-finite clock values', () => {
    const { rerender } = render(
      <MoveInfo move={{ ...baseMove, timeRemainingMs: -5000 }} moveNumber={3} />
    );
    expect(screen.getByText('Clock: 0s remaining')).toBeInTheDocument();

    rerender(<MoveInfo move={{ ...baseMove, timeRemainingMs: Number.NaN }} moveNumber={3} />);
    expect(screen.queryByText(/Clock:/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/NaNs remaining/i)).not.toBeInTheDocument();
  });
});
