/**
 * Safety & correctness regression tests for:
 * - src/client/components/MoveAnalysisPanel.tsx
 * - src/client/components/MoveHistory.tsx
 * - src/client/components/RatingHistoryChart.tsx
 *
 * @jest-environment jsdom
 */

import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  MoveAnalysisPanel,
  type MoveAnalysis,
} from '../../../src/client/components/MoveAnalysisPanel';
import { MoveHistory, MoveHistoryFromEntries } from '../../../src/client/components/MoveHistory';
import { RatingHistoryChart } from '../../../src/client/components/RatingHistoryChart';
import type { Move, Player } from '../../../src/shared/types/game';

const players: Player[] = [
  {
    id: 'p1',
    username: 'Alice',
    type: 'human',
    playerNumber: 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
  {
    id: 'p2',
    username: 'Bob',
    type: 'human',
    playerNumber: 2,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
];

const sampleMove: Move = {
  id: 'm1',
  type: 'place_ring',
  player: 1,
  to: { x: 2, y: 3 },
  timestamp: new Date('2026-01-01T00:00:00Z'),
  thinkTime: 500,
  moveNumber: 1,
};

describe('MoveAnalysisPanel safety regressions', () => {
  it('does not crash with Rules-of-Hooks error when transitioning between null and selected analysis', () => {
    const consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const analysis: MoveAnalysis = {
        move: sampleMove,
        moveNumber: 1,
        playerNumber: 1,
        evaluation: {
          gameId: 'g1',
          moveNumber: 1,
          boardType: 'square8',
          engineProfile: 'test',
          evaluationScale: 'zero_sum_margin',
          perPlayer: {
            1: { totalEval: 2.0, territoryEval: 1.0, ringEval: 1.0 },
          },
        },
      };

      const { rerender } = render(<MoveAnalysisPanel analysis={null} players={players} />);
      expect(screen.getByText('Select a move to see detailed analysis.')).toBeInTheDocument();

      expect(() =>
        rerender(<MoveAnalysisPanel analysis={analysis} players={players} />)
      ).not.toThrow();
      expect(screen.getByText('Alice')).toBeInTheDocument();

      expect(() => rerender(<MoveAnalysisPanel analysis={null} players={players} />)).not.toThrow();
      expect(screen.getByText('Select a move to see detailed analysis.')).toBeInTheDocument();
    } finally {
      consoleErrorSpy.mockRestore();
    }
  });

  it('does not fabricate a Blunder badge when player eval is missing or NaN, and formats 119.9s as 2m 0s instead of 1m 60s', () => {
    const analysis: MoveAnalysis = {
      move: sampleMove,
      moveNumber: 2,
      playerNumber: 1,
      evaluation: {
        gameId: 'g1',
        moveNumber: 2,
        boardType: 'square8',
        engineProfile: 'test',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          // Player 1 missing! Previously defaulted to 0 -> delta -8.0 -> fake "Blunder"
          2: { totalEval: 8.0, territoryEval: 4.0, ringEval: 4.0 },
        },
      },
      prevEvaluation: {
        gameId: 'g1',
        moveNumber: 1,
        boardType: 'square8',
        engineProfile: 'test',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          1: { totalEval: 8.0, territoryEval: 4.0, ringEval: 4.0 },
        },
      },
      thinkTimeMs: 119900,
    };

    render(<MoveAnalysisPanel analysis={analysis} players={players} />);
    expect(screen.queryByText('Blunder')).not.toBeInTheDocument();
    expect(screen.queryByText('Eval Change:')).not.toBeInTheDocument();
    expect(screen.queryByText('1m 60s')).not.toBeInTheDocument();
    expect(screen.getByText('2m 0s')).toBeInTheDocument();
  });

  it('handles NaN evaluations and negative/NaN thinkTimeMs cleanly without rendering NaN', () => {
    const analysis: MoveAnalysis = {
      move: sampleMove,
      moveNumber: 3,
      playerNumber: 1,
      evaluation: {
        gameId: 'g1',
        moveNumber: 3,
        boardType: 'square8',
        engineProfile: 'test',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          1: {
            totalEval: Number.NaN,
            territoryEval: Number.NaN,
            ringEval: Number.POSITIVE_INFINITY,
          },
        },
      },
      prevEvaluation: {
        gameId: 'g1',
        moveNumber: 2,
        boardType: 'square8',
        engineProfile: 'test',
        evaluationScale: 'zero_sum_margin',
        perPlayer: {
          1: { totalEval: 1.0, territoryEval: 0.5, ringEval: 0.5 },
        },
      },
      thinkTimeMs: Number.NaN,
      engineDepth: Number.NaN,
    };

    const { container } = render(<MoveAnalysisPanel analysis={analysis} players={players} />);
    expect(container.textContent).not.toContain('NaN');
    expect(container.textContent).not.toContain('Infinity');
    expect(screen.queryByText('Blunder')).not.toBeInTheDocument();
    expect(screen.queryByText('Think Time:')).not.toBeInTheDocument();
    expect(screen.queryByText('Search Depth:')).not.toBeInTheDocument();
  });
});

describe('MoveHistory safety regressions', () => {
  it('renders malformed moves with missing coordinates without throwing TypeError', () => {
    const malformedMove = {
      id: 'm-bad',
      type: 'place_ring',
      player: 1,
      to: undefined,
      timestamp: new Date('2026-01-01T00:00:00Z'),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    expect(() => render(<MoveHistory moves={[malformedMove]} boardType="square8" />)).not.toThrow();
    expect(screen.getByTestId('move-history')).toBeInTheDocument();
  });

  it('handles nullish entries or entries with missing action in MoveHistoryFromEntries', () => {
    expect(() =>
      render(
        <MoveHistoryFromEntries
          entries={[null as never, { action: undefined } as never]}
          boardType="square8"
        />
      )
    ).not.toThrow();
    expect(screen.getByText('No moves yet.')).toBeInTheDocument();
  });
});

describe('RatingHistoryChart safety regressions', () => {
  it('shows error alert instead of NaN SVG coordinates when ratings are non-finite', () => {
    const { container } = render(
      <RatingHistoryChart
        history={[
          { date: '2025-01-01T00:00:00Z', rating: Number.NaN, change: Number.NaN, gameId: 'g1' },
          { date: '2025-01-02T00:00:00Z', rating: 1200, change: 10, gameId: 'g2' },
        ]}
        currentRating={1200}
      />
    );
    expect(screen.getByRole('alert')).toHaveTextContent('Could not load rating history');
    expect(container.querySelector('svg')).not.toBeInTheDocument();
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('hides non-finite latest change badge and formats non-finite currentRating safely', () => {
    const { container } = render(
      <RatingHistoryChart
        history={[
          { date: '2025-01-01T00:00:00Z', rating: 1000, change: 0, gameId: 'g1' },
          { date: '2025-01-02T00:00:00Z', rating: 1020, change: Number.NaN, gameId: 'g2' },
        ]}
        currentRating={Number.NaN}
      />
    );
    expect(container.textContent).not.toContain('NaN');
  });
});
