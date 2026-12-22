import '@testing-library/jest-dom';
import { createTestPlayer } from '../../utils/fixtures';
import { render, screen } from '@testing-library/react';
import { EvaluationPanel } from '../../../src/client/components/EvaluationPanel';
import type { PositionEvaluationPayload } from '../../../src/shared/types/websocket';

describe('EvaluationPanel', () => {
  const baseSnapshot: PositionEvaluationPayload['data'] = {
    gameId: 'game-1',
    moveNumber: 10,
    boardType: 'square8',
    engineProfile: 'heuristic_v1_d5',
    evaluationScale: 'zero_sum_margin',
    perPlayer: {
      1: { totalEval: 3.2, territoryEval: 2.0, ringEval: 1.2 },
      2: { totalEval: -3.2, territoryEval: -2.0, ringEval: -1.2 },
    },
  };

  describe('evaluation gaps', () => {
    const partial = {
      ...baseSnapshot,
      perPlayer: { 1: { totalEval: NaN }, 2: { totalEval: -1 } },
    };

    it('draws the first estimate for both seats at the center', () => {
      render(<EvaluationPanel evaluationHistory={[baseSnapshot]} players={[]} />);
      const chart = screen.getByTestId('evaluation-sparkline');
      const dots = Array.from(chart.querySelectorAll('circle'));
      expect(dots).toHaveLength(2);
      expect(dots.map((p) => Number(p.getAttribute('cx')))).toEqual([110, 110]);
      expect(dots.map((p) => Number(p.getAttribute('cy')))).toEqual([4, 56]);
    });

    it('breaks only the affected series without closing up the time axis', () => {
      render(
        <EvaluationPanel
          evaluationHistory={[baseSnapshot, baseSnapshot, partial, baseSnapshot, baseSnapshot]}
          players={[]}
        />
      );
      const chart = screen.getByTestId('evaluation-sparkline');
      const segments = Array.from(chart.querySelectorAll('polyline'), (line) =>
        line
          .getAttribute('points')
          ?.split(' ')
          .map((point) => Number(point.split(',')[0]))
      );
      expect(segments).toEqual([
        [0, 55],
        [165, 220],
        [0, 55, 110, 165, 220],
      ]);
      expect(chart.querySelector('circle')).toBeNull();
    });

    it('keeps isolated estimates on either side of a gap as separate dots', () => {
      render(
        <EvaluationPanel evaluationHistory={[baseSnapshot, partial, baseSnapshot]} players={[]} />
      );
      const chart = screen.getByTestId('evaluation-sparkline');
      expect(chart.querySelectorAll('polyline')).toHaveLength(1);
      expect(
        Array.from(chart.querySelectorAll('circle'), (p) => Number(p.getAttribute('cx')))
      ).toEqual([0, 220]);
      expect(screen.getAllByText('P1')).toHaveLength(2);
    });
  });

  describe('incomplete evaluation data', () => {
    function runtime(value: unknown) {
      return value as PositionEvaluationPayload['data'];
    }

    it.each([null, undefined, {}, [], 'invalid'])(
      'marks unusable current scores %j as unavailable',
      (perPlayer) => {
        const invalid = runtime({ ...baseSnapshot, perPlayer });
        render(<EvaluationPanel evaluationHistory={[baseSnapshot, invalid]} players={[]} />);
        const panel = screen.getByTestId('evaluation-panel');
        expect(panel).toHaveTextContent(/evaluation unavailable/i);
        expect(panel).not.toHaveTextContent(/highest estimate|above the player average|\+3\.2/i);
      }
    );

    it('retains the current evaluation after a malformed historical sample', () => {
      render(
        <EvaluationPanel
          evaluationHistory={[
            runtime(null),
            runtime({ ...baseSnapshot, perPlayer: null }),
            baseSnapshot,
          ]}
          players={[]}
        />
      );
      expect(screen.getByTestId('evaluation-panel')).toHaveTextContent('+3.2');
      expect(screen.getByTestId('evaluation-sparkline')).toBeInTheDocument();
    });

    it('distinguishes a missing current snapshot from no requests yet', () => {
      render(<EvaluationPanel evaluationHistory={[baseSnapshot, runtime(null)]} players={[]} />);
      expect(screen.getByTestId('evaluation-panel')).toHaveTextContent(/evaluation unavailable/i);
    });

    it('does not draw or claim a result for invalid totals', () => {
      const invalid = runtime({
        ...baseSnapshot,
        perPlayer: {
          1: { totalEval: NaN },
          2: { totalEval: '1.0' },
          3: {},
          4: { totalEval: Infinity },
        },
      });
      render(<EvaluationPanel evaluationHistory={[invalid]} players={[]} />);
      expect(screen.getByTestId('evaluation-panel')).toHaveTextContent(/evaluation unavailable/i);
      expect(screen.queryByTestId('evaluation-sparkline')).toBeNull();
    });

    it('labels partial multiplayer scores instead of naming a leader', () => {
      const players = [1, 2, 3].map((n) => createTestPlayer(n));
      render(<EvaluationPanel evaluationHistory={[baseSnapshot]} players={players} />);
      const panel = screen.getByTestId('evaluation-panel');
      expect(panel).toHaveTextContent('+3.2');
      expect(panel).toHaveTextContent(/partial evaluation/i);
      expect(panel).not.toHaveTextContent(/highest estimate/i);
    });

    it('keeps a usable score without displaying damaged move or profile labels', () => {
      const invalid = runtime({
        ...baseSnapshot,
        moveNumber: undefined,
        engineProfile: { name: 'wrong' },
      });
      render(<EvaluationPanel evaluationHistory={[invalid]} players={[]} />);
      const panel = screen.getByTestId('evaluation-panel');
      expect(panel).toHaveTextContent('+3.2');
      expect(panel).not.toHaveTextContent(/Move |undefined|\[object Object\]|•/);
    });

    it('does not give an unknown seat the lead when the roster is present', () => {
      const players = [1, 2].map((n) => createTestPlayer(n));
      const extra = {
        ...baseSnapshot,
        perPlayer: { ...baseSnapshot.perPlayer, 3: { totalEval: 99 } },
      };
      render(<EvaluationPanel evaluationHistory={[extra]} players={players} />);
      const panel = screen.getByTestId('evaluation-panel');
      expect(panel).not.toHaveTextContent(/P3|\+99|highest estimate/);
      expect(panel).toHaveTextContent(/partial evaluation/i);
    });

    it('rejects malformed numeric keys rather than duplicating another seat', () => {
      const invalid = runtime({
        ...baseSnapshot,
        perPlayer: { ...baseSnapshot.perPlayer, '1x': { totalEval: 4 } },
      });
      render(<EvaluationPanel evaluationHistory={[invalid]} players={[]} />);
      expect(screen.getAllByText('+3.2', { exact: false })).toHaveLength(1);
    });
  });

  it('renders placeholder when history is empty', () => {
    render(<EvaluationPanel evaluationHistory={[]} players={[]} />);

    const panel = screen.getByTestId('evaluation-panel');
    expect(panel).toBeInTheDocument();
    expect(screen.getByText(/No evaluation data has been received yet/i)).toBeInTheDocument();
  });

  it('renders current evaluation summary for players when history is present', () => {
    const players = [
      { id: 'p1', username: 'Alice', playerNumber: 1 } as any,
      { id: 'p2', username: 'Bob', playerNumber: 2 } as any,
    ];

    const { getByTestId } = render(
      <EvaluationPanel evaluationHistory={[baseSnapshot]} players={players} />
    );

    expect(screen.getByTestId('evaluation-panel')).toBeInTheDocument();
    expect(screen.getByText(/AI Evaluation/i)).toBeInTheDocument();
    expect(screen.getByText(/Move 10/i)).toBeInTheDocument();

    // Player names should appear (may be in multiple places like summary and legend)
    expect(screen.getAllByText('Alice').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Bob').length).toBeGreaterThan(0);

    // Advantage for the leading player should be rendered with sign.
    expect(screen.getByText(/\+3\.2/)).toBeInTheDocument();

    // Sparkline SVG should be rendered when history is present.
    expect(getByTestId('evaluation-sparkline')).toBeInTheDocument();
  });

  it('identifies the full evaluation and separately explains partial components', () => {
    const snapshot = {
      ...baseSnapshot,
      perPlayer: {
        1: { totalEval: 25.8, territoryEval: -24, ringEval: -7.5 },
        2: { totalEval: -25.8, territoryEval: 24, ringEval: 7.5 },
      },
    };
    render(<EvaluationPanel evaluationHistory={[snapshot]} players={[]} />);
    const panel = screen.getByTestId('evaluation-panel');
    expect(panel).toHaveTextContent('+25.8 (T -24.0, R -7.5)');
    expect(panel).toHaveTextContent(/above the player average/i);
    expect(panel).toHaveTextContent(/stack control and mobility/i);
    expect(panel).toHaveTextContent(/highest estimate/i);
  });

  it('does not pick a leader in a displayed tie or invent missing components', () => {
    const snapshot = {
      ...baseSnapshot,
      perPlayer: {
        1: { totalEval: 1.21 },
        2: { totalEval: 1.22 },
        3: { totalEval: -2.43 },
      },
    };
    render(<EvaluationPanel evaluationHistory={[snapshot]} players={[]} />);
    const panel = screen.getByTestId('evaluation-panel');
    expect(panel).not.toHaveTextContent(/ahead|highest estimate/i);
    expect(panel).not.toHaveTextContent('T +0.0');
    expect(panel).not.toHaveTextContent('R +0.0');
  });

  it('skips players that have no evaluation entry in perPlayer', () => {
    const snapshot: PositionEvaluationPayload['data'] = {
      ...baseSnapshot,
      perPlayer: {
        // Missing / undefined entry for player 1 should be ignored.
        1: undefined as any,
        2: { totalEval: -1.0, territoryEval: -0.5, ringEval: -0.5 },
      },
    };

    const players = [
      { id: 'p1', username: 'Alice', playerNumber: 1 } as any,
      { id: 'p2', username: 'Bob', playerNumber: 2 } as any,
    ];

    render(<EvaluationPanel evaluationHistory={[snapshot]} players={players} />);

    // Only the player with an evaluation entry should appear.
    expect(screen.queryByText('Alice')).toBeNull();
    // Bob may appear in multiple places (summary and legend)
    expect(screen.getAllByText('Bob').length).toBeGreaterThan(0);
  });

  it('falls back to generic player labels and default color for unknown player numbers', () => {
    const snapshot: PositionEvaluationPayload['data'] = {
      ...baseSnapshot,
      perPlayer: {
        5: { totalEval: 1.0, territoryEval: 0.5, ringEval: 0.5 },
      } as any,
    };

    // No matching Player entries; labels and colors should fall back.
    const { container } = render(<EvaluationPanel evaluationHistory={[snapshot]} players={[]} />);

    // Name should default to P5 (may appear in multiple places like legend and tooltip)
    expect(screen.getAllByText('P5').length).toBeGreaterThan(0);

    // The color dot should use the default bg-slate-300 class from the fallback colors.
    const dots = container.querySelectorAll('span.inline-block.w-2.h-2.rounded-full');
    expect(dots.length).toBeGreaterThan(0);
    expect(dots[0].className).toContain('bg-slate-300');
  });
});
