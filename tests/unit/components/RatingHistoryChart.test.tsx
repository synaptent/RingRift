import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RatingHistoryChart } from '../../../src/client/components/RatingHistoryChart';

describe('RatingHistoryChart', () => {
  const mockHistory = [
    { date: '2024-12-01T10:00:00Z', rating: 1000, change: 0, gameId: null },
    { date: '2024-12-02T10:00:00Z', rating: 1015, change: 15, gameId: 'game-1' },
    { date: '2024-12-03T10:00:00Z', rating: 1008, change: -7, gameId: 'game-2' },
    { date: '2024-12-04T10:00:00Z', rating: 1025, change: 17, gameId: 'game-3' },
    { date: '2024-12-05T10:00:00Z', rating: 1042, change: 17, gameId: 'game-4' },
  ];

  const defaultProps = {
    history: mockHistory,
    currentRating: 1042,
  };

  describe('empty states', () => {
    it('renders empty state when no history', () => {
      render(<RatingHistoryChart history={[]} currentRating={1000} />);

      expect(screen.getByText('No rating history yet')).toBeInTheDocument();
    });

    it('renders insufficient data state when only one entry', () => {
      render(
        <RatingHistoryChart
          history={[{ date: '2024-12-01T10:00:00Z', rating: 1000, change: 0, gameId: null }]}
          currentRating={1000}
        />
      );

      expect(screen.getByText('Play more games to see your rating trend')).toBeInTheDocument();
    });
  });

  describe('header display', () => {
    it('renders Rating History heading', () => {
      render(<RatingHistoryChart {...defaultProps} />);

      expect(screen.getByText('Rating History')).toBeInTheDocument();
    });

    it('displays current rating', () => {
      render(<RatingHistoryChart {...defaultProps} />);

      expect(screen.getByText('1042')).toBeInTheDocument();
    });

    it('displays positive rating change with plus sign', () => {
      render(<RatingHistoryChart {...defaultProps} />);

      expect(screen.getByText('+17')).toBeInTheDocument();
    });

    it('displays negative rating change', () => {
      const historyWithNegativeChange = [
        ...mockHistory.slice(0, -1),
        { date: '2024-12-05T10:00:00Z', rating: 1020, change: -5, gameId: 'game-4' },
      ];

      render(<RatingHistoryChart history={historyWithNegativeChange} currentRating={1020} />);

      expect(screen.getByText('-5')).toBeInTheDocument();
    });

    it('does not display change badge when change is zero', () => {
      const historyWithZeroChange = [
        { date: '2024-12-01T10:00:00Z', rating: 1000, change: 0, gameId: null },
        { date: '2024-12-02T10:00:00Z', rating: 1000, change: 0, gameId: 'game-1' },
      ];

      render(<RatingHistoryChart history={historyWithZeroChange} currentRating={1000} />);

      expect(screen.queryByText('+0')).not.toBeInTheDocument();
      expect(screen.queryByText('-0')).not.toBeInTheDocument();
    });
  });

  describe('current and recorded ratings', () => {
    it('does not attach a past gain to a different current rating', () => {
      const view = render(<RatingHistoryChart history={mockHistory} currentRating={1010} />);
      expect(screen.getByText('1010')).toBeVisible();
      expect(screen.queryByText('+17')).toBeNull();
      expect(screen.getByText('Last recorded rating was 1042.')).toBeVisible();
      view.rerender(<RatingHistoryChart {...defaultProps} />);
      expect(screen.getByText('+17')).toBeVisible();
      expect(screen.queryByText(/Last recorded rating/)).toBeNull();
    });

    it('never picks the latest change by array order for coincident times', () => {
      const tied = { ...mockHistory[3], date: '2024-12-05T04:00:00-06:00', change: -8 };
      const rows = [mockHistory[0], tied, mockHistory[4]];
      const view = render(<RatingHistoryChart history={rows} currentRating={1042} />);
      expect(screen.queryByText('+17')).toBeNull();
      expect(screen.getByText('Multiple entries share the latest time.')).toBeVisible();
      view.rerender(<RatingHistoryChart history={[...rows].reverse()} currentRating={1025} />);
      expect(screen.queryByText('-8')).toBeNull();
      expect(screen.getByText('Multiple entries share the latest time.')).toBeVisible();
    });

    it('describes the recorded trend and actual range independently of current rating and axis padding', () => {
      const history = [mockHistory[2], mockHistory[0], mockHistory[1]];
      render(<RatingHistoryChart history={history} currentRating={1008} />);
      const chart = screen.getByRole('img', { name: /Rating history/i });
      expect(chart).toHaveAccessibleName(/First 1000.*Last 1008.*Low 1000.*High 1015/);
      expect(screen.getByText('-7')).toBeVisible();
      expect(history[0]).toBe(mockHistory[2]);
    });

    it('omits ambiguous endpoints without losing the observed range', () => {
      const history = [mockHistory[0], { ...mockHistory[1], date: mockHistory[0].date }];
      render(<RatingHistoryChart history={history} currentRating={1015} />);
      const chart = screen.getByRole('img', { name: /Low 1000.*High 1015/ });
      expect(chart).not.toHaveAccessibleName(/First|Last/);
    });
  });

  describe('chart rendering', () => {
    it('renders SVG element', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      expect(container.querySelector('svg')).toBeInTheDocument();
    });

    it('renders chart with correct viewBox', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      const svg = container.querySelector('svg');
      expect(svg).toHaveAttribute('viewBox', '0 0 400 120');
    });

    it('renders gradient definition', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      const gradient = container.querySelector('#ratingGradient');
      expect(gradient).toBeInTheDocument();
    });

    it('renders line path', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      const linePath = container.querySelector('path[stroke="var(--color-accent)"]');
      expect(linePath).toBeInTheDocument();
    });

    it('renders area path with gradient fill', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      const areaPath = container.querySelector('path[fill="url(#ratingGradient)"]');
      expect(areaPath).toBeInTheDocument();
    });

    it('renders data points as circles', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      const circles = container.querySelectorAll('circle');
      expect(circles.length).toBe(mockHistory.length);
    });
  });

  describe('axis labels', () => {
    it('renders Y-axis max rating label', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      // Max rating + 50 padding, rounded
      const yAxisLabels = container.querySelectorAll('text.fill-slate-500');
      const maxLabel = Array.from(yAxisLabels).find((el) => Number(el.textContent) > 1000);
      expect(maxLabel).toBeInTheDocument();
    });

    it('renders Y-axis min rating label', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      // Min rating - 50 padding, rounded
      const yAxisLabels = container.querySelectorAll('text.fill-slate-500');
      const minLabel = Array.from(yAxisLabels).find((el) => Number(el.textContent) < 1000);
      expect(minLabel).toBeInTheDocument();
    });

    it('renders X-axis date labels', () => {
      const { container } = render(<RatingHistoryChart {...defaultProps} />);

      // Should have first and last date labels
      const xAxisLabels = container.querySelectorAll('text');
      const dateLabels = Array.from(xAxisLabels).filter((el) => el.textContent?.includes('Dec'));
      expect(dateLabels.length).toBeGreaterThanOrEqual(2);
    });
  });

  describe('history date range', () => {
    const label = (value: string) =>
      new Date(value).toLocaleDateString(undefined, {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
      });

    it('counts the displayed entries without claiming each one was a game', () => {
      render(<RatingHistoryChart {...defaultProps} />);
      expect(screen.getByText('5 entries')).toBeInTheDocument();
      expect(screen.queryByText('5 games')).not.toBeInTheDocument();
    });

    it('shows the oldest and newest actual dates across years in either input order', () => {
      const first = { ...mockHistory[0], date: '2021-09-11T15:00:00Z' };
      const last = { ...mockHistory[4], date: '2026-03-23T15:00:00Z' };
      const middle = mockHistory[2];
      const range = label(first.date) + ' – ' + label(last.date);
      const view = render(
        <RatingHistoryChart history={[last, first, middle]} currentRating={1042} />
      );
      expect(screen.queryByText('Last 30 days')).not.toBeInTheDocument();
      expect(screen.getByText(range)).toBeInTheDocument();
      expect(screen.getByText('+17')).toBeInTheDocument();
      view.rerender(<RatingHistoryChart history={[first, middle, last]} currentRating={1042} />);
      expect(screen.getByText(range)).toBeInTheDocument();
      expect(screen.getByText('3 entries')).toBeInTheDocument();
    });

    it('does not claim a time span when a sample date is unreadable', () => {
      const history = [{ ...mockHistory[0], date: 'unavailable' }, mockHistory[1]];
      render(<RatingHistoryChart history={history} currentRating={1015} />);
      expect(screen.getByText('Could not load rating history')).toBeInTheDocument();
      expect(screen.queryByText(/Invalid Date/i)).not.toBeInTheDocument();
    });

    it('shows a single local date when the rating entries are from one day', () => {
      const first = new Date(2025, 0, 8, 9);
      const last = new Date(2025, 0, 8, 16);
      const history = [first, last].map((date, i) => ({
        ...mockHistory[i],
        date: date.toISOString(),
        gameId: null,
      }));
      render(<RatingHistoryChart history={history} currentRating={1015} />);
      expect(screen.getByText(label(first.toISOString()))).toBeInTheDocument();
      expect(screen.getByText('2 entries')).toBeInTheDocument();
    });
  });

  describe('styling', () => {
    it('applies positive change styling', () => {
      render(<RatingHistoryChart {...defaultProps} />);

      const changeBadge = screen.getByText('+17');
      expect(changeBadge).toHaveClass('text-green-400');
      expect(changeBadge).toHaveClass('bg-green-900/30');
    });

    it('applies negative change styling', () => {
      const historyWithNegativeChange = [
        ...mockHistory.slice(0, -1),
        { date: '2024-12-05T10:00:00Z', rating: 1020, change: -5, gameId: 'game-4' },
      ];

      render(<RatingHistoryChart history={historyWithNegativeChange} currentRating={1020} />);

      const changeBadge = screen.getByText('-5');
      expect(changeBadge).toHaveClass('text-red-400');
      expect(changeBadge).toHaveClass('bg-red-900/30');
    });
  });

  describe('data sorting', () => {
    it('sorts history by date', () => {
      const unsortedHistory = [
        { date: '2024-12-05T10:00:00Z', rating: 1050, change: 10, gameId: 'game-3' },
        { date: '2024-12-01T10:00:00Z', rating: 1000, change: 0, gameId: null },
        { date: '2024-12-03T10:00:00Z', rating: 1030, change: 15, gameId: 'game-2' },
      ];

      const { container } = render(
        <RatingHistoryChart history={unsortedHistory} currentRating={1050} />
      );

      // Chart should render without errors
      expect(container.querySelector('svg')).toBeInTheDocument();
    });
  });

  describe('edge cases', () => {
    it('handles very large rating values', () => {
      const highRatingHistory = [
        { date: '2024-12-01T10:00:00Z', rating: 2500, change: 0, gameId: null },
        { date: '2024-12-02T10:00:00Z', rating: 2520, change: 20, gameId: 'game-1' },
      ];

      render(<RatingHistoryChart history={highRatingHistory} currentRating={2520} />);

      expect(screen.getByText('2520')).toBeInTheDocument();
    });

    it('handles very low rating values', () => {
      const lowRatingHistory = [
        { date: '2024-12-01T10:00:00Z', rating: 100, change: 0, gameId: null },
        { date: '2024-12-02T10:00:00Z', rating: 85, change: -15, gameId: 'game-1' },
      ];

      render(<RatingHistoryChart history={lowRatingHistory} currentRating={85} />);

      expect(screen.getByText('85')).toBeInTheDocument();
    });

    it('handles identical ratings', () => {
      const flatHistory = [
        { date: '2024-12-01T10:00:00Z', rating: 1000, change: 0, gameId: null },
        { date: '2024-12-02T10:00:00Z', rating: 1000, change: 0, gameId: 'game-1' },
        { date: '2024-12-03T10:00:00Z', rating: 1000, change: 0, gameId: 'game-2' },
      ];

      const { container } = render(
        <RatingHistoryChart history={flatHistory} currentRating={1000} />
      );

      expect(container.querySelector('svg')).toBeInTheDocument();
    });

    it('handles large rating swings', () => {
      const volatileHistory = [
        { date: '2024-12-01T10:00:00Z', rating: 1000, change: 0, gameId: null },
        { date: '2024-12-02T10:00:00Z', rating: 1200, change: 200, gameId: 'game-1' },
        { date: '2024-12-03T10:00:00Z', rating: 800, change: -400, gameId: 'game-2' },
      ];

      const { container } = render(
        <RatingHistoryChart history={volatileHistory} currentRating={800} />
      );

      expect(container.querySelector('svg')).toBeInTheDocument();
    });
  });

  describe('custom className', () => {
    it('applies custom className to container', () => {
      const { container } = render(
        <RatingHistoryChart {...defaultProps} className="custom-class" />
      );

      expect(container.firstChild).toHaveClass('custom-class');
    });

    it('applies custom className to empty state', () => {
      const { container } = render(
        <RatingHistoryChart history={[]} currentRating={1000} className="custom-class" />
      );

      expect(container.firstChild).toHaveClass('custom-class');
    });
  });
});
