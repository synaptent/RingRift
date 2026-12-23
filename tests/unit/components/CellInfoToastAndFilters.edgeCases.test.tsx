import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { CellInfoToast } from '../../../src/client/components/CellInfoToast';
import { GameFilters } from '../../../src/client/components/ReplayPanel/GameFilters';
import { GuestReplays } from '../../../src/client/components/GuestReplays';
import { listGuestGames } from '../../../src/client/services/LocalGameStorage';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  listGuestGames: jest.fn(),
}));

const mockedListGuestGames = listGuestGames as jest.MockedFunction<typeof listGuestGames>;

describe('CellInfoToast, GameFilters, and GuestReplays edge cases', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('CellInfoToast invokes onDismiss only once when clicking the Dismiss button and skips non-positive/NaN autoDismissMs', () => {
    jest.useFakeTimers();
    try {
      const onDismiss = jest.fn();
      render(<CellInfoToast position={{ x: 2, y: 3 }} onDismiss={onDismiss} autoDismissMs={0} />);

      act(() => {
        jest.advanceTimersByTime(5000);
      });
      expect(onDismiss).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole('button', { name: 'Dismiss cell info' }));
      expect(onDismiss).toHaveBeenCalledTimes(1);
    } finally {
      jest.useRealTimers();
    }
  });

  it('GameFilters preserves an active custom filters.source option even when omitted from sources prop', () => {
    const onFilterChange = jest.fn();
    render(
      <GameFilters
        filters={{ source: 'custom_pipeline' }}
        sources={[]}
        onFilterChange={onFilterChange}
      />
    );

    const sourceSelect = screen.getByLabelText('Filter by source') as HTMLSelectElement;
    expect(sourceSelect.value).toBe('custom_pipeline');
    expect(screen.getByRole('option', { name: 'Other (custom_pipeline)' })).toBeInTheDocument();
  });

  it('GuestReplays clamps page at 0 when Newer is clicked repeatedly before re-render', async () => {
    const nineGames = Array.from({ length: 9 }, (_, i) => ({
      id: `save-${i}`,
      boardType: 'square8' as const,
      numPlayers: 2,
      totalMoves: 4,
      createdAt: '2026-01-01T00:00:00Z',
    }));
    mockedListGuestGames.mockResolvedValue(nineGames);

    render(<GuestReplays />);
    fireEvent.click(screen.getByRole('button', { name: 'Saved on this device' }));

    const olderBtn = await screen.findByRole('button', { name: 'Older' });
    fireEvent.click(olderBtn);

    const newerBtn = await screen.findByRole('button', { name: 'Newer' });
    // Two synchronous clicks before state settles must clamp at page 0 (offset 0), never -8
    fireEvent.click(newerBtn);
    fireEvent.click(newerBtn);

    await act(async () => {
      await Promise.resolve();
    });

    const offsets = mockedListGuestGames.mock.calls.map(([offset]) => offset);
    expect(offsets.every((offset) => offset >= 0)).toBe(true);
  });
});
