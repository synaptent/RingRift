import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { CellInfoToast } from '../../../src/client/components/CellInfoToast';
import { GameFilters } from '../../../src/client/components/ReplayPanel/GameFilters';

describe('CellInfoToast and GameFilters edge cases', () => {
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
});
