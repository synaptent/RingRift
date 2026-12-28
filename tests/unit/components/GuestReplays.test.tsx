import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { GuestReplays } from '../../../src/client/components/GuestReplays';
import {
  listGuestGames,
  type GuestGameSummary,
} from '../../../src/client/services/LocalGameStorage';
import { loadGuestReview } from '../../../src/client/services/gameReview';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({ listGuestGames: jest.fn() }));
jest.mock('../../../src/client/services/gameReview', () => ({ loadGuestReview: jest.fn() }));
jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

describe('guest replay listing', () => {
  const list = jest.mocked(listGuestGames);
  const review = jest.mocked(loadGuestReview);
  const saved = {
    id: 'good',
    boardType: 'hex8',
    numPlayers: 2,
    createdAt: '2026-01-01T00:00:00Z',
    totalMoves: 1,
  };

  beforeEach(() => {
    list.mockReset();
    review.mockReset().mockRejectedValue(new Error('offline'));
  });
  function open() {
    render(<GuestReplays />);
    expect(list).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText('Saved on this device'));
  }

  it('offers a retry if listing stalls and ignores the old results after recovery', async () => {
    jest.useFakeTimers();
    try {
      let finish!: (rows: GuestGameSummary[]) => void;
      list
        .mockReturnValueOnce(
          new Promise((resolve) => {
            finish = resolve;
          })
        )
        .mockResolvedValueOnce([saved]);
      open();
      act(() => jest.advanceTimersByTime(29_999));
      expect(screen.getByText(/Finding saved games/)).toBeVisible();
      act(() => jest.advanceTimersByTime(1));
      expect(screen.getByRole('alert')).toHaveTextContent(/took too long/i);
      expect(list).toHaveBeenCalledTimes(1);

      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      });
      await act(async () => finish([]));
      act(() => jest.advanceTimersByTime(30_000));
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getAllByRole('listitem')).toHaveLength(1);
      expect(list).toHaveBeenCalledTimes(2);
      expect(list).toHaveBeenLastCalledWith(0, 9);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each([1, 0])(
    'rechecks the newest page after an older page disappears (remaining games = %i)',
    async (count) => {
      list
        .mockResolvedValueOnce(Array.from({ length: 9 }, (_, i) => ({ ...saved, id: String(i) })))
        .mockResolvedValueOnce([])
        .mockResolvedValueOnce(count ? [saved] : []);
      open();
      const older = await screen.findByRole('button', { name: 'Older' });
      await act(async () => {
        fireEvent.click(older);
      });
      expect(screen.queryAllByRole('listitem')).toHaveLength(count);
      expect(screen.queryByRole('button', { name: 'Newer' })).toBeNull();
      expect(list.mock.calls).toEqual([
        [0, 9],
        [8, 9],
        [0, 9],
      ]);
      expect(review).not.toHaveBeenCalled();
      if (count) {
        fireEvent.click(within(screen.getByRole('listitem')).getByRole('button'));
        await screen.findByRole('alert');
        expect(review).toHaveBeenCalledWith(saved.id);
      } else {
        expect(screen.getByRole('status')).toHaveTextContent(
          /^No (guest games saved|saved games)/i
        );
      }
    }
  );

  it('ignores an empty older page that arrives after returning to the middle page', async () => {
    const full = Array.from({ length: 9 }, (_, i) => ({ ...saved, id: String(i) }));
    let finish!: (rows: GuestGameSummary[]) => void;
    list
      .mockResolvedValueOnce(full)
      .mockResolvedValueOnce(full)
      .mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        })
      )
      .mockResolvedValueOnce([saved]);
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Older' }));
    await screen.findByRole('list');
    fireEvent.click(screen.getByRole('button', { name: 'Older' }));
    fireEvent.click(screen.getByRole('button', { name: 'Newer' }));
    await screen.findByRole('listitem');
    await act(async () => finish([]));
    expect(screen.getByRole('button', { name: 'Newer' })).toBeEnabled();
    expect(list.mock.calls.map(([offset]) => offset)).toEqual([0, 8, 16, 8]);
  });

  it('retries a failed older page without making the player start over', async () => {
    list
      .mockResolvedValueOnce(Array.from({ length: 9 }, (_, i) => ({ ...saved, id: String(i) })))
      .mockRejectedValueOnce(new Error('Read aborted'))
      .mockResolvedValueOnce([saved]);
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Older' }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/could not open/);
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByRole('listitem')).toBeVisible();
    expect(list.mock.calls).toEqual([
      [0, 9],
      [8, 9],
      [8, 9],
    ]);
    expect(screen.getByRole('button', { name: 'Newer' })).toBeEnabled();
  });

  it('does not let an abandoned deadline fail a newly opened list', async () => {
    jest.useFakeTimers();
    try {
      list.mockReturnValueOnce(new Promise(() => {})).mockReturnValueOnce(new Promise(() => {}));
      open();
      act(() => jest.advanceTimersByTime(20_000));
      fireEvent.click(screen.getByText('Close'));
      fireEvent.click(screen.getByText('Saved on this device'));
      act(() => jest.advanceTimersByTime(10_000));
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getByText(/Finding saved games/)).toBeVisible();
      act(() => jest.advanceTimersByTime(20_000));
      expect(screen.getByRole('alert')).toHaveTextContent(/took too long/i);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each([
    { boardType: { name: 'bad' } },
    { boardType: 'toString' },
    { numPlayers: [] },
    { numPlayers: 5 },
    { totalMoves: { count: 1 } },
    { totalMoves: -1 },
  ])('keeps both a partial summary %j and the healthy save accessible', async (partial) => {
    const damaged = { ...saved, id: 'damaged', ...partial } as GuestGameSummary;
    list.mockResolvedValue([damaged, saved]);
    open();
    const row = await screen.findByRole('button', { name: /^Saved game/ });
    expect(screen.getAllByRole('listitem')).toHaveLength(2);
    fireEvent.click(row);
    expect(await screen.findByRole('alert')).toHaveTextContent('save itself has not changed');
    expect(review).toHaveBeenCalledWith('damaged');
    fireEvent.click(screen.getByText('Back to saves'));
    fireEvent.click(screen.getByRole('button', { name: /^Small hex, 2 players.*1 move$/ }));
    expect(await screen.findByRole('alert')).toHaveTextContent('save itself has not changed');
    expect(review).toHaveBeenLastCalledWith('good');
    expect(list).toHaveBeenCalledTimes(1);
  });

  it('retains the original page boundary with unusable keys and dates', async () => {
    const rows = Array.from({ length: 9 }, (_, index) => ({ ...saved, id: 'item' + index }));
    list
      .mockResolvedValueOnce([
        { ...saved, id: '' },
        { ...saved, createdAt: 'bad' },
        ...rows.slice(2),
      ])
      .mockResolvedValueOnce(rows.slice(8));
    open();
    const items = await screen.findAllByRole('listitem');
    expect(items).toHaveLength(8);
    expect(items[0]).toHaveTextContent('This save cannot be opened.');
    expect(items[0].querySelector('button')).toBeNull();
    expect(items[1]).toHaveTextContent(/date not known/i);
    expect(screen.queryByText(/Invalid Date|undefined/)).toBeNull();
    fireEvent.click(screen.getByText('Older'));
    await screen.findByRole('listitem');
    expect(list).toHaveBeenNthCalledWith(1, 0, 9);
    expect(list).toHaveBeenNthCalledWith(2, 8, 9);
    fireEvent.click(screen.getByRole('button', { name: /^Small hex/ }));
    expect(await screen.findByRole('alert')).toHaveTextContent('save itself has not changed');
    expect(review).toHaveBeenCalledWith('item8');
  });

  it('still reports a read failure, separate from an empty list', async () => {
    list.mockRejectedValueOnce(new Error('Storage unavailable')).mockResolvedValueOnce([]);
    open();
    expect(await screen.findByRole('alert')).toHaveTextContent('could not open');
    fireEvent.click(screen.getByText('Close'));
    fireEvent.click(screen.getByText('Saved on this device'));
    expect(await screen.findByText(/No saved games yet/)).toBeVisible();
  });
});
