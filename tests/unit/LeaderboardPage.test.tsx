import React from 'react';
import { act, render, screen, waitFor, fireEvent } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';

// Mock the API
const mockGetLeaderboard = jest.fn();
jest.mock('../../src/client/services/api', () => ({
  userApi: {
    getLeaderboard: (...args: unknown[]) => mockGetLeaderboard(...args),
    searchUsers: jest.fn().mockResolvedValue({ users: [] }),
  },
}));

// Mock useDocumentTitle
jest.mock('../../src/client/hooks/useDocumentTitle', () => ({
  useDocumentTitle: jest.fn(),
}));

// Import after mocks
import LeaderboardPage, {
  leaderboardUsersFromResponse,
} from '../../src/client/pages/LeaderboardPage';
import { userApi } from '../../src/client/services/api';

describe('LeaderboardPage', () => {
  const mockUsers = [
    {
      id: 'user1',
      username: 'TopPlayer',
      rating: 2100,
      gamesPlayed: 100,
      gamesWon: 75,
    },
    {
      id: 'user2',
      username: 'SecondBest',
      rating: 1950,
      gamesPlayed: 80,
      gamesWon: 52,
    },
    {
      id: 'user3',
      username: 'Newcomer',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
    },
  ];

  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('shows loading skeleton while fetching data', () => {
    mockGetLeaderboard.mockReturnValue(new Promise(() => {})); // Never resolves

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    // LeaderboardSkeleton renders pulse placeholders
    expect(document.querySelector('.animate-pulse')).toBeInTheDocument();
  });

  it('displays leaderboard data after successful fetch', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('TopPlayer')).toBeInTheDocument();
    });

    expect(screen.getByText('SecondBest')).toBeInTheDocument();
    expect(screen.getByText('Newcomer')).toBeInTheDocument();
  });

  it('displays ratings for each user', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('2100')).toBeInTheDocument();
    });

    expect(screen.getByText('1950')).toBeInTheDocument();
    expect(screen.getByText('1200')).toBeInTheDocument();
  });

  it('calculates and displays win rates correctly', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      // TopPlayer: 75/100 = 75%
      expect(screen.getByText('75%')).toBeInTheDocument();
    });

    // SecondBest: 52/80 = 65%
    expect(screen.getByText('65%')).toBeInTheDocument();
    // Newcomer: 0/0 = 0%
    expect(screen.getByText('0%')).toBeInTheDocument();
  });

  it('displays games played for each user', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('100')).toBeInTheDocument();
    });

    expect(screen.getByText('80')).toBeInTheDocument();
  });

  it('displays error message when fetch fails', async () => {
    const consoleSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    mockGetLeaderboard.mockRejectedValue(new Error('Network error'));

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('Failed to load leaderboard data')).toBeInTheDocument();
    });

    expect(consoleSpy).toHaveBeenCalled();
    consoleSpy.mockRestore();
  });

  describe('leaderboard load recovery', () => {
    beforeEach(() => {
      jest.spyOn(console, 'error').mockImplementation(() => {});
    });
    afterEach(() => {
      jest.restoreAllMocks();
    });

    const retry = () => screen.getByRole('button', { name: 'Try Again' });
    const expectLoaded = () => {
      expect(screen.queryByText('Failed to load leaderboard data')).not.toBeInTheDocument();
      expect(screen.getByText('TopPlayer')).toBeInTheDocument();
    };

    it.each([1, 2])(
      'shows the rankings after %i failed attempts and a successful retry',
      async (attempts) => {
        for (let i = 0; i < attempts; i++) {
          mockGetLeaderboard.mockRejectedValueOnce(new Error('unavailable'));
        }
        mockGetLeaderboard.mockResolvedValueOnce({ users: mockUsers });
        await act(async () => {
          render(
            <MemoryRouter>
              <LeaderboardPage />
            </MemoryRouter>
          );
        });
        for (let i = 0; i < attempts; i++) {
          expect(screen.getByText('Failed to load leaderboard data')).toBeInTheDocument();
          await act(async () => {
            fireEvent.click(retry());
          });
        }
        expect(mockGetLeaderboard).toHaveBeenCalledTimes(attempts + 1);
        expectLoaded();
      }
    );

    const pendingLoad = () => {
      let resolve!: (result: { users: typeof mockUsers }) => void;
      let reject!: (reason: Error) => void;
      mockGetLeaderboard.mockReturnValueOnce(
        new Promise<{ users: typeof mockUsers }>((ok, fail) => {
          resolve = ok;
          reject = fail;
        })
      );
      return {
        success: () => resolve({ users: mockUsers }),
        failure: () => reject(new Error('server unavailable')),
      };
    };

    it('offers retry after a stalled load and ignores its late result', async () => {
      jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
      try {
        const old = pendingLoad();
        render(
          <MemoryRouter>
            <LeaderboardPage />
          </MemoryRouter>
        );
        await act(async () => jest.advanceTimersByTimeAsync(14_999));
        expect(document.querySelector('.animate-pulse')).toBeInTheDocument();
        await act(async () => jest.advanceTimersByTimeAsync(1));
        expect(screen.getByText('Failed to load leaderboard data')).toBeInTheDocument();
        expect(mockGetLeaderboard.mock.calls[0][1].aborted).toBe(true);
        mockGetLeaderboard.mockResolvedValueOnce({ users: mockUsers.slice(1) });
        await act(async () => {
          fireEvent.click(retry());
        });
        expect(mockGetLeaderboard.mock.calls[1][1].aborted).toBe(false);
        await act(async () => {
          old.success();
        });
        expect(screen.getByText('SecondBest')).toBeInTheDocument();
        expect(screen.queryByText('TopPlayer')).not.toBeInTheDocument();
        expect(jest.getTimerCount()).toBe(0);
      } finally {
        jest.useRealTimers();
      }
    });

    it('aborts only retired loads on StrictMode cleanup and unmount', async () => {
      pendingLoad();
      pendingLoad();
      const view = render(
        <React.StrictMode>
          <MemoryRouter>
            <LeaderboardPage />
          </MemoryRouter>
        </React.StrictMode>
      );
      expect(mockGetLeaderboard.mock.calls.map(([, signal]) => signal?.aborted)).toEqual([
        true,
        false,
      ]);
      await act(async () => {
        view.unmount();
      });
      expect(mockGetLeaderboard.mock.calls[1][1].aborted).toBe(true);
      expect(console.error).not.toHaveBeenCalledWith(
        'Failed to fetch leaderboard:',
        expect.anything()
      );
    });

    const overlappingLoads = () => {
      const discarded = pendingLoad();
      const current = pendingLoad();
      render(
        <React.StrictMode>
          <MemoryRouter>
            <LeaderboardPage />
          </MemoryRouter>
        </React.StrictMode>
      );
      expect(mockGetLeaderboard).toHaveBeenCalledTimes(2);
      return { discarded, current };
    };

    it.each(['success', 'failure'] as const)(
      'keeps loading when the discarded request finishes first (%s)',
      async (outcome) => {
        const { discarded, current } = overlappingLoads();
        await act(async () => {
          discarded[outcome]();
        });
        expect(document.querySelector('.animate-pulse')).toBeInTheDocument();
        await act(async () => {
          current.success();
        });
        expectLoaded();
      }
    );

    it('ignores a discarded failure after the current load succeeds', async () => {
      const { discarded, current } = overlappingLoads();
      await act(async () => {
        current.success();
      });
      expectLoaded();
      await act(async () => {
        discarded.failure();
      });
      expectLoaded();
      expect(console.error).not.toHaveBeenCalledWith(
        'Failed to fetch leaderboard:',
        expect.anything()
      );
    });

    it('keeps retry available when an old success follows the current failure', async () => {
      const { discarded, current } = overlappingLoads();
      await act(async () => {
        current.failure();
      });
      await act(async () => {
        discarded.success();
      });
      expect(retry()).toBeInTheDocument();
      expect(screen.queryByText('TopPlayer')).not.toBeInTheDocument();
    });
  });

  it('renders page header with title', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Leaderboard/i })).toBeInTheDocument();
    });

    expect(screen.getByText('Top players ranked by rating')).toBeInTheDocument();
  });

  it('renders table headers correctly', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('Rank')).toBeInTheDocument();
    });

    expect(screen.getByText('Player')).toBeInTheDocument();
    expect(screen.getByText('Rating')).toBeInTheDocument();
    expect(screen.getByText('Win Rate')).toBeInTheDocument();
    expect(screen.getByText('Games')).toBeInTheDocument();
  });

  it('displays correct rank numbers', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('TopPlayer')).toBeInTheDocument();
    });

    // Ranks 1, 2, 3 should be shown
    const rows = screen.getAllByRole('row');
    // First row is header, subsequent rows are data
    expect(rows[1]).toHaveTextContent('1');
    expect(rows[2]).toHaveTextContent('2');
    expect(rows[3]).toHaveTextContent('3');
  });

  it('calls getLeaderboard with limit of 50', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: [] });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(mockGetLeaderboard).toHaveBeenCalledWith({ limit: 50 }, expect.any(AbortSignal));
    });
  });

  it('handles empty leaderboard gracefully', async () => {
    mockGetLeaderboard.mockResolvedValue({ users: [] });

    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole('table')).toBeInTheDocument();
    });

    // Table should exist with header row + empty state row
    const rows = screen.getAllByRole('row');
    expect(rows).toHaveLength(2); // Header row + "No players yet" row
  });

  describe('response shapes', () => {
    const renderPage = () =>
      render(
        <MemoryRouter>
          <LeaderboardPage />
        </MemoryRouter>
      );

    it('renders players from the real server payload', async () => {
      mockGetLeaderboard.mockResolvedValue({
        users: mockUsers,
        filters: { boardType: 'all', timePeriod: 'all' },
        pagination: { total: 3, limit: 50, offset: 0, hasMore: false },
      });
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('TopPlayer')).toBeInTheDocument();
      });
      expect(screen.getByText('SecondBest')).toBeInTheDocument();
    });

    it('shows no players when the reply is still wrapped in the envelope', async () => {
      mockGetLeaderboard.mockResolvedValue({ success: true, data: { users: mockUsers } });
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('No players yet')).toBeInTheDocument();
      });
      expect(screen.queryByText('TopPlayer')).not.toBeInTheDocument();
    });

    it.each([
      ['empty data', { success: true, data: {} }],
      ['empty object', {}],
      ['null', null],
      ['non-array users', { users: 'x' }],
    ])('shows the empty state for %s', async (_name, payload) => {
      mockGetLeaderboard.mockResolvedValue(payload);
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('No players yet')).toBeInTheDocument();
      });
    });

    it('limits the search input to the server maximum of 50 characters', async () => {
      mockGetLeaderboard.mockResolvedValue({ users: [] });
      renderPage();
      const input = await screen.findByPlaceholderText('Search players...');
      expect(input).toHaveAttribute('maxlength', '50');
    });
  });

  describe('search outcomes', () => {
    const mockSearchUsers = userApi.searchUsers as jest.Mock;

    const renderAndType = async (text: string) => {
      mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
      render(
        <MemoryRouter>
          <LeaderboardPage />
        </MemoryRouter>
      );
      const input = await screen.findByPlaceholderText('Search players...');
      fireEvent.change(input, { target: { value: text } });
      return input;
    };

    beforeEach(() => {
      jest.useFakeTimers();
    });

    afterEach(() => {
      jest.useRealTimers();
    });

    describe('overlapping searches', () => {
      const advanceSearch = async () => {
        await act(async () => {
          jest.advanceTimersByTime(300);
        });
      };

      it('bounds the actual search after the debounce and lets the viewer search again', async () => {
        mockSearchUsers.mockReturnValueOnce(new Promise(() => {}));
        const input = await renderAndType('first');
        await advanceSearch();
        await act(async () => jest.advanceTimersByTimeAsync(14_999));
        expect(screen.getByRole('status', { name: 'Loading' })).toBeInTheDocument();
        await act(async () => jest.advanceTimersByTimeAsync(1));
        expect(screen.getByRole('alert')).toHaveTextContent('Search failed. Please try again.');
        expect(mockSearchUsers.mock.calls[0][2].aborted).toBe(true);
        expect(screen.getByText('TopPlayer')).toBeInTheDocument();
        mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
        fireEvent.change(input, { target: { value: 'second' } });
        await advanceSearch();
        expect(screen.getByText('1 player found')).toBeInTheDocument();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      });

      it.each(['second', 'a', ''])(
        'cancels an active search immediately on change to "%s"',
        async (value) => {
          mockSearchUsers.mockReturnValueOnce(new Promise(() => {}));
          const input = await renderAndType('first');
          await advanceSearch();
          const signal = mockSearchUsers.mock.calls[0][2];
          expect(signal?.aborted).toBe(false);
          await act(async () => {
            fireEvent.change(input, { target: { value } });
          });
          expect(signal.aborted).toBe(true);
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        }
      );

      it('cancels the current search when leaving the page', async () => {
        mockSearchUsers.mockReturnValueOnce(new Promise(() => {}));
        mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
        const view = render(
          <MemoryRouter>
            <LeaderboardPage />
          </MemoryRouter>
        );
        const input = await screen.findByPlaceholderText('Search players...');
        fireEvent.change(input, { target: { value: 'first' } });
        await advanceSearch();
        view.unmount();
        expect(mockSearchUsers.mock.calls[0][2]?.aborted).toBe(true);
      });

      const startSearch = async () => {
        let resolve!: (result: { users: typeof mockUsers }) => void;
        let reject!: (reason: Error) => void;
        const pending = new Promise<{ users: typeof mockUsers }>((ok, fail) => {
          resolve = ok;
          reject = fail;
        });
        mockSearchUsers.mockReturnValueOnce(pending);
        const input = await renderAndType('first');
        await advanceSearch();
        expect(mockSearchUsers).toHaveBeenCalledWith('first', 10, expect.any(AbortSignal));
        return {
          change: (value: string) => fireEvent.change(input, { target: { value } }),
          succeed: () => resolve({ users: [{ ...mockUsers[0], username: 'OldMatch' }] }),
          fail: () => reject(new Error('superseded request')),
        };
      };

      it.each(['succeed', 'fail'] as const)(
        'keeps the latest matches when the old request settles (%s)',
        async (outcome) => {
          const first = await startSearch();
          mockSearchUsers.mockResolvedValueOnce({
            users: [{ ...mockUsers[0], username: 'NewMatch' }],
          });
          first.change('second');
          await advanceSearch();
          expect(screen.getByText('NewMatch')).toBeInTheDocument();
          await act(async () => {
            first[outcome]();
          });
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          expect(screen.getByText('NewMatch')).toBeInTheDocument();
        }
      );

      it.each(['', 'a'])('keeps the rankings after shortening the input to "%s"', async (value) => {
        const first = await startSearch();
        first.change(value);
        await act(async () => {
          first.succeed();
        });
        expect(screen.getByText('TopPlayer')).toBeInTheDocument();
        expect(screen.queryByText('OldMatch')).not.toBeInTheDocument();
      });

      it('keeps the spinner during the new debounce when an earlier reply arrives', async () => {
        const first = await startSearch();
        first.change('second');
        await act(async () => {
          first.succeed();
        });
        expect(screen.getByRole('status', { name: 'Loading' })).toBeInTheDocument();
        expect(screen.queryByText('OldMatch')).not.toBeInTheDocument();
        await advanceSearch();
        expect(screen.queryByRole('status', { name: 'Loading' })).not.toBeInTheDocument();
      });

      it('removes already displayed matches when the query changes', async () => {
        const first = await startSearch();
        await act(async () => {
          first.succeed();
        });
        expect(screen.getByText('OldMatch')).toBeInTheDocument();
        first.change('second');
        expect(screen.queryByText('OldMatch')).not.toBeInTheDocument();
        expect(screen.queryByText('1 player found')).not.toBeInTheDocument();
      });
    });

    it('says the search failed, not "No players found", when the search request fails', async () => {
      mockSearchUsers.mockRejectedValueOnce(new Error('Network error'));
      await renderAndType('ab');

      expect(await screen.findByText('Search failed. Please try again.')).toBeInTheDocument();
      expect(screen.queryByText('No players found')).not.toBeInTheDocument();
      expect(screen.queryByText('No players match your search')).not.toBeInTheDocument();
      // the leaderboard list itself stays
      expect(screen.getByText('TopPlayer')).toBeInTheDocument();
    });

    it('still says "No players found" for a successful empty search', async () => {
      mockSearchUsers.mockResolvedValueOnce({ users: [] });
      await renderAndType('zz');

      expect(await screen.findByText('No players found')).toBeInTheDocument();
      expect(screen.queryByText('Search failed. Please try again.')).not.toBeInTheDocument();
    });

    it('clears the failure message when the user types again and the search succeeds', async () => {
      mockSearchUsers.mockRejectedValueOnce(new Error('Network error'));
      const input = await renderAndType('ab');
      await screen.findByText('Search failed. Please try again.');

      mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[0]] });
      fireEvent.change(input, { target: { value: 'abc' } });

      expect(screen.queryByText('Search failed. Please try again.')).not.toBeInTheDocument();
      expect(await screen.findByText('1 player found')).toBeInTheDocument();
    });

    it('clears the failure message when the query is shortened below two characters', async () => {
      mockSearchUsers.mockRejectedValueOnce(new Error('Network error'));
      const input = await renderAndType('ab');
      await screen.findByText('Search failed. Please try again.');

      fireEvent.change(input, { target: { value: 'a' } });

      expect(screen.queryByText('Search failed. Please try again.')).not.toBeInTheDocument();
      expect(screen.queryByText('No players found')).not.toBeInTheDocument();
    });
  });

  describe('leaderboardUsersFromResponse', () => {
    it('reads users from the payload', () => {
      expect(leaderboardUsersFromResponse({ users: mockUsers })).toEqual(mockUsers);
    });

    it.each([
      ['empty data', { success: true, data: {} }],
      ['empty object', {}],
      ['null', null],
      ['undefined', undefined],
      ['a string', 'x'],
      ['the envelope', { success: true, data: { users: mockUsers } }],
      ['non-array users', { users: 'x' }],
    ])('returns an empty array for %s', (_name, payload) => {
      expect(leaderboardUsersFromResponse(payload)).toEqual([]);
    });
  });
});
