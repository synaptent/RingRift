import React from 'react';
import { act, render, screen, waitFor, fireEvent } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';

let mockViewer = { id: 'viewer' };
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockViewer }),
}));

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

    describe('keyboard retry', () => {
      const loadFailure = async () => {
        mockGetLeaderboard.mockRejectedValueOnce(new Error('network failure'));
        render(
          <MemoryRouter>
            <button>Menu</button>
            <LeaderboardPage />
          </MemoryRouter>
        );
        const button = await screen.findByRole('button', { name: 'Try Again' });
        expect(button).not.toHaveFocus();
        button.focus();
        return button;
      };

      it('retains a single focused retry through a slow read and a second failure', async () => {
        const viewer = userEvent.setup();
        const button = await loadFailure();
        const next = pendingLoad();
        await viewer.keyboard('{Enter}');
        expect(button).toHaveFocus();
        expect(button).toHaveAttribute('aria-disabled', 'true');
        expect(screen.getByRole('status', { name: 'Leaderboard' })).toHaveTextContent(
          'Loading leaderboard'
        );
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        await viewer.keyboard('{Enter} ');
        fireEvent.click(button);
        expect(mockGetLeaderboard).toHaveBeenCalledTimes(2);
        await act(async () => next.failure());
        expect(retry()).toHaveFocus();
        expect(retry()).not.toHaveAttribute('aria-disabled', 'true');
        expect(screen.getByRole('alert')).toHaveTextContent('Failed to load leaderboard data');
        expect(fireEvent.keyDown(retry(), { key: 'Enter', repeat: true })).toBe(false);

        mockGetLeaderboard.mockResolvedValueOnce({ users: mockUsers });
        await viewer.keyboard('{Enter}');
        expectLoaded();
        expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
        await viewer.tab();
        expect(screen.getByRole('textbox')).toHaveFocus();
      });

      it('lands on the leaderboard heading when the retry immediately succeeds', async () => {
        const button = await loadFailure();
        mockGetLeaderboard.mockResolvedValueOnce({ users: [] });
        fireEvent.click(button);
        expect(await screen.findByText('No players yet')).toBeInTheDocument();
        expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
      });

      it.each(['success', 'failure'] as const)(
        'respects focus moved outside during retry on %s',
        async (outcome) => {
          const button = await loadFailure();
          const next = pendingLoad();
          fireEvent.click(button);
          const menu = screen.getByText('Menu');
          menu.focus();
          await act(async () => next[outcome]());
          expect(menu).toHaveFocus();
        }
      );

      it('does not take focus on initial success', async () => {
        mockGetLeaderboard.mockResolvedValueOnce({ users: mockUsers });
        render(
          <MemoryRouter>
            <LeaderboardPage />
          </MemoryRouter>
        );
        expect(await screen.findByRole('heading', { level: 1 })).not.toHaveFocus();
        expect(document.body).toHaveFocus();
      });
    });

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
      expect(screen.getByRole('columnheader', { name: 'Rank' })).toBeInTheDocument();
    });

    expect(screen.getByRole('columnheader', { name: 'Player' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Rating' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Win Rate' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Games' })).toBeInTheDocument();
  });

  it('keeps one full-length profile link and labels every mobile stat without repeating it to readers', async () => {
    const username = 'W'.repeat(32);
    mockGetLeaderboard.mockResolvedValue({ users: [{ ...mockUsers[0], username }] });
    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    const row = await screen.findByRole('row', { name: /WWW/ });
    expect(screen.getAllByRole('link')).toHaveLength(1);
    expect(screen.getByRole('link', { name: username })).toHaveAttribute('href', '/player/user1');
    const cells = row.querySelectorAll('td');
    expect(cells).toHaveLength(5);
    for (const [index, label, value] of [
      [2, 'Rating', '2100'],
      [3, 'Win Rate', '75%'],
      [4, 'Games', '100'],
    ] as const) {
      expect(cells[index].querySelector('[aria-hidden="true"]')).toHaveTextContent(label);
      expect(cells[index]).toHaveAccessibleName(value);
    }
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

    it.each([
      ['absent rating', { rating: null }, ['Unavailable', '75%', '100']],
      ['default rating', { rating: 1500 }, ['1500', '75%', '100']],
      ['missing wins', { gamesWon: undefined }, ['2100', 'Unavailable', '100']],
      ['negative wins', { gamesWon: -1 }, ['2100', 'Unavailable', '100']],
      ['partial wins', { gamesWon: 1.9 }, ['2100', 'Unavailable', '100']],
      ['extra wins', { gamesWon: 101 }, ['2100', 'Unavailable', '100']],
      ['bad total', { gamesPlayed: '100' }, ['2100', 'Unavailable', 'Unavailable']],
      ['partial total', { gamesPlayed: 100.9 }, ['2100', 'Unavailable', 'Unavailable']],
      ['zeroes', { rating: 0, gamesWon: 0, gamesPlayed: 0 }, ['0', '0%', '0']],
      ['near-perfect record', { gamesWon: 200, gamesPlayed: 201 }, ['2100', '99.5%', '201']],
      ['one win', { gamesWon: 1, gamesPlayed: 3 }, ['2100', '33.33%', '3']],
    ] as const)(
      'renders only supported statistics for %s without changing ranks',
      async (_, stats, expected) => {
        mockGetLeaderboard.mockResolvedValue({
          users: [{ ...mockUsers[0], ...stats }, mockUsers[1]],
        });
        renderPage();

        const row = await screen.findByRole('row', { name: /TopPlayer/ });
        const cells = row.querySelectorAll('td');
        expect(cells[0]).toHaveAccessibleName('1');
        expected.forEach((value, index) => {
          expect(cells[index + 2]).toHaveAccessibleName(value);
        });
        expect(
          screen.getByRole('row', { name: /SecondBest/ }).querySelector('td')
        ).toHaveAccessibleName('2');
      }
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

    it.each([
      ['empty data', { success: true, data: {} }],
      ['empty object', {}],
      ['null', null],
      ['non-array users', { users: 'x' }],
      ['wrapped payload', { success: true, data: { users: mockUsers } }],
      ['missing player', { users: [mockUsers[0], null, mockUsers[2]] }],
      ['duplicate id', { users: [mockUsers[0], mockUsers[0]] }],
      ['wrong profile URL', { users: [{ ...mockUsers[0], id: '../profile' }] }],
      ['missing name', { users: [{ ...mockUsers[0], username: {} }] }],
    ])(
      'offers retry instead of claiming empty or renumbering a broken ranking for %s',
      async (_name, payload) => {
        mockGetLeaderboard.mockResolvedValue(payload);
        await act(async () => {
          renderPage();
        });
        expect(screen.queryByText('No players yet')).not.toBeInTheDocument();
        expect(screen.queryByText('TopPlayer')).not.toBeInTheDocument();
        expect(screen.getByRole('alert')).toHaveTextContent('Failed to load leaderboard data');
        mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
        fireEvent.click(screen.getByRole('button', { name: 'Try Again' }));
        expect(await screen.findByText('TopPlayer')).toBeInTheDocument();
        expect(screen.getByText('Newcomer')).toBeInTheDocument();
        expect(mockGetLeaderboard).toHaveBeenCalledTimes(2);
      }
    );

    it('reserves the empty ranking message for a real empty array', async () => {
      mockGetLeaderboard.mockResolvedValueOnce({ users: [] });
      renderPage();
      expect(await screen.findByText('No players yet')).toBeVisible();
      expect(screen.queryByRole('alert')).toBeNull();
    });

    it('limits the search input to the server maximum of 50 characters', async () => {
      mockGetLeaderboard.mockResolvedValue({ users: [] });
      renderPage();
      const input = await screen.findByPlaceholderText('Search players...');
      expect(input).toHaveAttribute('maxlength', '50');
    });
  });

  it('tabs straight to each ranked profile and back without stopping on inert rows', async () => {
    const viewer = userEvent.setup();
    mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
    render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );
    const input = await screen.findByRole('textbox', { name: 'Search players' });
    input.focus();
    for (const { username } of mockUsers) {
      await viewer.tab();
      expect(screen.getByRole('link', { name: username })).toHaveFocus();
    }
    await viewer.tab({ shift: true });
    expect(screen.getByRole('link', { name: 'SecondBest' })).toHaveFocus();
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

    describe('returning from a profile', () => {
      function Profile() {
        const go = useNavigate();
        const location = useLocation();
        return (
          <>
            <p>{location.pathname + location.search + location.hash}</p>
            <button onClick={() => go(-1)}>Return</button>
            <Link to="/">Start over</Link>
          </>
        );
      }

      const settle = async () => {
        await act(async () => {
          jest.advanceTimersByTime(300);
        });
      };

      async function visit(search = true) {
        mockViewer = { id: 'viewer' };
        mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
        mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
        render(
          <React.StrictMode>
            <MemoryRouter>
              <button>Menu</button>
              <Routes>
                <Route path="/" element={<LeaderboardPage />} />
                <Route path="/player/user2" element={<Profile />} />
              </Routes>
            </MemoryRouter>
          </React.StrictMode>
        );
        const input = await screen.findByRole('textbox');
        if (search) {
          fireEvent.change(input, { target: { value: '  Second  ' } });
          await settle();
        }
        fireEvent.click(await screen.findByRole('link', { name: 'SecondBest' }));
        expect(await screen.findByText('/player/user2')).toBeInTheDocument();
      }

      afterEach(() => {
        mockSearchUsers.mockReset().mockResolvedValue({ users: [] });
        mockViewer = { id: 'viewer' };
      });

      it.each(['slow', 'malformed'] as const)(
        'reopens a search when rankings are %s',
        async (outcome) => {
          await visit();
          if (outcome === 'slow') mockGetLeaderboard.mockReturnValue(new Promise(() => {}));
          else mockGetLeaderboard.mockResolvedValue({ users: [null] });
          mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
          fireEvent.click(screen.getByText('Return'));
          await act(async () => {});
          await settle();
          expect(screen.getByRole('link', { name: 'SecondBest' })).toHaveFocus();
          expect(screen.getByRole('textbox')).toHaveValue('  Second  ');
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          expect(screen.queryByText('Try Again')).not.toBeInTheDocument();
          const search = screen.getByRole('textbox');
          fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
          expect(screen.getByRole('textbox')).toBe(search);
          expect(search).toHaveFocus();
          if (outcome === 'slow')
            expect(document.querySelector('.animate-pulse')).toBeInTheDocument();
          else
            expect(screen.getByRole('alert')).toHaveTextContent('Failed to load leaderboard data');
        }
      );

      it.each(['success', 'malformed'] as const)(
        'keeps search usable before and after a late ranking %s',
        async (outcome) => {
          let finish!: (data: unknown) => void;
          mockGetLeaderboard.mockReturnValueOnce(
            new Promise((resolve) => {
              finish = resolve;
            })
          );
          mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
          render(
            <MemoryRouter>
              <LeaderboardPage />
            </MemoryRouter>
          );
          const input = screen.getByRole('textbox', { name: 'Search players' });
          expect(document.querySelector('.animate-pulse')).toBeInTheDocument();
          fireEvent.change(input, { target: { value: 'second' } });
          await settle();
          const link = screen.getByRole('link', { name: 'SecondBest' });
          link.focus();
          await act(async () => finish(outcome === 'success' ? { users: mockUsers } : {}));
          expect(link).toHaveFocus();
          expect(screen.queryByText('TopPlayer')).not.toBeInTheDocument();
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          expect(screen.getByRole('status')).toHaveTextContent('1 player found');
          fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
          expect(input).toHaveFocus();
          if (outcome === 'success') expect(screen.getByText('TopPlayer')).toBeInTheDocument();
          else
            expect(screen.getByRole('alert')).toHaveTextContent('Failed to load leaderboard data');
          expect(mockGetLeaderboard).toHaveBeenCalledTimes(1);
        }
      );

      it('lets a confirmed empty search hide an unavailable ranking until Clear', async () => {
        mockGetLeaderboard.mockResolvedValueOnce({ users: [null] });
        mockSearchUsers.mockResolvedValueOnce({ users: [] });
        render(
          <MemoryRouter>
            <LeaderboardPage />
          </MemoryRouter>
        );
        await screen.findByRole('alert');
        const input = screen.getByRole('textbox');
        fireEvent.change(input, { target: { value: 'absent' } });
        await settle();
        expect(screen.getByText('No players match your search')).toBeVisible();
        expect(screen.queryByRole('alert')).toBeNull();
        fireEvent.keyDown(input, { key: 'Escape' });
        expect(screen.getByRole('button', { name: 'Try Again' })).toBeVisible();
        expect(screen.queryByText('No players yet')).toBeNull();
      });

      it('restores focus on the same ranked player even when their rank changes', async () => {
        await visit(false);
        mockGetLeaderboard.mockResolvedValue({ users: [mockUsers[1], mockUsers[0]] });
        fireEvent.click(screen.getByText('Return'));
        expect(await screen.findByRole('link', { name: 'SecondBest' })).toHaveFocus();
        expect(mockSearchUsers).not.toHaveBeenCalled();
      });

      it('refreshes the query and focuses the same player by ID on Back', async () => {
        await visit();
        mockSearchUsers.mockResolvedValueOnce({
          users: [{ ...mockUsers[1], username: 'SecondNow' }],
        });
        fireEvent.click(screen.getByText('Return'));
        expect(await screen.findByRole('textbox')).toHaveValue('  Second  ');
        await settle();
        expect(mockSearchUsers).toHaveBeenCalledTimes(2);
        expect(mockSearchUsers).toHaveBeenLastCalledWith('Second', 10, expect.any(AbortSignal));
        expect(screen.getByRole('link', { name: 'SecondNow' })).toHaveFocus();
        expect(screen.queryByText('SecondBest')).not.toBeInTheDocument();
      });

      it('returns to the field if the matching player disappeared', async () => {
        await visit();
        mockSearchUsers.mockResolvedValueOnce({ users: [] });
        fireEvent.click(screen.getByText('Return'));
        const field = await screen.findByRole('textbox');
        await settle();
        expect(field).toHaveFocus();
        expect(screen.getByText('No players match your search')).toBeInTheDocument();
      });

      it('does not move focus away from another control while refreshing', async () => {
        await visit();
        mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
        fireEvent.click(screen.getByText('Return'));
        await screen.findByRole('textbox');
        const menu = screen.getByText('Menu');
        menu.focus();
        await settle();
        expect(mockSearchUsers).toHaveBeenCalledTimes(2);
        expect(menu).toHaveFocus();
      });

      it('drops the restored request if the player clears it before debounce', async () => {
        await visit();
        fireEvent.click(screen.getByText('Return'));
        fireEvent.click(await screen.findByRole('button', { name: 'Clear search' }));
        await settle();
        expect(mockSearchUsers).toHaveBeenCalledTimes(1);
        expect(screen.getByRole('textbox')).toHaveValue('');
        expect(screen.getByRole('textbox')).toHaveFocus();
      });

      it.each(['new sign-in', 'new visit'])(
        'forgets the previous search on a %s',
        async (reason) => {
          await visit();
          if (reason === 'new sign-in') mockViewer = { id: 'viewer' };
          fireEvent.click(screen.getByText(reason === 'new visit' ? 'Start over' : 'Return'));
          expect(await screen.findByRole('textbox')).toHaveValue('');
          await settle();
          expect(mockSearchUsers).toHaveBeenCalledTimes(1);
        }
      );
    });

    it('keeps the search box named after typing', async () => {
      const input = await renderAndType('a');
      expect(screen.getByRole('textbox', { name: 'Search players' })).toBe(input);
    });

    it('explains a short query and clears that hint without searching blank input', async () => {
      const input = await renderAndType('  a ');
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(screen.getByRole('status')).toHaveTextContent('Type at least 2 characters to search.');
      expect(input).toHaveAccessibleDescription('Type at least 2 characters to search.');
      expect(screen.getByRole('table', { name: 'Leaderboard' })).toBeVisible();
      fireEvent.change(input, { target: { value: '   ' } });
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(screen.getByRole('status')).toBeEmptyDOMElement();
      expect(input).not.toHaveAccessibleDescription();
      expect(mockSearchUsers).not.toHaveBeenCalled();
    });

    it('identifies the search limit without implying the server counted every match', async () => {
      const users = Array.from({ length: 10 }, (_, i) => ({
        ...mockUsers[0],
        id: 'id' + i,
        username: 'Player' + i,
        rating: 2000 - i,
      }));
      mockSearchUsers.mockResolvedValueOnce({ users });
      const input = await renderAndType('play');
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(mockSearchUsers).toHaveBeenCalledWith('play', 10, expect.any(AbortSignal));
      expect(screen.getAllByRole('link')).toHaveLength(10);
      expect(screen.getByRole('status')).toHaveTextContent('Showing the top 10 matches by rating.');
      expect(screen.queryByText('10 players found')).not.toBeInTheDocument();
      mockSearchUsers.mockResolvedValueOnce({ users: users.slice(0, 1) });
      fireEvent.change(input, { target: { value: 'Player0' } });
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(screen.getByRole('status')).toHaveTextContent('1 player found');
      expect(screen.queryByText(/top 10 matches/)).not.toBeInTheDocument();
    });

    it('updates one live result count across searches and clears it with the query', async () => {
      const input = await renderAndType(' ');
      const status = screen.getByRole('status');
      expect(status).toBeEmptyDOMElement();

      for (const [query, users, result] of [
        ['absent', [], 'No players found'],
        ['player', mockUsers, '3 players found'],
        ['top', [mockUsers[0]], '1 player found'],
      ] as const) {
        mockSearchUsers.mockResolvedValueOnce({ users });
        fireEvent.change(input, { target: { value: query } });
        expect(status).toBeEmptyDOMElement();
        await act(async () => {
          jest.advanceTimersByTime(300);
        });
        expect(screen.getByRole('status')).toBe(status);
        expect(status).toHaveTextContent(result);
      }

      fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
      expect(status).toBeEmptyDOMElement();
      expect(screen.getByRole('columnheader', { name: 'Rank' })).toBeInTheDocument();
    });

    it('cannot open an unrelated ranking by keyboard during the search debounce', async () => {
      const viewer = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
      const input = await renderAndType('a');
      await screen.findByText('TopPlayer');
      input.focus();
      fireEvent.change(input, { target: { value: 'second' } });
      await viewer.tab();
      expect(screen.getByRole('button', { name: 'Clear search' })).toHaveFocus();
      await viewer.tab();
      expect(document.activeElement?.tagName).not.toBe('A');
      expect(screen.queryByRole('link')).toBeNull();
      expect(mockSearchUsers).not.toHaveBeenCalled();
    });

    it('does not present ranking rows as results while a replacement search is pending', async () => {
      mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
      const input = await renderAndType('second');
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(screen.getByText('SecondBest')).toBeVisible();
      mockSearchUsers.mockReturnValueOnce(new Promise(() => {}));
      fireEvent.change(input, { target: { value: 'another' } });
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(screen.queryByText('TopPlayer')).toBeNull();
      expect(screen.queryByText('SecondBest')).toBeNull();
      expect(screen.queryByText('No players found')).toBeNull();
      expect(screen.getByText('Searching players…')).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
      expect(screen.getByText('TopPlayer')).toBeVisible();
      expect(mockGetLeaderboard).toHaveBeenCalledTimes(1);
      expect(mockSearchUsers.mock.calls[1][2].aborted).toBe(true);
    });

    it('does not relabel the second ranked player as number one after a search', async () => {
      mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
      const input = await renderAndType('a');
      const playerRow = () => screen.getByRole('row', { name: /SecondBest/ });
      await screen.findByText('SecondBest');
      expect(playerRow().querySelector('td')).toHaveAccessibleName('2');
      fireEvent.change(input, { target: { value: 'second' } });
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(playerRow().querySelector('td')).toHaveAccessibleName('SecondBest');
      expect(screen.getAllByRole('columnheader')).toHaveLength(4);
      expect(screen.getByRole('table')).toHaveAccessibleName('Player search results');
      fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
      expect(playerRow().querySelector('td')).toHaveAccessibleName('2');
      expect(screen.getAllByRole('columnheader')).toHaveLength(5);
    });

    it('spans only the visible columns for an empty search', async () => {
      mockSearchUsers.mockResolvedValueOnce({ users: [] });
      await renderAndType('nobody');
      await act(async () => jest.advanceTimersByTimeAsync(300));
      expect(screen.getByText('No players match your search')).toHaveAttribute('colspan', '4');
    });

    it('tabs straight from Clear to a matching profile and opens it with Enter', async () => {
      const viewer = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
      mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
      mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
      render(
        <MemoryRouter>
          <Routes>
            <Route path="/" element={<LeaderboardPage />} />
            <Route path="/player/user2" element={<p>Selected profile</p>} />
          </Routes>
        </MemoryRouter>
      );
      const input = await screen.findByRole('textbox', { name: 'Search players' });
      input.focus();
      fireEvent.change(input, { target: { value: 'second' } });
      await act(async () => jest.advanceTimersByTimeAsync(300));
      await viewer.tab();
      expect(screen.getByRole('button', { name: 'Clear search' })).toHaveFocus();
      await viewer.tab();
      expect(screen.getByRole('link', { name: 'SecondBest' })).toHaveFocus();
      await viewer.keyboard('{Enter}');
      expect(screen.getByText('Selected profile')).toBeVisible();
    });

    describe('overlapping searches', () => {
      const advanceSearch = async () => {
        await act(async () => {
          jest.advanceTimersByTime(300);
        });
      };

      it('discards a pending debounce when the viewer uses the clear button', async () => {
        const input = await renderAndType('two');
        const clear = screen.getByRole('button', { name: 'Clear search' });
        clear.focus();
        fireEvent.click(clear);
        expect(input).toHaveFocus();
        expect(input).toHaveValue('');
        await advanceSearch();
        expect(mockSearchUsers).not.toHaveBeenCalled();
        expect(screen.getByText('Rank')).toBeVisible();
      });

      it('clears an in-flight request without letting a late reply replace the rankings', async () => {
        const pending = await startSearch();
        const clear = screen.getByRole('button', { name: 'Clear search' });
        clear.focus();
        fireEvent.click(clear);
        expect(mockSearchUsers.mock.calls[0][2].aborted).toBe(true);
        expect(screen.getByRole('textbox', { name: 'Search players' })).toHaveFocus();
        await act(async () => pending.succeed());
        expect(screen.getByText('TopPlayer')).toBeInTheDocument();
        expect(screen.queryByText('OldMatch')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Clear search' })).toBeNull();
        expect(screen.queryByRole('status', { name: 'Loading' })).toBeNull();
      });

      it('keeps focus in the field after the clear button removes a finished search', async () => {
        mockSearchUsers.mockResolvedValueOnce({ users: [] });
        const input = await renderAndType('missing');
        await advanceSearch();
        expect(screen.getByText('No players found')).toBeVisible();
        const clear = screen.getByRole('button', { name: 'Clear search' });
        clear.focus();
        fireEvent.click(clear);
        expect(input).toHaveFocus();
        expect(screen.getByText('Rank')).toBeVisible();
        expect(screen.queryByText('No players found')).toBeNull();
      });

      it('handles Escape after text composition but lets the input method dismiss its own menu first', async () => {
        const pending = await startSearch();
        const input = screen.getByPlaceholderText('Search players...');
        input.focus();
        const signal = mockSearchUsers.mock.calls[0][2];
        fireEvent.keyDown(input, { key: 'Escape', isComposing: true });
        expect(input).toHaveValue('first');
        expect(signal.aborted).toBe(false);
        fireEvent.keyDown(input, { key: 'Escape' });
        expect(signal.aborted).toBe(true);
        expect(input).toHaveFocus();
        expect(input).toHaveValue('');
        await act(async () => pending.fail());
        expect(screen.queryByRole('alert')).toBeNull();
      });

      it('retries the same search after failure without losing focus or loading the rankings again', async () => {
        mockSearchUsers.mockRejectedValueOnce(new Error('Offline'));
        const input = await renderAndType('  second  ');
        await advanceSearch();
        const retry = screen.getByRole('button', { name: 'Retry search' });
        retry.focus();
        mockSearchUsers.mockResolvedValueOnce({ users: [mockUsers[1]] });
        fireEvent.click(retry);
        expect(input).toHaveValue('  second  ');
        expect(input).toHaveFocus();
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Retry search' })).toBeNull();
        await advanceSearch();
        expect(mockSearchUsers.mock.calls.map(([query, limit]) => [query, limit])).toEqual([
          ['second', 10],
          ['second', 10],
        ]);
        expect(mockGetLeaderboard).toHaveBeenCalledTimes(1);
        expect(screen.getByRole('link', { name: 'SecondBest' })).toHaveAttribute(
          'href',
          '/player/user2'
        );
        expect(screen.getByRole('status')).toHaveTextContent('1 player found');
        expect(screen.queryByText('TopPlayer')).toBeNull();
      });

      it('allows a retry without accepting the old result after a timeout', async () => {
        const first = await startSearch();
        await act(async () => jest.advanceTimersByTimeAsync(15_000));
        const retry = screen.getByRole('button', { name: 'Retry search' });
        mockSearchUsers.mockResolvedValueOnce({ users: [] });
        fireEvent.click(retry);
        await advanceSearch();
        await act(async () => first.succeed());
        expect(screen.getByText('No players found')).toBeVisible();
        expect(screen.queryByText('OldMatch')).toBeNull();
        expect(screen.queryByRole('alert')).toBeNull();
      });

      it('cancels a pending retry without sending another request when the viewer clears it', async () => {
        mockSearchUsers.mockRejectedValueOnce(new Error('Offline'));
        const input = await renderAndType('player');
        await advanceSearch();
        fireEvent.click(screen.getByRole('button', { name: 'Retry search' }));
        fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
        await advanceSearch();
        expect(input).toHaveValue('');
        expect(screen.getByText('Rank')).toBeVisible();
        expect(mockSearchUsers).toHaveBeenCalledTimes(1);
      });

      it.each([
        ['missing users', {}],
        ['non-array', { users: 'unavailable' }],
        ['null player', { users: [mockUsers[0], null] }],
        ['duplicate player', { users: [mockUsers[1], mockUsers[1]] }],
        ['empty name', { users: [{ ...mockUsers[0], username: ' ' }] }],
        ['invalid profile link', { users: [{ ...mockUsers[0], id: '../profile' }] }],
        ['bad rating', { users: [{ ...mockUsers[0], rating: 'unknown' }] }],
        ['missing games', { users: [{ ...mockUsers[0], gamesWon: undefined }] }],
      ] as const)(
        'distinguishes a broken search reply (%s) from a valid empty list',
        async (_, payload) => {
          mockSearchUsers.mockResolvedValueOnce(payload);
          await renderAndType('top');
          await advanceSearch();
          expect(screen.getByRole('alert')).toHaveTextContent('Search failed');
          expect(screen.getByRole('button', { name: 'Retry search' })).toBeVisible();
          expect(screen.getByText('Rank')).toBeVisible();
          expect(screen.getByRole('link', { name: 'TopPlayer' })).toHaveAttribute(
            'href',
            '/player/user1'
          );
          expect(screen.queryByText('No players found')).toBeNull();
          expect(screen.queryByText('No players match your search')).toBeNull();
        }
      );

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
