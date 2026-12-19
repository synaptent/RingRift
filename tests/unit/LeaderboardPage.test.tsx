import React from 'react';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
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
import LeaderboardPage, { leaderboardUsersFromResponse } from '../../src/client/pages/LeaderboardPage';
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
      expect(mockGetLeaderboard).toHaveBeenCalledWith({ limit: 50 });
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

    it('renders players from the real server envelope', async () => {
      mockGetLeaderboard.mockResolvedValue({
        success: true,
        data: {
          users: mockUsers,
          filters: { boardType: 'all', timePeriod: 'all' },
          pagination: { total: 3, limit: 50, offset: 0, hasMore: false },
        },
      });
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('TopPlayer')).toBeInTheDocument();
      });
      expect(screen.getByText('SecondBest')).toBeInTheDocument();
    });

    it('still renders players from the unwrapped shape', async () => {
      mockGetLeaderboard.mockResolvedValue({ users: mockUsers });
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('TopPlayer')).toBeInTheDocument();
      });
    });

    it.each([
      ['empty data', { success: true, data: {} }],
      ['empty object', {}],
      ['null', null],
      ['non-array users', { data: { users: 'x' } }],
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
    it('reads users from the envelope', () => {
      expect(leaderboardUsersFromResponse({ success: true, data: { users: mockUsers } })).toEqual(
        mockUsers
      );
    });

    it('reads users from the unwrapped shape', () => {
      expect(leaderboardUsersFromResponse({ users: mockUsers })).toEqual(mockUsers);
    });

    it.each([
      ['empty data', { success: true, data: {} }],
      ['empty object', {}],
      ['null', null],
      ['undefined', undefined],
      ['a string', 'x'],
      ['non-array users', { data: { users: 'x' } }],
      ['non-array unwrapped users', { users: 'x' }],
    ])('returns an empty array for %s', (_name, payload) => {
      expect(leaderboardUsersFromResponse(payload)).toEqual([]);
    });
  });
});
