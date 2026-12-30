/**
 * Safety & correctness regression tests for:
 * - src/client/pages/LeaderboardPage.tsx
 * - src/client/pages/ResetPasswordPage.tsx
 *
 * @jest-environment jsdom
 */

import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import LeaderboardPage from '../../../src/client/pages/LeaderboardPage';
import ResetPasswordPage from '../../../src/client/pages/ResetPasswordPage';
import { userApi } from '../../../src/client/services/api';

// The site navigation on this page asks who is signed in.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

jest.mock('../../../src/client/services/api', () => ({
  userApi: {
    getLeaderboard: jest.fn(),
    searchUsers: jest.fn(),
  },
}));

describe('LeaderboardPage safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('does not crash when searchUsers returns a malformed payload without a users array, avoids fabricated scores, and ignores whitespace-only queries', async () => {
    (userApi.getLeaderboard as jest.Mock).mockResolvedValue({
      users: [
        {
          id: 'u1',
          username: 'Alice',
          rating: 1500,
          gamesPlayed: 10,
          gamesWon: 15, // corrupt > gamesPlayed
        },
        {
          id: 'u2',
          username: 'Bob',
          rating: Number.NaN,
          gamesPlayed: Number.NaN,
          gamesWon: Number.NaN,
        },
      ],
    });
    (userApi.searchUsers as jest.Mock).mockResolvedValue({ unexpected: true });

    const { container } = render(
      <MemoryRouter>
        <LeaderboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('Alice')).toBeInTheDocument();
    });

    expect(container.textContent).not.toContain('150%');
    expect(screen.queryByText('100%')).not.toBeInTheDocument();
    expect(screen.getAllByText('1500')).toHaveLength(1);
    expect(screen.getAllByText('Unavailable')).toHaveLength(4);
    expect(container.textContent).not.toContain('NaN');

    const searchInput = screen.getByPlaceholderText(/search players/i);
    fireEvent.change(searchInput, { target: { value: '   ' } });
    await act(async () => {
      jest.advanceTimersByTime(400);
    });
    expect(userApi.searchUsers).not.toHaveBeenCalled();

    fireEvent.change(searchInput, { target: { value: 'al' } });
    await act(async () => {
      jest.advanceTimersByTime(400);
    });

    await waitFor(() => {
      expect(userApi.searchUsers).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByRole('alert')).toHaveTextContent('Search failed');
    expect(screen.queryByText('No players found')).not.toBeInTheDocument();
    expect(screen.getByText('Alice')).toBeInTheDocument();
  });
});

describe('ResetPasswordPage safety regressions', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.clearAllMocks();
  });

  it('treats whitespace-only token as missing', () => {
    render(
      <MemoryRouter initialEntries={['/reset-password?token=%20%20']}>
        <ResetPasswordPage />
      </MemoryRouter>
    );
    expect(screen.getByText(/invalid or missing reset token/i)).toBeInTheDocument();
  });

  it('guards Object.prototype error codes and Unicode code-point minimum length', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      json: jest.fn().mockResolvedValue({
        error: { code: 'toString', message: 'Server rejected request' },
      }),
    }) as unknown as typeof fetch;

    render(
      <MemoryRouter initialEntries={['/reset-password?token=valid-token']}>
        <ResetPasswordPage />
      </MemoryRouter>
    );

    // 4 astral emojis = 8 UTF-16 code units but only 4 Unicode code points (< 8)
    fireEvent.change(screen.getByLabelText(/^new password$/i), {
      target: { value: '😀😀😀😀' },
    });
    fireEvent.change(screen.getByLabelText(/confirm new password/i), {
      target: { value: '😀😀😀😀' },
    });
    const form = screen.getByRole('button', { name: /reset password/i }).closest('form');
    expect(form).not.toBeNull();
    fireEvent.submit(form as HTMLFormElement);
    expect(screen.getByText(/password must be at least 8 characters long/i)).toBeInTheDocument();
    expect(global.fetch).not.toHaveBeenCalled();

    // Valid password triggering Object.prototype errorCode ('toString')
    fireEvent.change(screen.getByLabelText(/^new password$/i), {
      target: { value: 'validpass123' },
    });
    fireEvent.change(screen.getByLabelText(/confirm new password/i), {
      target: { value: 'validpass123' },
    });
    fireEvent.submit(form as HTMLFormElement);

    await waitFor(() => {
      expect(screen.getByText('Server rejected request')).toBeInTheDocument();
    });
  });

  it('ignores late network rejection after unmount without throwing', async () => {
    let rejectFetch!: (err: Error) => void;
    global.fetch = jest.fn(
      () =>
        new Promise((_resolve, reject) => {
          rejectFetch = reject;
        })
    ) as unknown as typeof fetch;

    const { unmount } = render(
      <MemoryRouter initialEntries={['/reset-password?token=valid-token']}>
        <ResetPasswordPage />
      </MemoryRouter>
    );

    fireEvent.change(screen.getByLabelText(/^new password$/i), {
      target: { value: 'validpass123' },
    });
    fireEvent.change(screen.getByLabelText(/confirm new password/i), {
      target: { value: 'validpass123' },
    });

    const form = screen.getByRole('button', { name: /reset password/i }).closest('form');
    expect(form).not.toBeNull();
    fireEvent.submit(form as HTMLFormElement);
    unmount();

    await act(async () => {
      rejectFetch(new Error('network down'));
    });
    expect(global.fetch).toHaveBeenCalledTimes(1);
  });
});
