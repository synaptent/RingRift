import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import App from '../../src/client/App';
import { AuthProvider } from '../../src/client/contexts/AuthContext';
import { ConfirmEmailReminder } from '../../src/client/components/ConfirmEmailReminder';
import { authApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
const getProfile = authApi.getProfile as jest.Mock;
const TITLE = 'Confirm your email address';
const account = { id: 'user-1', username: 'Tester', email: 'tester@example.com' };

function renderReminder() {
  return render(
    <MemoryRouter>
      <AuthProvider>
        <ConfirmEmailReminder />
      </AuthProvider>
    </MemoryRouter>
  );
}

describe('ConfirmEmailReminder', () => {
  beforeEach(() => {
    getProfile.mockReset();
    jest.mocked(authApi.logout).mockClear();
    localStorage.setItem('token', 'made-up');
  });
  afterEach(() => localStorage.clear());

  it('names the address, and goes away once it is confirmed in another tab', async () => {
    getProfile.mockResolvedValue({ ...account, emailVerified: false });
    renderReminder();
    expect(await screen.findByRole('heading', { name: TITLE })).toBeInTheDocument();
    expect(screen.getByText(account.email)).toBeInTheDocument();
    // One read by the sign-in, one by the reminder: an unconfirmed answer must not ask again.
    await waitFor(() => expect(getProfile).toHaveBeenCalledTimes(2));

    getProfile.mockResolvedValue({ ...account, emailVerified: true });
    fireEvent.focus(window);
    await waitFor(() => expect(screen.queryByText(TITLE)).not.toBeInTheDocument());
    fireEvent.focus(window);
    expect(getProfile).toHaveBeenCalledTimes(3);
  });

  it.each([true, undefined])('stays away when emailVerified is %s', async (emailVerified) => {
    getProfile.mockResolvedValue({ ...account, emailVerified });
    await act(async () => {
      renderReminder();
    });
    expect(screen.queryByText(TITLE)).not.toBeInTheDocument();
    expect(getProfile).toHaveBeenCalledTimes(1);
  });

  it('stays when the check fails or answers for another account', async () => {
    getProfile.mockResolvedValueOnce({ ...account, emailVerified: false });
    getProfile.mockRejectedValueOnce(new Error('offline'));
    renderReminder();
    await screen.findByText(TITLE);
    getProfile.mockResolvedValue({ ...account, id: 'user-2', emailVerified: true });
    await act(async () => {
      fireEvent.focus(window);
    });
    expect(screen.getByText(TITLE)).toBeInTheDocument();
  });

  it.each([
    { emailVerified: 'false' },
    { emailVerified: 1 },
    { emailVerified: true, email: 'previous@example.test' },
    { emailVerified: true, email: undefined },
  ])('keeps the reminder until the displayed address is confirmed %p', async (reply) => {
    getProfile.mockResolvedValueOnce({ ...account, emailVerified: false });
    getProfile.mockResolvedValueOnce({ ...account, ...reply });
    await act(async () => {
      renderReminder();
    });
    expect(screen.getByText(TITLE)).toBeInTheDocument();
    expect(getProfile).toHaveBeenLastCalledWith(expect.any(AbortSignal), account.id);
    getProfile.mockResolvedValueOnce({ ...account, emailVerified: true });
    await act(async () => {
      fireEvent.focus(window);
    });
    expect(screen.queryByText(TITLE)).not.toBeInTheDocument();
  });

  it('ignores an older confirmation after focus returns a newer unconfirmed profile', async () => {
    const waiting = { ...account, emailVerified: false };
    let answer!: (profile: typeof waiting) => void;
    getProfile.mockResolvedValueOnce(waiting);
    getProfile.mockReturnValueOnce(
      new Promise((resolve) => {
        answer = resolve;
      })
    );
    getProfile.mockResolvedValueOnce(waiting);
    const view = renderReminder();
    await screen.findByText(TITLE);
    await act(async () => {
      fireEvent.focus(window);
    });
    await act(async () => answer({ ...waiting, emailVerified: true }));
    expect(screen.getByText(TITLE)).toBeInTheDocument();
    expect(getProfile.mock.calls[1][0].aborted).toBe(true);
    getProfile.mockReturnValueOnce(new Promise(() => {}));
    fireEvent.focus(window);
    view.unmount();
    expect(getProfile.mock.calls[3][0].aborted).toBe(true);
  });

  function openApp(url: string) {
    render(
      <MemoryRouter initialEntries={[url]}>
        <AuthProvider>
          <App />
        </AuthProvider>
      </MemoryRouter>
    );
  }

  it('opens the password reset while signed in, with the address filled in', async () => {
    getProfile.mockResolvedValue({ ...account, emailVerified: false });
    // Let the lazy profile page load before looking for the reminder.
    await act(async () => {
      openApp('/profile');
    });
    fireEvent.click(await screen.findByRole('link', { name: 'reset your password' }));
    expect(await screen.findByLabelText('Email')).toHaveValue(account.email);
    expect(screen.getByRole('button', { name: 'Send reset link' })).toBeEnabled();
    expect(screen.queryByText(/Remember your password/)).not.toBeInTheDocument();
  });

  it('signs out here once the emailed reset link has set a new password', async () => {
    const originalFetch = global.fetch;
    global.fetch = jest
      .fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ success: false }) })
      .mockResolvedValueOnce({ ok: true, json: async () => ({ success: true }) });
    try {
      getProfile.mockResolvedValue({ ...account, emailVerified: false });
      openApp('/reset-password?token=made-up');
      fireEvent.change(await screen.findByLabelText('New Password'), {
        target: { value: 'Made-up-1226' },
      });
      fireEvent.change(screen.getByLabelText('Confirm New Password'), {
        target: { value: 'Made-up-1226' },
      });
      expect(localStorage.getItem('token')).toBe('made-up');
      fireEvent.click(screen.getByRole('button', { name: /reset password/i }));
      expect(await screen.findByText(/try signing in with your new password/i)).toBeVisible();
      expect(localStorage.getItem('token')).toBe('made-up');
      expect(authApi.logout).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole('button', { name: /reset password/i }));
      expect(await screen.findByText(/password reset successfully/i)).toBeVisible();
      expect(screen.getByRole('link', { name: 'Sign in' })).toBeInTheDocument();
      expect(authApi.logout).toHaveBeenCalledTimes(1);
      expect(localStorage.getItem('token')).toBeNull();
    } finally {
      global.fetch = originalFetch;
    }
  });
});
