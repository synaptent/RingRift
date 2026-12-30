import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { StrictMode } from 'react';
import {
  MemoryRouter,
  Routes,
  Route,
  useLocation,
  useNavigate,
  type NavigateFunction,
} from 'react-router-dom';
import ResetPasswordPage from '../../src/client/pages/ResetPasswordPage';
import { ResetPasswordSchema } from '../../src/shared/validation/schemas';

// The site navigation on this page asks who is signed in.
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

function renderPage(url = '/reset-password?token=tok-123') {
  return render(
    <MemoryRouter initialEntries={[url]}>
      <ResetPasswordPage />
    </MemoryRouter>
  );
}

function submit(password: string, confirm: string = password) {
  fireEvent.change(screen.getByLabelText('New Password'), { target: { value: password } });
  fireEvent.change(screen.getByLabelText('Confirm New Password'), { target: { value: confirm } });
  fireEvent.click(screen.getByRole('button', { name: 'Reset Password' }));
}

describe('ResetPasswordPage password validation', () => {
  const originalFetch = global.fetch;
  let fetchMock: jest.Mock;

  beforeEach(() => {
    fetchMock = jest.fn().mockResolvedValue({ ok: true, json: async () => ({ success: true }) });
    global.fetch = fetchMock as unknown as typeof fetch;
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('refuses a 129-character password before any request', () => {
    renderPage();
    const tooLong = 'a'.repeat(129);
    submit(tooLong);

    expect(screen.getByText('Password must be at most 128 characters')).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('submits a 128-character password', async () => {
    renderPage();
    const maxLen = 'a'.repeat(128);
    submit(maxLen);

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(init.body)).toEqual({ token: 'tok-123', newPassword: maxLen });
    expect(screen.queryByText('Password must be at most 128 characters')).not.toBeInTheDocument();
  });

  it('keeps the existing minimum-length message for 7 characters', () => {
    renderPage();
    submit('a'.repeat(7));

    expect(screen.getByText('Password must be at least 8 characters long.')).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('keeps the existing mismatch message', () => {
    renderPage();
    submit('a'.repeat(10), 'b'.repeat(10));

    expect(screen.getByText('Passwords do not match.')).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('checks the maximum before the match check (length message wins when both fail)', () => {
    // Order pinned: required -> min -> max -> match. The length problem is the more
    // fundamental one: retyping a matching confirmation would not fix it.
    renderPage();
    submit('a'.repeat(129), 'b'.repeat(129));

    expect(screen.getByText('Password must be at most 128 characters')).toBeInTheDocument();
    expect(screen.queryByText('Passwords do not match.')).not.toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  // Astral characters are one code point but two UTF-16 units. Experiment against the
  // installed Zod showed the schema counts code points: 128 emoji (length 256) is accepted,
  // 129 emoji is refused, and 64/65 emoji (length 128/130) are both accepted.
  const EMOJI = '\u{1F600}';

  it('accepts and submits 128 astral characters (256 UTF-16 units)', async () => {
    renderPage();
    const pw = EMOJI.repeat(128);
    submit(pw);

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(screen.queryByText('Password must be at most 128 characters')).not.toBeInTheDocument();
  });

  it('refuses 129 astral characters before any request', () => {
    renderPage();
    submit(EMOJI.repeat(129));

    expect(screen.getByText('Password must be at most 128 characters')).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('agrees with ResetPasswordSchema at the length boundaries', async () => {
    // [input, schema accepts] as measured against the installed Zod.
    const cases: Array<[string, boolean]> = [
      ['a'.repeat(128), true],
      ['a'.repeat(129), false],
      [EMOJI.repeat(128), true],
      [EMOJI.repeat(129), false],
      [EMOJI.repeat(64), true],
      [EMOJI.repeat(65), true],
    ];

    for (const [pw, accepted] of cases) {
      expect(ResetPasswordSchema.safeParse({ token: 't', newPassword: pw }).success).toBe(accepted);

      fetchMock.mockClear();
      const { unmount } = renderPage();
      submit(pw);
      if (accepted) {
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
      } else {
        expect(screen.getByText('Password must be at most 128 characters')).toBeInTheDocument();
        expect(fetchMock).not.toHaveBeenCalled();
      }
      unmount();
    }
  });
});

// ---------------------------------------------------------------------------
// Submit outcomes, the delayed redirect, and unmount behaviour (fake timers).
// ---------------------------------------------------------------------------

let navigateTo: NavigateFunction;

function LocationProbe() {
  navigateTo = useNavigate();
  return <div data-testid="location">{useLocation().pathname}</div>;
}

function renderWithLocation(url = '/reset-password?token=tok-123', strict = false) {
  const tree = (
    <MemoryRouter initialEntries={[url]}>
      <LocationProbe />
      <Routes>
        <Route path="/reset-password" element={<ResetPasswordPage />} />
        <Route path="/login" element={<div>login page</div>} />
        <Route path="/elsewhere" element={<div>elsewhere page</div>} />
      </Routes>
    </MemoryRouter>
  );
  return render(strict ? <StrictMode>{tree}</StrictMode> : tree);
}

function currentPath(): string | null {
  return screen.getByTestId('location').textContent;
}

async function flushPromises() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function submitAndSettle(password = 'password-ok-1') {
  submit(password);
  await flushPromises();
}

function jsonResponse(ok: boolean, body: unknown) {
  return { ok, json: async () => body };
}

describe('ResetPasswordPage submit outcomes and redirect', () => {
  const originalFetch = global.fetch;
  let fetchMock: jest.Mock;

  beforeEach(() => {
    jest.useFakeTimers();
    fetchMock = jest.fn();
    global.fetch = fetchMock as unknown as typeof fetch;
  });

  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
    global.fetch = originalFetch;
  });

  it('posts the token and new password, shows success, and redirects to /login after 3000 ms', async () => {
    fetchMock.mockResolvedValue(jsonResponse(true, { success: true }));
    renderWithLocation();

    await submitAndSettle('password-ok-1');

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url).endsWith('/auth/reset-password')).toBe(true);
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
    expect(init.body).toBe('{"token":"tok-123","newPassword":"password-ok-1"}');

    expect(
      screen.getByText('Password reset successfully! Redirecting to login...')
    ).toBeInTheDocument();
    expect(currentPath()).toBe('/reset-password');

    act(() => {
      jest.advanceTimersByTime(2999);
    });
    expect(currentPath()).toBe('/reset-password');

    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(currentPath()).toBe('/login');
  });

  it.each([null, {}, { success: false }, { success: 'true' }])(
    'does not announce a reset or redirect on a 200 without confirmation (%j)',
    async (body) => {
      fetchMock.mockResolvedValueOnce(jsonResponse(true, body));
      renderWithLocation();
      await submitAndSettle();

      expect(screen.queryByText(/password reset successfully/i)).not.toBeInTheDocument();
      expect(screen.getByText(/try signing in with your new password/i)).toBeVisible();
      expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
      act(() => {
        jest.advanceTimersByTime(3000);
      });
      expect(currentPath()).toBe('/reset-password');
      expect(fetchMock).toHaveBeenCalledTimes(1);
    }
  );

  it('cancels the redirect when the page unmounts before 3000 ms', async () => {
    fetchMock.mockResolvedValue(jsonResponse(true, { success: true }));
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    renderWithLocation();

    await submitAndSettle();
    expect(
      screen.getByText('Password reset successfully! Redirecting to login...')
    ).toBeInTheDocument();

    act(() => {
      navigateTo('/elsewhere');
    });
    expect(screen.getByText('elsewhere page')).toBeInTheDocument();
    expect(
      screen.queryByText('Password reset successfully! Redirecting to login...')
    ).not.toBeInTheDocument();

    act(() => {
      jest.advanceTimersByTime(5000);
    });

    expect(currentPath()).toBe('/elsewhere');
    expect(screen.queryByText('login page')).not.toBeInTheDocument();
    expect(errorSpy).not.toHaveBeenCalled();
  });

  // The codes the server really sends for this request. Route path:line and the legacy-code
  // mapping line (src/server/errors/errorCodes.ts):
  //   AUTH_WEAK_PASSWORD   auth.ts:1481 throws WEAK_PASSWORD; mapped at errorCodes.ts:341
  //   AUTH_TOKEN_INVALID   auth.ts:1506 throws INVALID_TOKEN; mapped at errorCodes.ts:328
  //   RATE_LIMIT_EXCEEDED  authPasswordResetRateLimiter on the route (auth.ts:1471) writes
  //                        the code itself (src/server/middleware/rateLimiter.ts:642-647)
  it.each([
    ['AUTH_TOKEN_INVALID', 'This reset link has expired or is invalid. Please request a new one.'],
    ['AUTH_WEAK_PASSWORD', 'Password must be at least 8 characters long.'],
    ['RATE_LIMIT_EXCEEDED', 'Too many attempts. Please wait before trying again.'],
  ])(
    'shows the friendly message instead of the server text for the real code %s and schedules no redirect',
    async (code, message) => {
      // NOTE(owner): AUTH_WEAK_PASSWORD shows the 8-character message whatever the server's
      // text says; the route sends it only for a too_small newPassword (auth.ts:1478-1481).
      // The page's own minimum check uses password.length (ResetPasswordPage.tsx:41), which
      // counts UTF-16 units, so a password of astral characters can pass the page and still
      // be refused by the server as weak.
      fetchMock.mockResolvedValue(jsonResponse(false, { error: { code, message: 'server text' } }));
      renderWithLocation();

      await submitAndSettle();

      expect(screen.getByText(message)).toBeInTheDocument();
      expect(screen.queryByText('server text')).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();

      act(() => {
        jest.advanceTimersByTime(10000);
      });
      expect(currentPath()).toBe('/reset-password');
    }
  );

  // Names the page used to key its messages on. The server never sends them on the wire:
  // INVALID_TOKEN and WEAK_PASSWORD are normalised to AUTH_ codes before sending
  // (ApiError.ts:110, errorCodes.ts:328 and :341), and no line of the reset route throws
  // TOKEN_EXPIRED or USER_NOT_FOUND (the only throws are auth.ts:1481, :1484, :1491, :1506).
  // Each must now fall through to the server's own text.
  it.each(['INVALID_TOKEN', 'TOKEN_EXPIRED', 'WEAK_PASSWORD', 'USER_NOT_FOUND'])(
    'shows the server text for the legacy name %s, which the server does not send',
    async (code) => {
      fetchMock.mockResolvedValue(jsonResponse(false, { error: { code, message: 'server text' } }));
      renderWithLocation();

      await submitAndSettle();

      expect(screen.getByText('server text')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    }
  );

  it('shows the server message for an unknown error code', async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(false, { error: { code: 'SOMETHING_NEW', message: 'Server says no.' } })
    );
    renderWithLocation();

    await submitAndSettle();

    expect(screen.getByText('Server says no.')).toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(10000);
    });
    expect(currentPath()).toBe('/reset-password');
  });

  it('shows the generic message for an unknown code without a message', async () => {
    fetchMock.mockResolvedValue(jsonResponse(false, { error: { code: 'SOMETHING_NEW' } }));
    renderWithLocation();

    await submitAndSettle();

    expect(screen.getByText('Failed to reset password. Please try again.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    act(() => {
      jest.advanceTimersByTime(10000);
    });
    expect(currentPath()).toBe('/reset-password');
  });

  it('shows the generic message when a failed response has no error field', async () => {
    fetchMock.mockResolvedValue(jsonResponse(false, {}));
    renderWithLocation();

    await submitAndSettle();

    expect(screen.getByText('Failed to reset password. Please try again.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    act(() => {
      jest.advanceTimersByTime(10000);
    });
    expect(currentPath()).toBe('/reset-password');
  });

  it('shows the generic message and re-enables the button when fetch rejects', async () => {
    fetchMock.mockRejectedValue(new Error('network down'));
    renderWithLocation();

    await submitAndSettle();

    expect(screen.getByText('Failed to reset password. Please try again.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    act(() => {
      jest.advanceTimersByTime(10000);
    });
    expect(currentPath()).toBe('/reset-password');
  });

  it('shows the generic message and re-enables the button for a non-JSON body', async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => {
        throw new SyntaxError('Unexpected token < in JSON');
      },
    });
    renderWithLocation();

    await submitAndSettle();

    expect(screen.getByText('Failed to reset password. Please try again.')).toBeInTheDocument();
    expect(
      screen.queryByText('Password reset successfully! Redirecting to login...')
    ).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    act(() => {
      jest.advanceTimersByTime(10000);
    });
    expect(currentPath()).toBe('/reset-password');
  });

  it('sends only one request when the pending form is submitted again', async () => {
    let finish!: (response: unknown) => void;
    fetchMock.mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      })
    );
    renderWithLocation();
    await submitAndSettle();
    const pendingButton = screen.getByRole('button', { name: 'Resetting...' });
    expect(pendingButton).toBeDisabled();
    fireEvent.click(pendingButton);
    fireEvent.submit(pendingButton.closest('form') as HTMLFormElement);
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      finish(jsonResponse(true, { success: true }));
    });
    expect(screen.getByText(/Password reset successfully/)).toBeVisible();
    act(() => {
      jest.advanceTimersByTime(2999);
    });
    expect(currentPath()).toBe('/reset-password');
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(currentPath()).toBe('/login');
  });

  it('starts with empty fields on a different reset link and ignores the old request', async () => {
    let finish!: (response: unknown) => void;
    fetchMock.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      })
    );
    renderWithLocation('/reset-password?token=first', true);
    await submitAndSettle('first-fixture');
    act(() => {
      navigateTo('/reset-password?token=second');
    });
    expect(screen.getByLabelText('New Password')).toHaveValue('');
    expect(screen.getByLabelText('Confirm New Password')).toHaveValue('');
    expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);

    await act(async () => {
      finish(jsonResponse(true, { success: true }));
    });
    act(() => {
      jest.advanceTimersByTime(3000);
    });
    expect(currentPath()).toBe('/reset-password');
    fetchMock.mockResolvedValueOnce(jsonResponse(true, { success: true }));
    await submitAndSettle('second-fixture');
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({
      token: 'second',
      newPassword: 'second-fixture',
    });
    expect(screen.getByText(/Password reset successfully/)).toBeVisible();
  });

  it('cancels a previous success redirect when another reset link opens', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(true, { success: true }));
    renderWithLocation();
    await submitAndSettle();
    expect(screen.getByText(/Password reset successfully/)).toBeVisible();
    act(() => {
      navigateTo('/reset-password?token=second');
    });
    act(() => {
      jest.advanceTimersByTime(3000);
    });
    expect(currentPath()).toBe('/reset-password');
    expect(screen.getByLabelText('New Password')).toHaveValue('');
  });

  it.each(['request', 'body'])(
    'recovers a stalled %s without posting again or accepting a late success',
    async (stage) => {
      let release!: () => void;
      const late = new Promise<void>((resolve) => {
        release = resolve;
      });
      fetchMock.mockImplementationOnce(async () => {
        if (stage === 'request') await late;
        return { ok: true, json: () => late.then(() => ({ success: true })) };
      });
      renderWithLocation();
      await submitAndSettle();
      expect(screen.getByRole('button', { name: 'Resetting...' })).toBeDisabled();
      await act(async () => {
        jest.advanceTimersByTime(15_000);
      });
      expect(screen.getByText(/try signing in with your new password/i)).toBeVisible();
      expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
      expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
      await act(async () => {
        release();
      });
      act(() => {
        jest.advanceTimersByTime(3000);
      });
      expect(currentPath()).toBe('/reset-password');
      expect(fetchMock).toHaveBeenCalledTimes(1);
      fetchMock.mockResolvedValueOnce(jsonResponse(true, { success: true }));
      await submitAndSettle('manual-retry');
      expect(screen.getByText(/Password reset successfully/)).toBeVisible();
      expect(fetchMock).toHaveBeenCalledTimes(2);
    }
  );

  describe('request still in flight when the page is left', () => {
    function deferredFetch() {
      let resolve: (value: unknown) => void = () => undefined;
      let reject: (reason: unknown) => void = () => undefined;
      fetchMock.mockReturnValue(
        new Promise((res, rej) => {
          resolve = res;
          reject = rej;
        })
      );
      return { resolve: (v: unknown) => resolve(v), reject: (r: unknown) => reject(r) };
    }

    async function submitThenLeave() {
      renderWithLocation();
      submit('password-ok-1');
      await flushPromises();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      act(() => {
        navigateTo('/elsewhere');
      });
      expect(screen.getByText('elsewhere page')).toBeInTheDocument();
    }

    it('does not redirect when the success response arrives after the user left', async () => {
      const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
      const request = deferredFetch();
      await submitThenLeave();

      await act(async () => {
        request.resolve(jsonResponse(true, { success: true }));
      });
      act(() => {
        jest.advanceTimersByTime(5000);
      });

      expect(currentPath()).toBe('/elsewhere');
      expect(screen.queryByText('login page')).not.toBeInTheDocument();
      expect(errorSpy).not.toHaveBeenCalled();
    });

    it('stays put when a failed response arrives after the user left', async () => {
      const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
      const request = deferredFetch();
      await submitThenLeave();

      await act(async () => {
        request.resolve(jsonResponse(false, { error: { code: 'AUTH_TOKEN_INVALID' } }));
      });
      act(() => {
        jest.advanceTimersByTime(5000);
      });

      expect(currentPath()).toBe('/elsewhere');
      expect(errorSpy).not.toHaveBeenCalled();
    });

    it('stays put when the request rejects after the user left', async () => {
      const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
      const request = deferredFetch();
      await submitThenLeave();

      await act(async () => {
        request.reject(new Error('network down'));
      });
      act(() => {
        jest.advanceTimersByTime(5000);
      });

      expect(currentPath()).toBe('/elsewhere');
      expect(errorSpy).not.toHaveBeenCalled();
    });
  });

  describe('under React.StrictMode', () => {
    it('still redirects to /login at 3000 ms after success', async () => {
      fetchMock.mockResolvedValue(jsonResponse(true, { success: true }));
      renderWithLocation('/reset-password?token=tok-123', true);

      await submitAndSettle();
      expect(
        screen.getByText('Password reset successfully! Redirecting to login...')
      ).toBeInTheDocument();

      act(() => {
        jest.advanceTimersByTime(2999);
      });
      expect(currentPath()).toBe('/reset-password');
      act(() => {
        jest.advanceTimersByTime(1);
      });
      expect(currentPath()).toBe('/login');
    });

    it('still cancels the redirect when the user navigates away', async () => {
      fetchMock.mockResolvedValue(jsonResponse(true, { success: true }));
      renderWithLocation('/reset-password?token=tok-123', true);

      await submitAndSettle();
      act(() => {
        navigateTo('/elsewhere');
      });
      act(() => {
        jest.advanceTimersByTime(5000);
      });

      expect(currentPath()).toBe('/elsewhere');
    });
  });

  // Other codes this request can get, shown with the server's own text (no friendly message
  // exists for them): auth.ts:1484 INVALID_REQUEST (a newPassword over 128 characters or an
  // empty token; mapped at errorCodes.ts:362) and auth.ts:1491 DATABASE_UNAVAILABLE (mapped
  // at errorCodes.ts:382).
  it.each([
    ['VALIDATION_INVALID_REQUEST', 'Invalid request'],
    ['SERVER_DATABASE_UNAVAILABLE', 'Database not available'],
  ])('shows the server text for the real code %s', async (code, serverMessage) => {
    fetchMock.mockResolvedValue(jsonResponse(false, { error: { code, message: serverMessage } }));
    renderWithLocation();

    await submitAndSettle();

    expect(screen.getByText(serverMessage)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset Password' })).toBeEnabled();
    act(() => {
      jest.advanceTimersByTime(10000);
    });
    expect(currentPath()).toBe('/reset-password');
  });
});
