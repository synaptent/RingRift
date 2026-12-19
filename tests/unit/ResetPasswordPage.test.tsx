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
    fetchMock = jest.fn().mockResolvedValue({ ok: true, json: async () => ({}) });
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
      expect(ResetPasswordSchema.safeParse({ token: 't', newPassword: pw }).success).toBe(
        accepted
      );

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
    fetchMock.mockResolvedValue(jsonResponse(true, {}));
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

  it('cancels the redirect when the page unmounts before 3000 ms', async () => {
    fetchMock.mockResolvedValue(jsonResponse(true, {}));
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

  // These codes are the page's own (unprefixed) map keys, not what the server sends.
  it.each([
    ['INVALID_TOKEN', 'This reset link has expired or is invalid. Please request a new one.'],
    ['TOKEN_EXPIRED', 'This reset link has expired. Please request a new one.'],
    ['WEAK_PASSWORD', 'Password must be at least 8 characters long.'],
    ['USER_NOT_FOUND', 'Account not found. The reset link may be invalid.'],
    ['RATE_LIMIT_EXCEEDED', 'Too many attempts. Please wait before trying again.'],
  ])('maps the page map key %s to its message and schedules no redirect', async (code, message) => {
    // NOTE(owner): WEAK_PASSWORD maps to the 8-character message regardless of why the
    // server refused; verified by reading the errorMessages map in ResetPasswordPage.tsx.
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
  });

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

  it('disables the button while pending; a form submit event still posts a second time', async () => {
    // NOTE(owner): handleSubmit has no in-flight guard, only the disabled button. Clicking the
    // disabled button does nothing, but a submit event on the form (e.g. Enter in a field)
    // posts again; verified below by the second fetch call. Not fixed here.
    let resolveFetch: (value: unknown) => void = () => undefined;
    fetchMock.mockReturnValue(
      new Promise((resolve) => {
        resolveFetch = resolve;
      })
    );
    renderWithLocation();

    submit('password-ok-1');
    await flushPromises();

    const pendingButton = screen.getByRole('button', { name: 'Resetting...' });
    expect(pendingButton).toBeDisabled();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    fireEvent.click(pendingButton);
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    fireEvent.submit(pendingButton.closest('form') as HTMLFormElement);
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await act(async () => {
      resolveFetch(jsonResponse(true, {}));
    });
  });

  it('restarts the redirect delay when a second request also succeeds', async () => {
    // Two overlapping submits (see the NOTE above) both succeed: the first timer is replaced,
    // so the redirect happens 3000 ms after the second success, not after the first.
    const resolvers: Array<(value: unknown) => void> = [];
    fetchMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvers.push(resolve);
        })
    );
    renderWithLocation();

    submit('password-ok-1');
    await flushPromises();
    fireEvent.submit(
      screen.getByRole('button', { name: 'Resetting...' }).closest('form') as HTMLFormElement
    );
    await flushPromises();
    expect(resolvers).toHaveLength(2);

    await act(async () => {
      resolvers[0](jsonResponse(true, {}));
    });
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    await act(async () => {
      resolvers[1](jsonResponse(true, {}));
    });

    act(() => {
      jest.advanceTimersByTime(2999);
    });
    expect(currentPath()).toBe('/reset-password');

    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(currentPath()).toBe('/login');
  });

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
        request.resolve(jsonResponse(true, {}));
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
      fetchMock.mockResolvedValue(jsonResponse(true, {}));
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
      fetchMock.mockResolvedValue(jsonResponse(true, {}));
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

  // The server sends normalised codes: createError() runs the code through
  // normalizeErrorCode() (src/server/middleware/errorHandler.ts:257), and
  // LegacyCodeMapping turns WEAK_PASSWORD / INVALID_TOKEN into AUTH_WEAK_PASSWORD /
  // AUTH_TOKEN_INVALID (src/server/errors/errorCodes.ts:341 and :328). The route throws
  // them at src/server/routes/auth.ts:1481 and :1506.
  it.each([
    ['AUTH_WEAK_PASSWORD', 'Password must be at least 8 characters long'],
    ['AUTH_TOKEN_INVALID', 'Invalid or expired password reset token'],
  ])('shows the server message for the real server code %s', async (code, serverMessage) => {
    // NOTE(owner): the page's friendly messages keyed by WEAK_PASSWORD, INVALID_TOKEN,
    // TOKEN_EXPIRED and USER_NOT_FOUND are unreachable from this server: it sends the
    // AUTH_-prefixed codes (see lines cited above), so the user sees the server's own
    // text instead. Only RATE_LIMIT_EXCEEDED is a code the server also uses unprefixed
    // (src/server/errors/errorCodes.ts:152).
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
