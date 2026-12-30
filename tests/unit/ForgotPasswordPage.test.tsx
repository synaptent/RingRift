import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import ForgotPasswordPage from '../../src/client/pages/ForgotPasswordPage';

// The site navigation on this page asks who is signed in.
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/forgot-password']}>
      <ForgotPasswordPage />
    </MemoryRouter>
  );
}

function typeEmail(email: string) {
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: email } });
}

function submit(email: string) {
  typeEmail(email);
  fireEvent.click(screen.getByRole('button', { name: 'Send reset link' }));
}

function jsonResponse(ok: boolean, body: unknown) {
  return { ok, json: async () => body };
}

const DEFAULT_MESSAGE = 'Failed to send reset email. Please try again.';
const SUCCESS_MESSAGE =
  'If an account exists with this email, a password reset link has been sent. Please check your email.';

describe('ForgotPasswordPage', () => {
  const originalFetch = global.fetch;
  let fetchMock: jest.Mock;

  beforeEach(() => {
    fetchMock = jest.fn();
    global.fetch = fetchMock as unknown as typeof fetch;
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  async function expectIdleForm() {
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Send reset link' })).toBeEnabled()
    );
  }

  describe('input validation', () => {
    it('asks for an email and sends no request when the field is empty', () => {
      renderPage();
      fireEvent.click(screen.getByRole('button', { name: 'Send reset link' }));

      expect(screen.getByText('Please enter your email address.')).toBeInTheDocument();
      expect(fetchMock).not.toHaveBeenCalled();
      expect(screen.getByRole('button', { name: 'Send reset link' })).toBeEnabled();
    });

    it('sends an address the browser accepts but the server refuses and shows the server text for it', async () => {
      // NOTE(owner): the page only checks that the field is non-empty. The input is
      // type="email", so a browser blocks a value like "not-an-email" before submit, but
      // "a@b" is accepted by that check. It is posted as is; the server's schema refuses it
      // with an invalid_format issue (zod 4.6.7, run directly), so auth.ts:1346 throws
      // INVALID_REQUEST (not auth.ts:1343), sent as VALIDATION_INVALID_REQUEST
      // (errorCodes.ts:362), and the user sees "Invalid request".
      fetchMock.mockResolvedValue(
        jsonResponse(false, {
          error: { code: 'VALIDATION_INVALID_REQUEST', message: 'Invalid request' },
        })
      );
      renderPage();
      typeEmail('a@b');
      fireEvent.submit(
        screen.getByRole('button', { name: 'Send reset link' }).closest('form') as HTMLFormElement
      );

      expect(await screen.findByText('Invalid request')).toBeInTheDocument();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(fetchMock.mock.calls[0][1].body).toBe('{"email":"a@b"}');
    });
  });

  describe('successful request', () => {
    it('posts the email as JSON to /auth/forgot-password and shows the success message', async () => {
      fetchMock.mockResolvedValue(jsonResponse(true, { success: true }));
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText(SUCCESS_MESSAGE)).toBeInTheDocument();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe('/api/auth/forgot-password');
      expect(init.method).toBe('POST');
      expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
      expect(init.body).toBe('{"email":"player@example.com"}');

      expect(screen.getByRole('link', { name: 'Back to sign in' })).toHaveAttribute(
        'href',
        '/login'
      );
      expect(screen.queryByLabelText('Email')).not.toBeInTheDocument();
      expect(screen.queryByRole('button', { name: 'Send reset link' })).not.toBeInTheDocument();
    });
  });

  describe('failed request', () => {
    // The codes the server really sends for this request:
    //   RATE_LIMIT_EXCEEDED       authPasswordResetRateLimiter on the route (auth.ts:1336) writes
    //                             the code itself (src/server/middleware/rateLimiter.ts:642-647)
    //   SERVER_EMAIL_SEND_FAILED  auth.ts:1394 and :1402 throw EMAIL_SEND_FAILED; mapped at
    //                             src/server/errors/errorCodes.ts:383
    it.each([
      ['RATE_LIMIT_EXCEEDED', 'Too many requests. Please wait before trying again.'],
      ['SERVER_EMAIL_SEND_FAILED', 'Failed to send reset email. Please try again later.'],
    ])(
      'shows the friendly message instead of the server text for the real code %s',
      async (code, message) => {
        fetchMock.mockResolvedValue(
          jsonResponse(false, { error: { code, message: 'server text' } })
        );
        renderPage();

        submit('player@example.com');

        expect(await screen.findByText(message)).toBeInTheDocument();
        expect(screen.queryByText('server text')).not.toBeInTheDocument();
        await expectIdleForm();
        expect(screen.queryByText(SUCCESS_MESSAGE)).not.toBeInTheDocument();
      }
    );

    // Names the page used to key its messages on. EMAIL_SEND_FAILED is normalised to
    // SERVER_EMAIL_SEND_FAILED before sending (ApiError.ts:110, errorCodes.ts:383).
    // EMAIL_REQUIRED would be normalised to VALIDATION_EMAIL_REQUIRED (errorCodes.ts:365).
    it.each(['EMAIL_SEND_FAILED', 'EMAIL_REQUIRED', 'VALIDATION_EMAIL_REQUIRED'])(
      'shows the server text for %s, which has no friendly message',
      async (code) => {
        // NOTE(owner): auth.ts:1343 throws EMAIL_REQUIRED only for an invalid_type issue on
        // email (a missing or non-string email). This page always posts a string
        // (JSON.stringify({ email }) with a non-empty string), so nothing this page sends can
        // reach that line, and the friendly "Please enter a valid email address." that was
        // keyed on EMAIL_REQUIRED was removed rather than moved to VALIDATION_EMAIL_REQUIRED.
        fetchMock.mockResolvedValue(
          jsonResponse(false, { error: { code, message: 'server text' } })
        );
        renderPage();

        submit('player@example.com');

        expect(await screen.findByText('server text')).toBeInTheDocument();
        await expectIdleForm();
      }
    );

    // auth.ts:1346 INVALID_REQUEST (errorCodes.ts:362) and auth.ts:1353 DATABASE_UNAVAILABLE
    // (errorCodes.ts:382): real codes with no friendly message on this page.
    it.each([
      ['VALIDATION_INVALID_REQUEST', 'Invalid request'],
      ['SERVER_DATABASE_UNAVAILABLE', 'Database not available'],
    ])('shows the server text for the real code %s', async (code, serverMessage) => {
      fetchMock.mockResolvedValue(jsonResponse(false, { error: { code, message: serverMessage } }));
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText(serverMessage)).toBeInTheDocument();
      await expectIdleForm();
    });

    it('shows the server text for an unknown error code', async () => {
      fetchMock.mockResolvedValue(
        jsonResponse(false, { error: { code: 'SOMETHING_NEW', message: 'Server says no.' } })
      );
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText('Server says no.')).toBeInTheDocument();
      await expectIdleForm();
    });

    it('shows the server text when the failed response has a message but no code', async () => {
      fetchMock.mockResolvedValue(jsonResponse(false, { error: { message: 'Server says no.' } }));
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText('Server says no.')).toBeInTheDocument();
      await expectIdleForm();
    });

    it('shows the default message for an unknown code without a message', async () => {
      fetchMock.mockResolvedValue(jsonResponse(false, { error: { code: 'SOMETHING_NEW' } }));
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText(DEFAULT_MESSAGE)).toBeInTheDocument();
      await expectIdleForm();
    });

    it('shows the default message when the failed response has no error field', async () => {
      fetchMock.mockResolvedValue(jsonResponse(false, {}));
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText(DEFAULT_MESSAGE)).toBeInTheDocument();
      await expectIdleForm();
    });

    it('shows the default message when fetch rejects', async () => {
      fetchMock.mockRejectedValue(new Error('network down'));
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText(DEFAULT_MESSAGE)).toBeInTheDocument();
      await expectIdleForm();
    });

    it('shows the default message and no success view when the body is not JSON', async () => {
      fetchMock.mockResolvedValue({
        ok: true,
        json: async () => {
          throw new SyntaxError('Unexpected token < in JSON');
        },
      });
      renderPage();

      submit('player@example.com');

      expect(await screen.findByText(DEFAULT_MESSAGE)).toBeInTheDocument();
      expect(screen.queryByText(SUCCESS_MESSAGE)).not.toBeInTheDocument();
      await expectIdleForm();
    });
  });

  describe('submitting state', () => {
    it('shows a disabled Sending... button while pending and restores it after a failure', async () => {
      let resolveFetch: (value: unknown) => void = () => undefined;
      fetchMock.mockReturnValue(
        new Promise((resolve) => {
          resolveFetch = resolve;
        })
      );
      renderPage();

      submit('player@example.com');

      expect(await screen.findByRole('button', { name: 'Sending…' })).toBeDisabled();
      expect(screen.queryByRole('button', { name: 'Send reset link' })).not.toBeInTheDocument();

      await act(async () => {
        resolveFetch(jsonResponse(false, { error: { code: 'SOMETHING_NEW', message: 'Nope.' } }));
      });

      expect(screen.getByText('Nope.')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Send reset link' })).toBeEnabled();
    });

    it('clears the previous error when the user submits again', async () => {
      fetchMock.mockResolvedValueOnce(
        jsonResponse(false, { error: { code: 'SOMETHING_NEW', message: 'Nope.' } })
      );
      renderPage();
      submit('player@example.com');
      expect(await screen.findByText('Nope.')).toBeInTheDocument();

      let resolveFetch: (value: unknown) => void = () => undefined;
      fetchMock.mockReturnValueOnce(
        new Promise((resolve) => {
          resolveFetch = resolve;
        })
      );
      fireEvent.click(screen.getByRole('button', { name: 'Send reset link' }));

      expect(await screen.findByRole('button', { name: 'Sending…' })).toBeDisabled();
      expect(screen.queryByText('Nope.')).not.toBeInTheDocument();

      await act(async () => {
        resolveFetch(jsonResponse(true, { success: true }));
      });
      expect(screen.getByText(SUCCESS_MESSAGE)).toBeInTheDocument();
    });
  });

  describe('delayed reset requests', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });

    afterEach(() => {
      jest.useRealTimers();
    });

    it.each(['request', 'success body', 'error body'])(
      'releases the form after a stalled %s and ignores a late reply during a manual retry',
      async (stage) => {
        let finishFirst!: () => void;
        const first = new Promise<void>((resolve) => {
          finishFirst = resolve;
        });
        const lateBody = { error: { message: 'Old response' } };
        fetchMock.mockImplementationOnce(async () => {
          if (stage === 'request') await first;
          return { ok: stage !== 'error body', json: () => first.then(() => lateBody) };
        });
        let finishRetry!: (response: unknown) => void;
        fetchMock.mockReturnValueOnce(
          new Promise((resolve) => {
            finishRetry = resolve;
          })
        );

        renderPage();
        submit('player@example.com');
        const email = screen.getByLabelText('Email');
        const form = email.closest('form');
        if (!form) throw new Error('Expected a password recovery form');
        expect(email).toHaveAttribute('readonly');
        fireEvent.submit(form);
        expect(fetchMock).toHaveBeenCalledTimes(1);
        await act(async () => {
          await Promise.resolve();
          jest.advanceTimersByTime(14_999);
        });
        expect(screen.getByRole('button', { name: /Sending/ })).toBeDisabled();
        await act(async () => {
          jest.advanceTimersByTime(1);
        });
        expect(screen.getByText(/check your inbox before trying again/i)).toBeVisible();
        expect(screen.getByRole('button', { name: /send reset link/i })).toBeEnabled();
        expect(email).not.toHaveAttribute('readonly');
        expect(email).toHaveValue('player@example.com');
        expect(fetchMock).toHaveBeenCalledTimes(1);
        expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);

        submit('retry@example.com');
        await act(async () => {
          finishFirst();
        });
        expect(screen.getByRole('button', { name: /Sending/ })).toBeDisabled();
        expect(screen.queryByText('Old response')).not.toBeInTheDocument();
        expect(screen.queryByText(/check your inbox before trying again/i)).not.toBeInTheDocument();
        expect(fetchMock.mock.calls[1][1].signal.aborted).toBe(false);
        expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({ email: 'retry@example.com' });
        await act(async () => {
          finishRetry(jsonResponse(true, { success: true }));
        });
        expect(screen.getByText(SUCCESS_MESSAGE)).toBeVisible();
        expect(fetchMock).toHaveBeenCalledTimes(2);
      }
    );

    it('abandons a pending request when leaving the page', async () => {
      fetchMock.mockReturnValue(new Promise(() => {}));
      const page = renderPage();
      submit('player@example.com');
      const signal = fetchMock.mock.calls[0][1].signal;
      page.unmount();
      await act(async () => {
        await Promise.resolve();
      });
      expect(signal?.aborted).toBe(true);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });
  });
});
