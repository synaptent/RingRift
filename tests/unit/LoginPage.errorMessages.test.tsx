/**
 * LoginPage error messages: what the user sees for each code POST /api/auth/login can return.
 *
 * Errors are built the way the axios-based client throws them (an Error whose `response.data`
 * is the server body `{ success: false, error: { code, message } }`) and read through the real
 * extractErrorCode / extractErrorMessage.
 *
 * The page has no other unit test; tests/unit/App.authRouting.test.tsx mocks the page out.
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import LoginPage from '../../src/client/pages/LoginPage';

const mockLogin = jest.fn();

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ login: mockLogin }),
}));

function apiClientError(status: number, body: unknown): Error {
  return Object.assign(new Error(`Request failed with status code ${status}`), {
    response: { status, data: body },
  });
}

function serverError(status: number, code: string, message: string): Error {
  return apiClientError(status, { success: false, error: { code, message } });
}

async function submitLogin() {
  render(
    <MemoryRouter>
      <LoginPage />
    </MemoryRouter>
  );
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'a@example.com' } });
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'Secret123' } });
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
  await waitFor(() => expect(mockLogin).toHaveBeenCalledTimes(1));
}

describe('LoginPage error messages', () => {
  beforeEach(() => {
    mockLogin.mockReset();
  });

  it.each([
    [
      'AUTH_INVALID_CREDENTIALS',
      401,
      'Invalid credentials',
      'Invalid email or password. Please try again.',
    ],
    [
      'AUTH_ACCOUNT_DEACTIVATED',
      401,
      'Account is deactivated',
      'Your account has been deactivated. Please contact support.',
    ],
    [
      'AUTH_LOGIN_LOCKED_OUT',
      429,
      'Too many failed login attempts. Please try again later.',
      'Your account has been temporarily locked due to too many failed login attempts. Please try again later.',
    ],
  ])('shows the friendly message for server code %s', async (code, status, text, friendly) => {
    mockLogin.mockRejectedValue(serverError(status, code, text));
    await submitLogin();
    expect((await screen.findByRole('alert')).textContent).toBe(friendly);
    expect(screen.queryByText(text)).toBeNull();
  });

  it.each([
    ['INVALID_CREDENTIALS', 'server text for legacy INVALID_CREDENTIALS'],
    ['AUTH_ACCOUNT_LOCKED', 'server text for legacy AUTH_ACCOUNT_LOCKED'],
    ['AUTH_EMAIL_NOT_VERIFIED', 'server text for AUTH_EMAIL_NOT_VERIFIED'],
    ['AUTH_USER_NOT_FOUND', 'server text for AUTH_USER_NOT_FOUND'],
    ['RATE_LIMIT_EXCEEDED', 'server text for RATE_LIMIT_EXCEEDED'],
  ])('shows the server text, not a friendly message, for code %s', async (code, text) => {
    mockLogin.mockRejectedValue(serverError(400, code, text));
    await submitLogin();
    expect((await screen.findByRole('alert')).textContent).toBe(text);
  });

  it.each([
    ['SERVER_DATABASE_UNAVAILABLE', 500, 'Database not available'],
    ['VALIDATION_FAILED', 400, 'Invalid email address'],
  ])('shows the server text for unmapped code %s', async (code, status, text) => {
    mockLogin.mockRejectedValue(serverError(status, code, text));
    await submitLogin();
    expect((await screen.findByRole('alert')).textContent).toBe(text);
  });

  it('shows the server text when the body has a message but no code', async () => {
    mockLogin.mockRejectedValue(apiClientError(502, { error: { message: 'Bad gateway text' } }));
    await submitLogin();
    expect(screen.getByRole('alert').textContent).toBe('Bad gateway text');
  });

  it('shows the default message when the error has no code and no text', async () => {
    mockLogin.mockRejectedValue(new Error(''));
    await submitLogin();
    expect((await screen.findByRole('alert')).textContent).toBe(
      'Could not sign in. Check your email and password, then try again.'
    );
  });

  it('shows "Signing in…" and a disabled button while pending, then re-enables it after a failure', async () => {
    let rejectLogin: (reason: Error) => void = () => undefined;
    mockLogin.mockReturnValue(
      new Promise<void>((_resolve, reject) => {
        rejectLogin = reject;
      })
    );
    await submitLogin();
    const pendingButton = screen.getByRole('button', { name: 'Signing in…' });
    expect(pendingButton).toBeDisabled();

    rejectLogin(serverError(401, 'AUTH_INVALID_CREDENTIALS', 'Invalid credentials'));

    const button = await screen.findByRole('button', { name: 'Sign in' });
    expect(button).toBeEnabled();
    expect(screen.getByRole('alert').textContent).toBe(
      'Invalid email or password. Please try again.'
    );
  });

  it('shows no error and re-enables the button after a successful login', async () => {
    mockLogin.mockResolvedValue(undefined);
    await submitLogin();
    const button = await screen.findByRole('button', { name: 'Sign in' });
    expect(button).toBeEnabled();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('clears an earlier error when the next attempt succeeds', async () => {
    mockLogin.mockRejectedValueOnce(
      serverError(401, 'AUTH_INVALID_CREDENTIALS', 'Invalid credentials')
    );
    mockLogin.mockResolvedValueOnce(undefined);
    await submitLogin();
    expect(await screen.findByRole('alert')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
    await waitFor(() => expect(mockLogin).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
  });
});
