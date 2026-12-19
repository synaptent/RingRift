/**
 * RegisterPage error messages: what the user sees for each code POST /api/auth/register can return.
 *
 * Errors are built the way the axios-based client throws them (an Error whose `response.data`
 * is the server body `{ success: false, error: { code, message } }`) and read through the real
 * extractErrorCode / extractErrorMessage.
 *
 * The page has no other unit test; tests/unit/App.authRouting.test.tsx does not render it.
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import RegisterPage from '../../src/client/pages/RegisterPage';

const mockRegister = jest.fn();

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ register: mockRegister }),
}));

function apiClientError(status: number, body: unknown): Error {
  return Object.assign(new Error(`Request failed with status code ${status}`), {
    response: { status, data: body },
  });
}

function serverError(status: number, code: string, message: string): Error {
  return apiClientError(status, { success: false, error: { code, message } });
}

async function submitRegistration() {
  render(
    <MemoryRouter>
      <RegisterPage />
    </MemoryRouter>
  );
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'a@example.com' } });
  fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'player_one' } });
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'Secret123' } });
  fireEvent.change(screen.getByLabelText('Confirm password'), { target: { value: 'Secret123' } });
  fireEvent.click(screen.getByRole('button', { name: 'Create account' }));
  await waitFor(() => expect(mockRegister).toHaveBeenCalledTimes(1));
}

describe('RegisterPage error messages', () => {
  beforeEach(() => {
    mockRegister.mockReset();
  });

  it.each([
    [
      'RESOURCE_USERNAME_EXISTS',
      409,
      'Username already taken',
      'This username is already taken. Please choose another.',
    ],
    [
      'RATE_LIMIT_EXCEEDED',
      429,
      'Too many requests, please try again later',
      'Too many attempts. Please wait before trying again.',
    ],
  ])('shows the friendly message for server code %s', async (code, status, text, friendly) => {
    mockRegister.mockRejectedValue(serverError(status, code, text));
    await submitRegistration();
    expect((await screen.findByRole('alert')).textContent).toBe(friendly);
    expect(screen.queryByText(text)).toBeNull();
  });

  // NOTE(owner): src/server/routes/auth.ts:343 (email found by the pre-check) and :389 (unique
  // violation on create) both send legacy code EMAIL_EXISTS, which errorCodes.ts:375 turns into
  // RESOURCE_EMAIL_EXISTS, with different texts. The page cannot tell them apart, so it leaves the
  // code unmapped and shows the server's text. The pre-check ignores rows with deletedAt set
  // (auth.ts:334-338) and DataRetentionService.ts:264-271 sets deletedAt and isActive without
  // changing the email; I did not read the schema, so whether such a row trips the unique
  // constraint at :389 is cause not established.
  it.each([['Email already registered'], ['Email or username already registered']])(
    'shows the server text "%s" for code RESOURCE_EMAIL_EXISTS',
    async (text) => {
      mockRegister.mockRejectedValue(serverError(409, 'RESOURCE_EMAIL_EXISTS', text));
      await submitRegistration();
      expect((await screen.findByRole('alert')).textContent).toBe(text);
    }
  );

  it.each([
    ['EMAIL_ALREADY_EXISTS', 'server text for legacy EMAIL_ALREADY_EXISTS'],
    ['USERNAME_ALREADY_EXISTS', 'server text for legacy USERNAME_ALREADY_EXISTS'],
    ['WEAK_PASSWORD', 'server text for legacy WEAK_PASSWORD'],
    ['INVALID_EMAIL', 'server text for legacy INVALID_EMAIL'],
    ['INVALID_USERNAME', 'server text for legacy INVALID_USERNAME'],
    ['PASSWORDS_DO_NOT_MATCH', 'server text for legacy PASSWORDS_DO_NOT_MATCH'],
  ])('shows the server text, not a friendly message, for code %s', async (code, text) => {
    mockRegister.mockRejectedValue(serverError(400, code, text));
    await submitRegistration();
    expect((await screen.findByRole('alert')).textContent).toBe(text);
  });

  // NOTE(owner): the register route validates with RegisterSchema through validateBody
  // (src/server/routes/auth.ts:323), and the error handler answers a Zod failure with code
  // VALIDATION_FAILED and the first issue's message (src/server/middleware/errorHandler.ts:136-143).
  // The field is only in error.details, which the page does not read, so the page shows the
  // server's text for every validation failure.
  it.each([
    ['Password must be at least 8 characters'],
    ['Invalid email address'],
    ['Username can only contain letters, numbers, underscores, and hyphens'],
    ["Passwords don't match"],
  ])('shows the server text "%s" for a VALIDATION_FAILED response', async (text) => {
    mockRegister.mockRejectedValue(serverError(400, 'VALIDATION_FAILED', text));
    await submitRegistration();
    expect((await screen.findByRole('alert')).textContent).toBe(text);
  });

  it('shows the server text for unmapped code SERVER_DATABASE_UNAVAILABLE', async () => {
    mockRegister.mockRejectedValue(
      serverError(500, 'SERVER_DATABASE_UNAVAILABLE', 'Database not available')
    );
    await submitRegistration();
    expect((await screen.findByRole('alert')).textContent).toBe('Database not available');
  });

  it('shows the server text when the body has a message but no code', async () => {
    mockRegister.mockRejectedValue(apiClientError(502, { error: { message: 'Bad gateway text' } }));
    await submitRegistration();
    expect(screen.getByRole('alert').textContent).toBe('Bad gateway text');
  });

  it('shows the default message when the error has no code and no text', async () => {
    mockRegister.mockRejectedValue(new Error(''));
    await submitRegistration();
    expect((await screen.findByRole('alert')).textContent).toBe(
      'Registration failed. Please check your details and try again.'
    );
  });

  it('shows "Creating account…" and a disabled button while pending, then re-enables it after a failure', async () => {
    let rejectRegister: (reason: Error) => void = () => undefined;
    mockRegister.mockReturnValue(
      new Promise<void>((_resolve, reject) => {
        rejectRegister = reject;
      })
    );
    await submitRegistration();
    expect(screen.getByRole('button', { name: 'Creating account…' })).toBeDisabled();

    rejectRegister(serverError(409, 'RESOURCE_USERNAME_EXISTS', 'Username already taken'));

    const button = await screen.findByRole('button', { name: 'Create account' });
    expect(button).toBeEnabled();
    expect(screen.getByRole('alert').textContent).toBe(
      'This username is already taken. Please choose another.'
    );
  });

  it('removes an earlier error while the next submit is pending', async () => {
    mockRegister.mockRejectedValueOnce(
      serverError(409, 'RESOURCE_USERNAME_EXISTS', 'Username already taken')
    );
    mockRegister.mockReturnValueOnce(new Promise<void>(() => undefined));
    await submitRegistration();
    expect(await screen.findByRole('alert')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Create account' }));
    await waitFor(() => expect(mockRegister).toHaveBeenCalledTimes(2));

    expect(screen.getByRole('button', { name: 'Creating account…' })).toBeDisabled();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('shows no error and re-enables the button after a successful registration', async () => {
    mockRegister.mockResolvedValue(undefined);
    await submitRegistration();
    const button = await screen.findByRole('button', { name: 'Create account' });
    expect(button).toBeEnabled();
    expect(screen.queryByRole('alert')).toBeNull();
  });
});
