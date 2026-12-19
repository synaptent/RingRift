import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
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
