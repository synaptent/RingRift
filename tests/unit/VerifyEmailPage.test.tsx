import { act, render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { Link, MemoryRouter } from 'react-router-dom';
import VerifyEmailPage from '../../src/client/pages/VerifyEmailPage';

// The site navigation on this page asks who is signed in.
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

const fetchMock = jest.fn();
const realFetch = global.fetch;
const renderPage = (entry: string) =>
  render(
    <MemoryRouter initialEntries={[entry]}>
      <VerifyEmailPage />
      <Link to="/verify-email?token=next">Open another link</Link>
    </MemoryRouter>
  );
const confirm = () => fireEvent.click(screen.getByRole('button', { name: 'Confirm my email' }));

beforeEach(() => {
  fetchMock.mockReset();
  global.fetch = fetchMock as unknown as typeof fetch;
});
afterEach(() => {
  global.fetch = realFetch;
});

const confirmed = { ok: true, status: 200, json: async () => ({ success: true }) };

it('confirms only after a click', async () => {
  fetchMock.mockResolvedValue(confirmed);
  renderPage('/verify-email?token=a%2Bb');
  expect(fetchMock).not.toHaveBeenCalled();
  confirm();
  expect(await screen.findByText('Your email address is confirmed.')).toBeInTheDocument();
  expect(fetchMock).toHaveBeenCalledTimes(1);
  expect(fetchMock.mock.calls[0][0]).toBe('/api/auth/verify-email');
  expect(fetchMock.mock.calls[0][1].body).toBe('{"token":"a+b"}');
});

it('explains an expired link', async () => {
  fetchMock.mockResolvedValue({ ok: false, status: 400 });
  renderPage('/verify-email?token=old');
  confirm();
  expect(await screen.findByText(/has expired, was already used/)).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'resetting your password' })).toHaveAttribute(
    'href',
    '/forgot-password'
  );
});

it.each([
  ['a server error', () => fetchMock.mockResolvedValue({ ok: false, status: 503 })],
  ['a network failure', () => fetchMock.mockRejectedValue(new Error('offline'))],
])('lets the reader retry after %s', async (_name, arrange) => {
  arrange();
  renderPage('/verify-email?token=t');
  confirm();
  expect(await screen.findByText(/Please try again/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Confirm my email' })).toBeEnabled();
});

it('offers no button without a token', () => {
  renderPage('/verify-email');
  expect(screen.getByText(/is not valid/)).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'resetting your password' })).toHaveAttribute(
    'href',
    '/forgot-password'
  );
  expect(screen.queryByRole('button', { name: 'Confirm my email' })).not.toBeInTheDocument();
});

const openAnother = () => fireEvent.click(screen.getByRole('link', { name: 'Open another link' }));
const success = 'Your email address is confirmed.';

it('treats a blank token as missing and clears the warning on a valid link', () => {
  renderPage('/verify-email?token=%20%20');
  expect(screen.getByText(/is not valid/)).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Confirm my email' })).not.toBeInTheDocument();
  openAnother();
  expect(screen.queryByText(/is not valid/)).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Confirm my email' })).toBeEnabled();
  expect(fetchMock).not.toHaveBeenCalled();
});

it('requires a fresh click for the next link after a successful confirmation', async () => {
  fetchMock.mockResolvedValue(confirmed);
  renderPage('/verify-email?token=first');
  confirm();
  expect(await screen.findByText(success)).toBeVisible();
  openAnother();
  expect(screen.queryByText(success)).not.toBeInTheDocument();
  expect(fetchMock).toHaveBeenCalledTimes(1);
  confirm();
  expect(await screen.findByText(success)).toBeVisible();
  expect(fetchMock.mock.calls[1][1].body).toBe('{"token":"next"}');
});

it.each([confirmed, { ok: false, status: 400 }])(
  'ignores a late $status reply for another link',
  async (reply) => {
    let release!: (value: unknown) => void;
    fetchMock.mockReturnValueOnce(
      new Promise((resolve) => {
        release = resolve;
      })
    );
    renderPage('/verify-email?token=old');
    confirm();
    openAnother();
    await act(async () => {
      release(reply);
    });
    expect(screen.queryByText(success)).not.toBeInTheDocument();
    expect(screen.queryByText(/is not valid/)).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Confirm my email' })).toBeEnabled();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
  }
);

it.each([null, {}, { success: false }, { success: 'true' }])(
  'does not claim confirmation after a 200 containing %j',
  async (body) => {
    fetchMock.mockResolvedValue({ ok: true, status: 200, json: async () => body });
    renderPage('/verify-email?token=first');
    confirm();
    expect(await screen.findByText(/couldn’t confirm/i)).toBeVisible();
    expect(screen.queryByText(success)).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  }
);

it.each(['request', 'body'])(
  'leaves a stalled %s retryable without repeating the confirmation',
  async (stage) => {
    jest.useFakeTimers();
    try {
      let release!: () => void;
      const late = new Promise<void>((resolve) => {
        release = resolve;
      });
      fetchMock.mockImplementationOnce(async () => {
        if (stage === 'request') await late;
        return { ...confirmed, json: () => late.then(() => ({ success: true })) };
      });
      renderPage('/verify-email?token=first');
      confirm();
      await act(async () => {
        await Promise.resolve();
        jest.advanceTimersByTime(15000);
      });
      expect(screen.getByText(/couldn’t confirm/i)).toBeVisible();
      expect(screen.getByRole('link', { name: 'Check your profile' })).toHaveAttribute(
        'href',
        '/profile'
      );
      expect(screen.getByRole('button', { name: 'Confirm my email' })).toBeEnabled();
      expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
      await act(async () => {
        release();
      });
      expect(screen.queryByText(success)).not.toBeInTheDocument();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      fetchMock.mockResolvedValueOnce(confirmed);
      await act(async () => {
        confirm();
      });
      expect(screen.getByText(success)).toBeVisible();
      expect(fetchMock).toHaveBeenCalledTimes(2);
    } finally {
      jest.useRealTimers();
    }
  }
);
