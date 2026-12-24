import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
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

it('confirms only after a click', async () => {
  fetchMock.mockResolvedValue({ ok: true, status: 200 });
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
  expect(screen.queryByRole('button', { name: 'Confirm my email' })).not.toBeInTheDocument();
});
