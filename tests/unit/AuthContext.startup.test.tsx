import { act, render, waitFor } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../src/client/contexts/AuthContext';
import { authApi } from '../../src/client/services/api';
import { AUTH_UNAUTHORIZED_EVENT } from '../../src/client/utils/authEvents';

jest.mock('../../src/client/services/api', () => ({
  __esModule: true,
  authApi: { getProfile: jest.fn(), login: jest.fn(), register: jest.fn() },
}));

const getProfile = authApi.getProfile as jest.Mock;
const USER = { id: 'u1', username: 'alice', email: 'a@example.com' };

let latest: ReturnType<typeof useAuth>;
function Probe() {
  latest = useAuth();
  return null;
}

function renderProvider() {
  return render(
    <AuthProvider>
      <Probe />
    </AuthProvider>
  );
}

const httpError = (status: number) =>
  Object.assign(new Error(`HTTP ${status}`), { response: { status } });

describe('AuthProvider start-up profile request', () => {
  beforeEach(() => {
    localStorage.clear();
    getProfile.mockReset();
  });

  it('sets the user and keeps the token when the profile loads', async () => {
    localStorage.setItem('token', 'tok');
    getProfile.mockResolvedValue(USER);
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(latest.user).toEqual(USER);
    expect(localStorage.getItem('token')).toBe('tok');
  });

  it('removes the token when the credentials are rejected with 401', async () => {
    localStorage.setItem('token', 'tok');
    getProfile.mockRejectedValue(httpError(401));
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  it.each([
    ['a network error', new Error('Network Error')],
    ['a 500', httpError(500)],
    ['a 503', httpError(503)],
    ['a 429', httpError(429)],
    ['a string', 'boom'],
    ['undefined', undefined],
  ])('keeps the token when the request fails with %s', async (_name, failure) => {
    localStorage.setItem('token', 'tok');
    getProfile.mockRejectedValue(failure);
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBe('tok');
  });

  it('does not request the profile without a token', async () => {
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(getProfile).not.toHaveBeenCalled();
    expect(latest.user).toBeNull();
  });

  it('still clears the token and user on the unauthorized event', async () => {
    localStorage.setItem('token', 'tok');
    getProfile.mockResolvedValue(USER);
    renderProvider();
    await waitFor(() => expect(latest.user).toEqual(USER));
    act(() => {
      window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT));
    });
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });
});
