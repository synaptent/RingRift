import { EventEmitter } from 'events';
import { useLayoutEffect, type ReactNode } from 'react';
import { QueryClient } from '@tanstack/react-query';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import AppRoot from '../../../src/client/AppRoot';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { useBackendConnectionShell } from '../../../src/client/hooks/useBackendConnectionShell';

const mockOpen = jest.fn();
const mockProfile = jest.fn();
const mockBeforeConnect = jest.fn();
jest.mock('socket.io-client', () => ({ io: (...args: unknown[]) => mockOpen(...args) }));
jest.mock('../../../src/client/services/api', () => ({
  authApi: { getProfile: () => mockProfile() },
}));
jest.mock('@tanstack/react-query-devtools', () => ({ ReactQueryDevtools: () => null }));
jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  SandboxProvider: ({ children }: { children: ReactNode }) => children,
}));

// The app is still showing the loaded profile. A second tab can write a
// different token before the connection effect, with its event still queued.
function MockRoom() {
  useLayoutEffect(() => {
    mockBeforeConnect();
  }, []);
  const { error, reconnect, connectionStatus } = useBackendConnectionShell('room');
  return (
    <>
      <button onClick={reconnect}>Retry</button>
      <div role="status">{connectionStatus}</div>
      {error && <div role="alert">{error}</div>}
    </>
  );
}

function MockApp() {
  const { user, isLoading } = useAuth();
  if (isLoading) return null;
  return (
    <>
      <span>{user?.id ?? 'guest'}</span>
      <MockRoom />
    </>
  );
}

jest.mock('../../../src/client/App', () => ({ __esModule: true, default: MockApp }));

const token = (userId: string, version = 1) =>
  'test.' + btoa(JSON.stringify({ userId, version })) + '.sig';
const alice = token('alice');
const renewal = token('alice', 2);
const bob = token('bob');

async function start(next: string | null, guest = false) {
  if (!guest) {
    localStorage.setItem('token', alice);
    mockProfile.mockResolvedValueOnce({ id: 'alice' });
  }
  mockOpen.mockImplementation(() =>
    Object.assign(new EventEmitter(), {
      io: new EventEmitter(),
      disconnect: jest.fn(),
      connected: false,
    })
  );
  mockBeforeConnect.mockImplementationOnce(() => {
    if (next) localStorage.setItem('token', next);
    else localStorage.removeItem('token');
  });
  await act(async () => {
    render(<AppRoot queryClient={new QueryClient()} />);
  });
  expect(screen.getByText(guest ? 'guest' : 'alice')).toBeVisible();
}

afterEach(() => {
  localStorage.removeItem('token');
  mockProfile.mockReset();
  mockBeforeConnect.mockReset();
  mockOpen.mockReset();
});

it.each([
  ['a different account', bob],
  ['sign out', null],
  ['an unreadable token', 'invalid'],
])('refuses initial connection and Retry after %s', async (_reason, next) => {
  await start(next);
  expect(mockOpen).not.toHaveBeenCalled();
  expect(screen.getByRole('alert')).toHaveTextContent(/sign-in/i);
  expect(screen.getByRole('status')).toHaveTextContent('disconnected');
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  });
  expect(mockOpen).not.toHaveBeenCalled();
  expect(screen.getByRole('status')).toHaveTextContent('disconnected');
});

it('does not let a guest spectator borrow a new sign-in', async () => {
  await start(bob, true);
  expect(mockOpen).not.toHaveBeenCalled();
  expect(screen.getByRole('alert')).toHaveTextContent(/sign in/i);
});

it.each([alice, renewal])(
  'opens with current credentials for the displayed account (%#)',
  async (next) => {
    await start(next);
    expect(mockOpen).toHaveBeenCalledTimes(1);
    expect(mockOpen.mock.calls[0][1].auth).toEqual({ token: next });
    expect(screen.queryByRole('alert')).toBeNull();
  }
);

it('allows Retry once storage belongs to the displayed account again', async () => {
  await start(bob);
  expect(mockOpen).not.toHaveBeenCalled();
  localStorage.setItem('token', renewal);
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  });
  expect(mockOpen).toHaveBeenCalledTimes(1);
  expect(mockOpen.mock.calls[0][1].auth).toEqual({ token: renewal });
  expect(screen.queryByRole('alert')).toBeNull();
});

it('opens only once the new profile has actually arrived', async () => {
  await start(bob);
  expect(mockOpen).not.toHaveBeenCalled();
  mockProfile.mockResolvedValueOnce({ id: 'bob' });
  await act(async () => {
    window.dispatchEvent(
      new StorageEvent('storage', { key: 'token', oldValue: alice, newValue: bob })
    );
  });
  expect(screen.getByText('bob')).toBeVisible();
  expect(mockOpen).toHaveBeenCalledTimes(1);
  expect(mockOpen.mock.calls[0][1].auth).toEqual({ token: bob });
  expect(screen.queryByRole('alert')).toBeNull();
});
