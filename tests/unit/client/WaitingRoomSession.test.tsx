import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { WaitingRoom } from '../../../src/client/components/backend/WaitingRoom';
import api from '../../../src/client/services/api';
import { createTestPlayer } from '../../utils/fixtures';

const host = createTestPlayer(1);
const visitor = createTestPlayer(2);
const original = api.defaults.adapter;
const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
const writeText = jest.fn<Promise<void>, [string]>();
const reads: unknown[] = [];

function signIn(userId: string, version = 'initial') {
  const token = 'header.' + btoa(JSON.stringify({ userId })) + '.' + version;
  localStorage.setItem('token', token);
  return token;
}

function respond(beforeReply?: () => void) {
  api.defaults.adapter = async (config) => {
    reads.push([config.url, config.headers.Authorization]);
    beforeReply?.();
    const game = {
      id: 'room',
      player1Id: host.id,
      inviteCode: 'host-abc',
      maxPlayers: 3,
      allowSpectators: true,
      status: 'waiting',
    };
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data: { success: true, data: { game } },
    };
  };
}

function room(userId: string | undefined, players = [host]) {
  return (
    <MemoryRouter>
      <WaitingRoom gameId="room" boardLabel="Square" players={players} userId={userId} />
    </MemoryRouter>
  );
}
const link = /join\/host-abc/;
const copy = () => screen.getByRole('button', { name: /copy (the )?invite/i });
function expectRetired() {
  expect(screen.queryByText(link)).toBeNull();
  expect(screen.queryByText(/seats filled/)).toBeNull();
  expect(screen.queryByRole('button')).toBeNull();
  expect(screen.getByText(/your sign-in changed/i)).toBeVisible();
}

beforeEach(() => {
  writeText.mockReset().mockResolvedValue(undefined);
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  reads.length = 0;
  signIn(host.id);
  respond();
});
afterEach(() => {
  if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
  else Reflect.deleteProperty(navigator, 'clipboard');
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.removeItem('token');
});

it('never borrows another tab’s account for a guest waiting on the socket', async () => {
  render(room(undefined));
  await act(async () => {});
  expect(reads).toEqual([]);
  expect(screen.getByText(host.username)).toBeVisible();
  expect(screen.queryByText(link)).toBeNull();
});

it('allows an authenticated spectator to see capacity without invitation controls', async () => {
  const token = signIn('observer');
  render(room('observer'));
  expect(await screen.findByText(/1 of 3 seats filled/)).toBeVisible();
  expect(reads).toEqual([['/games/room', 'Bearer ' + token]]);
  expect(screen.queryByText(link)).toBeNull();
  expect(screen.queryByRole('button')).toBeNull();
});

it.each(['before', 'queued', 'response'] as const)(
  'isolates a replacement account at %s',
  async (when) => {
    if (when === 'before') signIn(visitor.id);
    if (when === 'response') respond(() => signIn(visitor.id));
    render(room(host.id));
    if (when === 'queued') signIn(visitor.id);
    await act(async () => {});
    expect(reads).toHaveLength(when === 'response' ? 1 : 0);
    expectRetired();
  }
);

it.each(['storage', 'clear', 'visible', 'roster'] as const)(
  'retires a confirmed private invite on %s',
  async (when) => {
    const view = render(room(host.id));
    expect(await screen.findByText(link)).toBeVisible();
    signIn(visitor.id);
    if (when === 'clear') localStorage.clear();
    if (when === 'roster') view.rerender(room(host.id, [host, visitor]));
    else if (when === 'visible') fireEvent(document, new Event('visibilitychange'));
    else fireEvent(window, new StorageEvent('storage', { key: when === 'clear' ? null : 'token' }));
    await act(async () => {});
    expectRetired();
    expect(reads).toHaveLength(1);
  }
);

it('withholds the invite even when a refresh fails after the account changes', async () => {
  const view = render(room(host.id));
  expect(await screen.findByText(link)).toBeVisible();
  respond(() => {
    signIn(visitor.id);
    throw new Error('offline');
  });
  view.rerender(room(host.id, [host, visitor]));
  await act(async () => {});
  expectRetired();
});

it('checks the account at copy time before the storage event arrives', async () => {
  render(room(host.id));
  expect(await screen.findByText(link)).toBeVisible();
  signIn(visitor.id);
  await act(async () => {
    fireEvent.click(copy());
  });
  expect(writeText).not.toHaveBeenCalled();
  expectRetired();
});

it('keeps a renewed host session usable and copies only the current link', async () => {
  render(room(host.id));
  expect(await screen.findByText(link)).toBeVisible();
  signIn(host.id, 'renewed');
  fireEvent(window, new StorageEvent('storage', { key: 'token' }));
  await act(async () => {
    fireEvent.click(copy());
  });
  expect(writeText.mock.calls).toEqual([[window.location.origin + '/join/host-abc']]);
  expect(reads).toHaveLength(1);
});

it('blocks manual copy after logout while a link is selected', async () => {
  render(room(host.id));
  const selected = await screen.findByText(link);
  localStorage.removeItem('token');
  expect(fireEvent.copy(selected)).toBe(false);
  expectRetired();
});

it('requires a fresh confirmation when the original host signs back in', async () => {
  render(room(host.id));
  expect(await screen.findByText(link)).toBeVisible();
  localStorage.removeItem('token');
  fireEvent(window, new StorageEvent('storage', { key: 'token' }));
  expectRetired();
  respond(() => {
    throw new Error('offline');
  });
  signIn(host.id, 'return');
  fireEvent(window, new StorageEvent('storage', { key: 'token' }));
  expect(await screen.findByRole('button', { name: 'Retry' })).toBeVisible();
  expect(screen.queryByText(link)).toBeNull();
  respond();
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  expect(await screen.findByText(link)).toBeVisible();
  expect(reads).toHaveLength(3);
});

it('allows a new guest player to load their own details after a sign-in change', async () => {
  const page = render(room(host.id));
  expect(await screen.findByText(link)).toBeVisible();
  const token = signIn(visitor.id);
  fireEvent(window, new StorageEvent('storage', { key: 'token' }));
  expectRetired();
  page.rerender(room(visitor.id, [host, visitor]));
  expect(await screen.findByText(/2 of 3 seats filled/)).toBeVisible();
  expect(screen.queryByText(link)).toBeNull();
  expect(reads[1]).toEqual(['/games/room', 'Bearer ' + token]);
});

it.each(['same account', 'new account'])(
  'hides the invite and second cancel after an unreadable cancellation (%s)',
  async (viewer) => {
    render(room(host.id));
    await screen.findByText(link);
    const send = api.defaults.adapter as import('axios').AxiosAdapter;
    let finish!: () => void;
    const pending = new Promise<void>((resolve) => {
      finish = resolve;
    });
    api.defaults.adapter = async (config) => {
      const result = await send(config);
      if (config.method === 'post') return { ...result, data: '<html>gateway</html>' };
      await pending;
      return result;
    };
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Cancel game' }));
    });
    expect(reads).toEqual(
      ['/games/room', '/games/room/leave', '/games/room'].map((url) => [url, expect.any(String)])
    );
    expect(screen.queryByText(link)).toBeNull();
    expect(screen.queryByRole('button')).toBeNull();
    expect(screen.getByRole('link', { name: 'Back to lobby' })).toBeVisible();
    if (viewer === 'new account') {
      signIn(visitor.id);
      fireEvent(window, new StorageEvent('storage', { key: 'token' }));
    }
    await act(async () => finish());
    if (viewer === 'new account') {
      expectRetired();
      expect(reads).toHaveLength(3);
      return;
    }
    expect(copy()).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Cancel game' })).toBeEnabled();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(reads).toHaveLength(3);
  }
);
