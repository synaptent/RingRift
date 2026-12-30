import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, useLocation, useNavigationType } from 'react-router-dom';
import { WaitingRoom } from '../../src/client/components/backend/WaitingRoom';
import { gameApi } from '../../src/client/services/api';
import type { Game, Player } from '../../src/shared/types/game';

jest.mock('../../src/client/services/api');
const get = jest.mocked(gameApi.getGame);
const leave = jest.mocked(gameApi.leaveGame);
const host = { id: 'A', playerNumber: 1, username: 'Host A', type: 'human' } as Player;
const guest = { id: 'B', playerNumber: 2, username: 'Guest B', type: 'human' } as Player;
const details = {
  id: 'room',
  player1Id: 'A',
  status: 'waiting',
  inviteCode: 'invite-a',
  maxPlayers: 3,
  allowSpectators: false,
} as Game;
function signIn(userId: string) {
  localStorage.setItem('token', 'header.' + btoa(JSON.stringify({ userId })) + '.test');
}
afterEach(() => localStorage.removeItem('token'));

function view(players: Player[], userId = 'A', connected = true) {
  signIn(userId);
  return (
    <MemoryRouter>
      <WaitingRoom
        connected={connected}
        gameId="room"
        boardLabel="Small Hex"
        players={players}
        userId={userId}
      />
    </MemoryRouter>
  );
}
beforeEach(() => {
  get.mockReset().mockResolvedValue(details);
  leave.mockReset();
});

describe('waiting room departure press', () => {
  // userEvent installs a clipboard stub. Restore the environment for manual copying.
  const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  afterEach(() => {
    if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
    else Reflect.deleteProperty(navigator, 'clipboard');
  });
  const button = (name: string) => screen.getByRole('button', { name });
  beforeEach(() => leave.mockReturnValue(new Promise<void>(() => {})));

  it.each([
    { change: 'guest arrives', before: [host], after: [host, guest], input: 'pointer' },
    { change: 'guest leaves', before: [host, guest], after: [host], input: 'space' },
    {
      change: 'next host changes',
      before: [host, guest],
      after: [host, { ...guest, id: 'C' }],
      input: 'space',
    },
    {
      change: 'host leaves',
      before: [host, guest],
      after: [{ ...guest, playerNumber: 1 }],
      input: 'pointer',
    },
  ])('requires a new $input press when the $change', async ({ change, before, after, input }) => {
    const user = userEvent.setup();
    const id = change === 'host leaves' ? 'B' : 'A';
    const room = render(view(before, id));
    await act(async () => {});
    const old = button(before.length === 1 ? 'Cancel game' : 'Leave game');
    if (input === 'space') {
      old.focus();
      await user.keyboard('[Space>]');
    } else await user.pointer({ target: old, keys: '[MouseLeft>]' });
    if (id === 'B') get.mockResolvedValueOnce({ ...details, player1Id: 'B' });
    room.rerender(view(after, id));
    await act(async () => {});
    const next = button(after.length === 1 ? 'Cancel game' : 'Leave game');
    if (input === 'space') await user.keyboard('[/Space]');
    else await user.pointer({ target: next, keys: '[/MouseLeft]' });
    expect(leave).not.toHaveBeenCalled();
    expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
    await user.click(next);
    expect(leave.mock.calls).toEqual([['room', 'waiting', id]]);
  });

  it.each(['new guest', 'same roster', 'focus moved'])(
    'handles delayed HTTP confirmation (%s)',
    async (scenario) => {
      let finish!: () => void;
      get.mockReturnValueOnce(
        new Promise<Game>((resolve) => {
          finish = () =>
            resolve(scenario === 'same roster' ? details : { ...details, player2Id: 'B' });
        })
      );
      const user = userEvent.setup();
      render(view([host]));
      const back = screen.getByRole('link', { name: 'Back to lobby' });
      button('Cancel game').focus();
      if (scenario === 'focus moved') back.focus();
      else await user.keyboard('[Space>]');
      await act(async () => finish());
      if (scenario !== 'focus moved') await user.keyboard('[/Space]');
      if (scenario === 'same roster') {
        expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);
      } else {
        expect(leave).not.toHaveBeenCalled();
        expect(button('Leave game')).toBeEnabled();
        expect(
          scenario === 'focus moved' ? back : screen.getByRole('heading', { level: 1 })
        ).toHaveFocus();
      }
    }
  );
});

describe('same-size waiting room updates', () => {
  const incoming = { ...guest, id: 'C', username: 'Guest C' };
  const nextRoom = { ...details, player2Id: 'C', inviteCode: 'fresh-cc' };

  it('reopens a seat when a new guest replaces an older full roster', async () => {
    get
      .mockResolvedValueOnce({ ...details, player2Id: 'B', player3Id: 'D' })
      .mockResolvedValueOnce(nextRoom);
    const room = render(view([host, guest]));
    await act(async () => {});
    expect(screen.getByText(/3 of 3 seats filled/)).toBeVisible();
    room.rerender(view([host, incoming]));
    await act(async () => {});
    expect(screen.getByText(/2 of 3 seats filled/)).toBeVisible();
    expect(screen.getByText(/join\/fresh-cc/)).toBeVisible();
    expect(get).toHaveBeenCalledTimes(2);
  });

  it.each(['refusal', 'full roster'])('ignores a late %s for the old guest', async (result) => {
    let finish!: () => void;
    get
      .mockReturnValueOnce(
        new Promise<Game>((resolve, reject) => {
          finish = () => {
            if (result === 'refusal') reject({ response: { status: 403 } });
            else resolve({ ...details, player2Id: 'B', player3Id: 'D' });
          };
        })
      )
      .mockResolvedValueOnce(nextRoom);
    const room = render(view([host, guest]));
    const old = get.mock.calls[0][1];
    room.rerender(view([host, incoming]));
    await act(async () => finish());
    expect(old?.aborted).toBe(true);
    expect(screen.getByText('Guest C')).toBeVisible();
    expect(screen.getByText(/join\/fresh-cc/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
  });

  it('withdraws a previous invite if the replacement roster loses access', async () => {
    get.mockResolvedValueOnce(details).mockRejectedValueOnce({ response: { status: 403 } });
    const room = render(view([host, guest]));
    await act(async () => {});
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
    room.rerender(view([host, incoming]));
    await act(async () => {});
    expect(screen.getByText('Room unavailable')).toBeVisible();
    expect(screen.queryByText(/join\//)).toBeNull();
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('discovers a missed start for a guest who kept their seat', async () => {
    const third = { ...incoming, playerNumber: 3 };
    get
      .mockResolvedValueOnce({ ...details, maxPlayers: 4, player2Id: 'B', player3Id: 'C' })
      .mockResolvedValueOnce({ ...details, status: 'active' });
    const room = render(view([host, guest, third], 'B'));
    await act(async () => {});
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
    room.rerender(view([host, guest, { ...third, id: 'D', username: 'Guest D' }], 'B'));
    await act(async () => {});
    expect(screen.getByRole('heading', { name: 'Game in progress' })).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
    expect(leave).not.toHaveBeenCalled();
  });

  it('does not fetch again for display or array order changes', async () => {
    const room = render(view([host, guest]));
    await act(async () => {});
    const press = screen.getByRole('button', { name: 'Leave game' });
    room.rerender(view([{ ...guest, username: 'Renamed' }, { ...host }]));
    await act(async () => {});
    expect(screen.getByText('Renamed')).toBeVisible();
    expect(screen.getByRole('button', { name: 'Leave game' })).toBe(press);
    expect(get).toHaveBeenCalledTimes(1);
  });
});

describe('waiting room keyboard return', () => {
  const copyButton = () => screen.getByRole('button', { name: /copy.*invite/i });
  const heading = () => screen.getByRole('heading', { level: 1 });

  it.each(['Copy', 'selected link'])(
    'keeps a player on the room when the last seat removes %s',
    async (control) => {
      get.mockResolvedValue({ ...details, maxPlayers: 2 });
      const room = render(view([host]));
      await act(async () => {});
      const copy = copyButton();
      copy.focus();
      if (control === 'selected link') {
        fireEvent.click(copy);
        const link = await screen.findByLabelText(/Select and copy/);
        link.focus();
        expect(link).toHaveFocus();
      }
      room.rerender(view([host, guest]));
      await act(async () => {});
      expect(copy).not.toBeInTheDocument();
      expect(screen.queryByRole('textbox')).toBeNull();
      expect(heading()).toHaveTextContent('Waiting for the game to start');
      expect(heading()).toHaveFocus();
    }
  );

  it.each(['replaced', 'started', 'denied', 'unchanged', 'moved'])(
    'keeps the right focus after an invite refresh (%s)',
    async (change) => {
      const room = render(view([host]));
      await act(async () => {});
      const before = copyButton();
      before.focus();
      const back = screen.getByRole('link', { name: 'Back to lobby' });
      if (change === 'moved') back.focus();
      if (change === 'denied') get.mockRejectedValueOnce({ response: { status: 403 } });
      if (change === 'started') get.mockResolvedValueOnce({ ...details, status: 'active' });
      if (change === 'replaced' || change === 'moved')
        get.mockResolvedValueOnce({ ...details, inviteCode: 'fresh-cc' });
      room.rerender(view([host, guest]));
      await act(async () => {});
      if (change === 'denied') expect(heading()).toHaveTextContent('Room unavailable');
      if (change === 'started') expect(heading()).toHaveTextContent('Game in progress');
      if (change === 'replaced') expect(copyButton()).not.toBe(before);
      const expected = change === 'moved' ? back : change === 'unchanged' ? before : heading();
      expect(expected).toHaveFocus();
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('explains a sign-in change that withdrew the focused invite', async () => {
    render(view([host]));
    await act(async () => {});
    copyButton().focus();
    signIn('B');
    await act(async () => {
      window.dispatchEvent(new StorageEvent('storage', { key: 'token' }));
    });
    expect(screen.getByRole('alert')).toHaveTextContent('Your sign-in changed');
    expect(screen.getByRole('alert')).toHaveFocus();
    expect(screen.queryByText(/join\//)).toBeNull();
  });

  it('keeps focus recovery out of a replacement session', async () => {
    const room = render(view([host]));
    await act(async () => {});
    copyButton().focus();
    room.rerender(view([host, guest], 'B'));
    await act(async () => {});
    expect(heading()).not.toHaveFocus();
    expect(screen.getByRole('button', { name: 'Leave game' })).not.toHaveFocus();
  });

  it('returns to the room title after a successful Retry', async () => {
    get.mockRejectedValueOnce(new Error('Offline'));
    render(view([host]));
    const retry = await screen.findByRole('button', { name: 'Retry' });
    retry.focus();
    fireEvent.click(retry);
    await act(async () => {});
    expect(retry).not.toBeInTheDocument();
    expect(copyButton()).toBeEnabled();
    expect(heading()).toHaveFocus();
  });
});

describe('waiting room invitation capacity', () => {
  const bot: Player = { ...guest, id: 'bot', type: 'ai', username: 'Bot' };
  const config = { aiOpponents: { count: 1 } };

  it.each([
    { players: [host], extra: { player2Id: 'B', player3Id: 'C' } },
    { players: [host, guest], extra: { gameState: config } },
    { players: [host, bot], extra: { player2Id: 'B', gameState: JSON.stringify(config) } },
    { players: [host, guest, { ...bot, playerNumber: 3 }], extra: {} },
  ])(
    'honors the last occupied seat even when one roster lags (case %#)',
    async ({ players, extra }) => {
      get.mockResolvedValueOnce({ ...details, ...extra } as Game);
      render(view(players));
      await act(async () => {});
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      expect(screen.queryByRole('button', { name: /copy.*invite/i })).toBeNull();
      expect(screen.getByText(/3 of 3 seats filled/)).toBeVisible();
      expect(screen.getByRole('heading', { name: 'Waiting for the game to start' })).toBeVisible();
      expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
      expect(screen.getAllByRole('listitem')).toHaveLength(players.length);
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('counts a live computer only once and restores the invite after a departure', async () => {
    const occupied = { ...details, gameState: config } as unknown as Game;
    get.mockResolvedValueOnce({ ...occupied, player3Id: 'C' }).mockResolvedValueOnce(occupied);
    const room = render(view([host, bot, { ...guest, id: 'C', playerNumber: 3 }]));
    expect(await screen.findByText(/3 of 3 seats filled/)).toBeVisible();
    expect(screen.queryByText(/join\/invite-a/)).toBeNull();
    room.rerender(view([host, bot]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    expect(screen.getByText(/2 of 3 seats filled/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Cancel game' })).toBeEnabled();
  });
});

it('ignores a stale read after the guest becomes host', async () => {
  let resolve!: (game: Game) => void;
  get
    .mockReturnValueOnce(
      new Promise<Game>((done) => {
        resolve = done;
      })
    )
    .mockResolvedValueOnce({ ...details, player1Id: 'B', inviteCode: 'fresh-b_' });
  const { rerender } = render(view([host, guest], 'B'));
  rerender(view([{ ...guest, playerNumber: 1 }], 'B'));
  expect(await screen.findByText(/join\/fresh-b_/)).toBeVisible();
  await act(async () => resolve(details));
  expect(screen.queryByText(/invite-a/)).toBeNull();
  expect(screen.getByRole('button', { name: 'Cancel game' })).toBeEnabled();
});

it('keeps observers out of the invite and leave controls', async () => {
  render(view([host, guest], 'viewer'));
  expect(await screen.findByText(/2 of 3 seats filled/)).toBeVisible();
  expect(screen.queryByRole('button')).toBeNull();
  expect(screen.queryByText(/join\//)).toBeNull();
});

it('counts a reserved AI seat, retries failed reads and offers manual copying', async () => {
  get.mockRejectedValueOnce(new Error('offline'));
  const bot: Player = { ...guest, type: 'ai', username: 'Bot' };
  render(view([host, bot]));
  fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));
  expect(await screen.findByText(/2 of 3 seats filled/)).toBeVisible();
  expect(screen.getByRole('button', { name: 'Cancel game' })).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Copy the invite link' }));
  expect(await screen.findByLabelText(/Select and copy/)).toHaveValue(
    window.location.origin + '/join/invite-a'
  );
});

it('a failed waiting-room departure never retries as an active resignation', async () => {
  leave.mockRejectedValueOnce(new Error('Status changed'));
  render(view([host, guest]));
  fireEvent.click(await screen.findByRole('button', { name: 'Leave game' }));
  await waitFor(() => expect(screen.getByRole('alert')).toBeVisible());
  expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);
  expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
});

describe('waiting detail integrity', () => {
  it.each([true, false])(
    'withdraws the invite on a stale host profile (public %s)',
    async (allowSpectators) => {
      const room = { ...details, allowSpectators, player1: { id: 'A', username: 'Host A' } };
      const legacy = { ...room, inviteCode: 'invite-b' };
      delete legacy.player1Id;
      get
        .mockResolvedValueOnce(room)
        .mockResolvedValueOnce({ ...room, player1Id: null } as unknown as Game)
        .mockResolvedValueOnce(legacy);
      const mounted = render(view([host]));
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
      mounted.rerender(view([host, guest]));
      await act(async () => {});
      expect(screen.queryByText(/join\//)).toBeNull();
      expect(screen.queryByRole('button', { name: /copy.*invite/i })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(await screen.findByText(/join\/invite-b/)).toBeVisible();
      expect(get).toHaveBeenCalledTimes(3);
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it.each([
    ['active', 'Game in progress'],
    ['paused', 'Game paused'],
    ['completed', 'Game ended'],
    ['finished', 'Game ended'],
    ['abandoned', 'Room closed'],
  ] as const)('retires the stale lobby when the room is %s', async (status, heading) => {
    // The final player can leave before the socket gets a replacement roster.
    const updated = { ...details, status };
    if (status === 'abandoned') delete updated.player1Id;
    get.mockResolvedValueOnce(updated);
    render(view([host]));
    await act(async () => {});
    expect(screen.queryByText('Waiting for players')).toBeNull();
    expect(screen.getByRole('heading', { name: heading })).toBeVisible();
    expect(screen.getByRole('link', { name: 'Back to lobby' })).toHaveAttribute('href', '/lobby');
    expect(screen.queryByRole('button')).toBeNull();
    expect(screen.queryByText(/join\//)).toBeNull();
    expect(leave).not.toHaveBeenCalled();
  });

  it('keeps a spectator on the same board when reloading a game that has started', async () => {
    get.mockResolvedValueOnce({ ...details, status: 'active' });
    signIn('observer');
    render(
      <MemoryRouter initialEntries={['/spectate/room?view=board']}>
        <WaitingRoom gameId="room" boardLabel="Small Hex" players={[host]} userId="observer" />
      </MemoryRouter>
    );
    await act(async () => {});
    expect(screen.getByRole('link', { name: 'Reload game' })).toHaveAttribute(
      'href',
      '/spectate/room?view=board'
    );
    expect(get).toHaveBeenCalledTimes(1);
  });

  it.each(['roster update', 'reconnect'])(
    'closes the room on database cancellation after a %s',
    async (trigger) => {
      const room = render(view([host]));
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
      if (trigger === 'reconnect') room.rerender(view([host], 'A', false));
      // GET /games/:id can return the database-only status without a host.
      get.mockResolvedValueOnce({ id: 'room', status: 'cancelled' } as unknown as Game);
      room.rerender(view(trigger === 'reconnect' ? [host] : [host, guest]));
      await act(async () => {});
      expect(screen.getByRole('heading')).toHaveTextContent('Room closed');
      expect(screen.getByRole('link', { name: 'Back to lobby' })).toHaveAttribute('href', '/lobby');
      expect(screen.queryByRole('link', { name: 'Reload game' })).toBeNull();
      expect(screen.queryByRole('button')).toBeNull();
      expect(screen.queryByText(/join\//)).toBeNull();
      expect(screen.queryByText(/could not refresh/i)).toBeNull();
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it.each(['abandoned', 'cancelled'])(
    'ignores a terminal response for another room (%s) and lets the player retry',
    async (status) => {
      get.mockResolvedValueOnce({ ...details, id: 'other', status } as Game);
      render(view([host]));
      fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    }
  );

  it.each([401, 403, 404])('withdraws an earlier invite on a %i refresh', async (status) => {
    const room = render(view([host]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    get.mockRejectedValueOnce({ response: { status } });
    room.rerender(view([host, guest]));
    await act(async () => {});
    expect(screen.queryByText(/join\//)).toBeNull();
    expect(screen.queryByRole('button')).toBeNull();
    expect(screen.getByRole('heading', { name: 'Room unavailable' })).toBeVisible();
    expect(screen.queryByText('Guest B')).toBeNull();
    expect(leave).not.toHaveBeenCalled();
  });

  it('keeps a confirmed invite during a temporary service failure', async () => {
    const room = render(view([host]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    get.mockRejectedValueOnce({ response: { status: 503 } });
    room.rerender(view([host, guest]));
    expect(await screen.findByRole('button', { name: 'Retry' })).toBeEnabled();
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
  });

  it('discards a late refusal from the previous roster', async () => {
    let rejectOld!: (error: unknown) => void;
    get.mockReturnValueOnce(
      new Promise<Game>((_, reject) => {
        rejectOld = reject;
      })
    );
    const room = render(view([host]));
    room.rerender(view([host, guest]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    await act(async () => rejectOld({ response: { status: 403 } }));
    expect(screen.getByText(/2 of 3 seats filled/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
  });

  it('checks for cancellation when returning to the same lobby without a roster event', async () => {
    const visibility = jest.spyOn(document, 'visibilityState', 'get');
    try {
      get.mockResolvedValueOnce(details).mockResolvedValueOnce({ ...details, status: 'abandoned' });
      render(view([host]));
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
      const change = (state: DocumentVisibilityState) => {
        visibility.mockReturnValue(state);
        fireEvent(document, new Event('visibilitychange'));
      };
      change('hidden');
      expect(get).toHaveBeenCalledTimes(1);
      change('visible');
      await act(async () => {});
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      expect(screen.getByRole('heading', { name: 'Room closed' })).toBeVisible();
      change('hidden');
      change('visible');
      expect(get).toHaveBeenCalledTimes(2);
      expect(leave).not.toHaveBeenCalled();
    } finally {
      visibility.mockRestore();
    }
  });

  it.each([
    ...['seven77', 'longer123', 'bad/code', 'bad code', 42].map((inviteCode) => ({ inviteCode })),
    ...[1, 5, 2.5, NaN, '3'].map((maxPlayers) => ({ maxPlayers })),
    { allowSpectators: 'false' },
    { allowSpectators: null },
    { player1Id: null, player1: { id: 'A', username: 'Host A' } },
    { player2Id: null, player2: { id: 'B', username: 'Guest B' } },
    { player1: { id: 'B', username: 'Guest B' } },
    { player2Id: 'B', player2: { id: 'C', username: 'Other' } },
    { player2Id: '   ' },
    { player2Id: 42 },
    { player2: { id: 'A', username: 'Host A' } },
    { maxPlayers: 2, player3Id: 'C' },
    { player4Id: 'C' },
    { player4: { id: 'C', username: 'Extra' } },
  ])(
    'keeps the live seats and offers a retry instead of an unusable link (case %#)',
    async (invalid) => {
      get.mockResolvedValueOnce({ ...details, ...invalid } as unknown as Game);
      render(view([host, guest]));
      await act(async () => {});
      expect(screen.queryByText(/join\//)).toBeNull();
      expect(screen.queryByRole('button', { name: 'Copy the invite link' })).toBeNull();
      expect(screen.getAllByRole('listitem')).toHaveLength(2);
      expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('does not display a capacity smaller than the live roster', async () => {
    get.mockResolvedValueOnce({ ...details, maxPlayers: 2 });
    render(view([host, guest, { ...guest, id: 'C', playerNumber: 3 }]));
    await act(async () => {});
    expect(screen.queryByText(/3 of 2/)).toBeNull();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled();
    expect(screen.getAllByRole('listitem')).toHaveLength(3);
  });

  it('withholds an invalid replacement until the room is confirmed again', async () => {
    const { rerender } = render(view([host]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    get.mockResolvedValueOnce({ ...details, inviteCode: 'bad' });
    rerender(view([host, guest]));
    await act(async () => {});
    expect(screen.queryByText(/join\//)).toBeNull();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled();
  });

  it('still shows room details for a legacy room without an invite', async () => {
    const legacy = { ...details };
    delete legacy.inviteCode;
    get.mockResolvedValueOnce(legacy);
    render(view([host]));
    expect(await screen.findByText(/1 of 3 seats filled/)).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
    expect(screen.queryByText(/join\//)).toBeNull();
  });
});

describe('waiting detail deadline', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('lets the host retry a hung read without accepting a late invite', async () => {
    let finish!: (game: Game) => void;
    get.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      })
    );
    render(view([host]));
    act(() => {
      jest.advanceTimersByTime(14_999);
    });
    expect(screen.queryByText(/could not refresh/i)).toBeNull();
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(screen.getByText(/could not refresh/i)).toBeVisible();
    expect(get.mock.calls[0]?.[1]?.aborted).toBe(true);
    expect(get).toHaveBeenCalledTimes(1);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    });
    expect(get).toHaveBeenCalledTimes(2);
    expect(get.mock.calls[1]?.[1]?.aborted).toBe(false);
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
    await act(async () => finish({ ...details, inviteCode: 'retired' }));
    act(() => {
      jest.advanceTimersByTime(15_000);
    });
    expect(screen.queryByText(/retired|could not refresh/i)).toBeNull();
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
    expect(leave).not.toHaveBeenCalled();
  });

  it('cancels a replaced read and removes its timer on unmount', async () => {
    let fail!: (error: Error) => void;
    get
      .mockReturnValueOnce(
        new Promise((_, reject) => {
          fail = reject;
        })
      )
      .mockReturnValueOnce(new Promise(() => {}));
    const { rerender, unmount } = render(view([host]));
    act(() => {
      jest.advanceTimersByTime(5_000);
    });
    rerender(view([host, guest]));
    expect(get.mock.calls[0]?.[1]?.aborted).toBe(true);
    await act(async () => fail(new Error('old request')));
    act(() => {
      jest.advanceTimersByTime(10_000);
    });
    expect(screen.queryByText(/could not refresh/i)).toBeNull();
    expect(get.mock.calls[1]?.[1]?.aborted).toBe(false);
    unmount();
    expect(get.mock.calls[1]?.[1]?.aborted).toBe(true);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps the live roster and confirmed invite while a later read stalls', async () => {
    const { rerender } = render(view([host]));
    await act(async () => {});
    expect(screen.getByText(/1 of 3 seats filled/)).toBeVisible();
    get.mockReturnValueOnce(new Promise(() => {}));
    rerender(view([host, guest]));
    act(() => {
      jest.advanceTimersByTime(15_000);
    });
    expect(screen.getByText(/2 of 3 seats filled/)).toBeVisible();
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
  });
});

describe('waiting room departure', () => {
  function Location() {
    return (
      <p data-testid="location">
        {useNavigationType()} {useLocation().pathname}
      </p>
    );
  }

  function session(gameId: string | null = 'room', userId = 'A', keyed = true) {
    signIn(userId);
    return (
      <MemoryRouter initialEntries={['/game/room']}>
        <Location />
        {gameId && (
          <WaitingRoom
            key={keyed ? gameId : undefined}
            gameId={gameId}
            boardLabel="Small Hex"
            players={[host, guest]}
            userId={userId}
          />
        )}
      </MemoryRouter>
    );
  }

  async function begin(keyed = true) {
    get.mockImplementation(async (id) => ({ ...details, id }));
    let finish!: () => void;
    let fail!: () => void;
    leave.mockReturnValueOnce(
      new Promise<void>((resolve, reject) => {
        finish = resolve;
        fail = () => reject(new Error('Earlier departure failed'));
      })
    );
    const { rerender } = render(session('room', 'A', keyed));
    await screen.findByText(/2 of 3 seats filled/);
    fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
    expect(screen.getByRole('button', { name: 'Leaving…' })).toBeDisabled();
    expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);
    return { rerender, finish, fail };
  }

  it('does not issue another read or leave when returning during a pending departure', async () => {
    const pending = await begin();
    const visibility = jest.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible');
    try {
      fireEvent(document, new Event('visibilitychange'));
      expect(get).toHaveBeenCalledTimes(1);
      expect(leave).toHaveBeenCalledTimes(1);
      expect(screen.getByRole('button', { name: 'Leaving…' })).toBeDisabled();
      await act(async () => pending.finish());
      expect(screen.getByTestId('location')).toHaveTextContent('REPLACE /lobby');
    } finally {
      visibility.mockRestore();
    }
  });

  it.each([
    [401, 'Room unavailable'],
    [403, 'Room unavailable'],
    [404, 'Room unavailable'],
    [409, 'Room changed'],
  ] as const)(
    'retires stale actions on a %i leave response without resubmitting',
    async (status, heading) => {
      leave.mockRejectedValueOnce({ response: { status } });
      render(session());
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
      await act(async () => {});
      expect(screen.queryByText(/join\//)).toBeNull();
      expect(screen.queryByRole('button')).toBeNull();
      expect(screen.getByRole('heading', { name: heading })).toBeVisible();
      expect(screen.getByTestId('location')).toHaveTextContent('POP /game/room');
      expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);
    }
  );

  describe('while departure is unconfirmed', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    const tick = (ms: number) =>
      act(() => {
        jest.advanceTimersByTime(ms);
      });

    it('offers the lobby without retrying or claiming a result at the 15 second mark', async () => {
      const pending = await begin();
      tick(14_999);
      expect(screen.queryByRole('alert')).toBeNull();
      tick(1);
      const notice = screen.getByRole('alert');
      expect(notice).toHaveTextContent(/may already have left/i);
      expect(notice).toHaveTextContent(/lobby/i);
      expect(screen.getByRole('link', { name: 'Back to lobby' })).toHaveAttribute('href', '/lobby');
      expect(screen.getByTestId('location')).toHaveTextContent('POP /game/room');
      const leaving = screen.getByRole('button', { name: 'Leaving…' });
      expect(leaving).toBeDisabled();
      fireEvent.click(leaving);
      tick(30_000);
      expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);

      await act(async () => pending.finish());
      expect(screen.getByTestId('location')).toHaveTextContent('REPLACE /lobby');
      expect(screen.queryByRole('alert')).toBeNull();
    });

    it('stops sharing a cancelled room even as the roster refreshes', async () => {
      leave.mockReturnValueOnce(new Promise<void>(() => {}));
      const room = render(view([host]));
      expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Cancel game' }));
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      expect(screen.queryByRole('button', { name: /copy the invite/i })).toBeNull();
      room.rerender(view([host, guest]));
      await act(async () => {});
      tick(15_000);
      expect(screen.getByRole('alert')).toHaveTextContent(/may already have left/i);
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      expect(screen.queryByRole('button', { name: /copy the invite/i })).toBeNull();
      expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);
    });

    it.each([500, 16_000])('restores a valid invite after rejection at %i ms', async (ms) => {
      const pending = await begin();
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      tick(ms);
      await act(async () => pending.fail());
      tick(20_000);
      expect(screen.getByRole('alert')).toHaveTextContent('Earlier departure failed');
      expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
      expect(screen.getByText(/join\/invite-a/)).toBeVisible();
      expect(leave).toHaveBeenCalledTimes(1);
    });

    it('cancels the notice after a prompt confirmation', async () => {
      const pending = await begin();
      await act(async () => pending.finish());
      tick(15_000);
      expect(screen.getByTestId('location')).toHaveTextContent('REPLACE /lobby');
      expect(screen.queryByRole('alert')).toBeNull();
    });

    it.each(['unmount', 'room', 'viewer'])('retires the timer on %s change', async (change) => {
      const pending = await begin(false);
      expect(jest.getTimerCount()).toBe(1);
      const room = change === 'unmount' ? null : change === 'room' ? 'other' : 'room';
      pending.rerender(session(room, change === 'viewer' ? 'B' : 'A', false));
      await act(async () => {});
      // Flush React's queued microtask without running the notice timer.
      jest.runAllTicks();
      expect(jest.getTimerCount()).toBe(0);
      tick(15_000);
      await act(async () => pending.finish());
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getByTestId('location')).toHaveTextContent('POP /game/room');
    });
  });

  it.each(['finish', 'fail'] as const)(
    'ignores a late %s after leaving the screen',
    async (result) => {
      const pending = await begin();
      pending.rerender(session(null));
      await act(async () => pending[result]());
      expect(screen.getByTestId('location')).toHaveTextContent('POP /game/room');
      expect(screen.queryByRole('alert')).toBeNull();
    }
  );

  it.each([true, false])(
    'does not redirect another room after success (keyed %j)',
    async (keyed) => {
      const pending = await begin(keyed);
      pending.rerender(session('next', 'A', keyed));
      await act(async () => pending.finish());
      expect(screen.getByTestId('location')).toHaveTextContent('POP /game/room');
      expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
    }
  );

  it('keeps an earlier room failure out of a replacement room', async () => {
    const pending = await begin(false);
    pending.rerender(session('next', 'A', false));
    await act(async () => pending.fail());
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
  });

  it('lets a new viewer leave independently while the previous request is pending', async () => {
    const pending = await begin();
    pending.rerender(session('room', 'B'));
    await screen.findByText(/2 of 3 seats filled/);
    leave.mockResolvedValueOnce(undefined);
    fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent('REPLACE /lobby'));
    await act(async () => pending.fail());
    expect(screen.queryByRole('alert')).toBeNull();
    expect(leave.mock.calls).toEqual([
      ['room', 'waiting', 'A'],
      ['room', 'waiting', 'B'],
    ]);
  });

  it('ignores a stale success across a return to the original account', async () => {
    const pending = await begin();
    pending.rerender(session('room', 'B'));
    pending.rerender(session());
    await act(async () => pending.finish());
    expect(screen.getByTestId('location')).toHaveTextContent('POP /game/room');
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
  });

  it('still replaces the current history entry after a successful departure', async () => {
    const pending = await begin();
    await act(async () => pending.finish());
    expect(screen.getByTestId('location')).toHaveTextContent('REPLACE /lobby');
  });
});

describe('waiting room reconnect', () => {
  it('remembers a disconnect while another tab is signed in as a different player', async () => {
    const offline = view([host], 'A', false);
    const online = view([host]);
    const room = render(online);
    await screen.findByText(/join\/invite-a/);
    signIn('B');
    fireEvent(window, new StorageEvent('storage', { key: 'token' }));
    room.rerender(offline);
    room.rerender(online);
    expect(screen.getByText(/your sign-in changed/i)).toBeVisible();
    expect(get).toHaveBeenCalledTimes(1);

    get.mockResolvedValueOnce({ ...details, player2Id: 'B' });
    signIn('A');
    fireEvent(window, new StorageEvent('storage', { key: 'token' }));
    expect(screen.queryByRole('button', { name: 'Cancel game' })).toBeNull();
    expect(await screen.findByRole('button', { name: 'Leave game' })).toBeEnabled();
    expect(get).toHaveBeenCalledTimes(2);
    expect(leave).not.toHaveBeenCalled();
  });

  it('withholds cancellation on the cached roster until the room is checked again', async () => {
    const room = render(view([host]));
    await screen.findByText(/join\/invite-a/);
    expect(screen.getByRole('button', { name: 'Cancel game' })).toBeEnabled();
    room.rerender(view([host], 'A', false));
    expect(screen.queryByRole('button', { name: 'Cancel game' })).toBeNull();
    expect(screen.getByText(/last known players/i)).toBeVisible();
    expect(screen.getByRole('link', { name: 'Back to lobby' })).toBeVisible();
    expect(get).toHaveBeenCalledTimes(1);

    get.mockResolvedValueOnce({ ...details, player2Id: 'B' });
    room.rerender(view([host]));
    expect(await screen.findByRole('button', { name: 'Leave game' })).toBeEnabled();
    expect(screen.queryByRole('button', { name: 'Cancel game' })).toBeNull();
    expect(get).toHaveBeenCalledTimes(2);
    expect(leave).not.toHaveBeenCalled();
  });

  it('does not offer a guest departure while a missed start is being confirmed', async () => {
    let finish!: (game: Game) => void;
    get.mockReturnValueOnce(
      new Promise<Game>((resolve) => {
        finish = resolve;
      })
    );
    const room = render(view([host, guest], 'B', false));
    room.rerender(view([host, guest], 'B'));
    expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
    expect(screen.getByRole('heading', { name: 'Checking game status…' })).toBeVisible();
    await act(async () => finish({ ...details, status: 'active' }));
    expect(screen.getByRole('heading', { name: 'Game in progress' })).toBeVisible();
    expect(screen.getByRole('link', { name: 'Reload game' })).toBeVisible();
    expect(get).toHaveBeenCalledTimes(1);
    expect(leave).not.toHaveBeenCalled();
  });

  it('keeps stale room controls hidden after failed reconnection until Retry confirms waiting', async () => {
    const room = render(view([host, guest]));
    await screen.findByText(/join\/invite-a/);
    room.rerender(view([host, guest], 'A', false));
    get.mockRejectedValueOnce(new Error('offline'));
    room.rerender(view([host, guest]));
    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
    expect(screen.queryByText(/next player becomes host/)).toBeNull();
    expect(screen.queryByText(/join\//)).toBeNull();
    fireEvent.click(retry);
    expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
    expect(await screen.findByRole('button', { name: 'Leave game' })).toBeEnabled();
    expect(screen.getByText(/next player becomes host/)).toBeVisible();
    expect(screen.getByText(/join\/invite-a/)).toBeVisible();
    expect(get).toHaveBeenCalledTimes(3);
    expect(leave).not.toHaveBeenCalled();
  });

  it('can still discover a missed start on tab return while the socket is down', async () => {
    const visible = jest.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible');
    try {
      const room = render(view([host]));
      await screen.findByText(/join\/invite-a/);
      room.rerender(view([host], 'A', false));
      fireEvent(document, new Event('visibilitychange'));
      await act(async () => {});
      expect(get).toHaveBeenCalledTimes(2);
      expect(screen.queryByText(/join\/invite-a/)).toBeNull();
      get.mockResolvedValueOnce({ ...details, status: 'active' });
      fireEvent(document, new Event('visibilitychange'));
      await act(async () => {});
      expect(screen.getByText('Game in progress')).toBeVisible();
      expect(leave).not.toHaveBeenCalled();
    } finally {
      visible.mockRestore();
    }
  });

  it('rechecks an unchanged roster for a missed start before restoring an invite', async () => {
    const room = render(view([host]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    room.rerender(view([host], 'A', false));
    expect(screen.getByText(/Host A/)).toBeVisible();
    expect(screen.queryByText(/join\/invite-a/)).toBeNull();
    expect(screen.getByRole('link', { name: 'Back to lobby' })).toBeVisible();
    expect(get).toHaveBeenCalledTimes(1);
    get.mockResolvedValueOnce({ ...details, status: 'active' });
    room.rerender(view([host]));
    expect(screen.queryByText(/join\/invite-a/)).toBeNull();
    await act(async () => {});
    expect(screen.getByRole('heading', { name: 'Game in progress' })).toBeVisible();
    expect(screen.getByRole('link', { name: 'Reload game' })).toBeVisible();
    expect(get).toHaveBeenCalledTimes(2);
    expect(leave).not.toHaveBeenCalled();
  });

  it('ignores an old room read across a disconnect and restores only the fresh link', async () => {
    let resolve!: (game: Game) => void;
    get
      .mockReturnValueOnce(
        new Promise<Game>((done) => {
          resolve = done;
        })
      )
      .mockResolvedValueOnce({ ...details, inviteCode: 'fresh-b_' });
    const room = render(view([host]));
    const signal = get.mock.calls[0][1];
    room.rerender(view([host], 'A', false));
    room.rerender(view([host]));
    await act(async () => resolve({ ...details, status: 'abandoned' }));
    expect(signal?.aborted).toBe(true);
    expect(screen.getByText(/join\/fresh-b_/)).toBeVisible();
    expect(screen.queryByText('Room closed')).toBeNull();
    room.rerender(view([host]));
    expect(get).toHaveBeenCalledTimes(2);
  });

  it('waits for a pending leave before rereading a reconnected room', async () => {
    let fail!: () => void;
    leave.mockReturnValueOnce(
      new Promise<void>((_, reject) => {
        fail = () => reject(new Error('Failed to leave'));
      })
    );
    const room = render(view([host]));
    await screen.findByText(/join\/invite-a/);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel game' }));
    room.rerender(view([host], 'A', false));
    room.rerender(view([host]));
    expect(screen.getByRole('button', { name: 'Leaving…' })).toBeDisabled();
    expect(get).toHaveBeenCalledTimes(1);
    get.mockResolvedValueOnce({ ...details, status: 'active' });
    await act(async () => fail());
    expect(get).toHaveBeenCalledTimes(2);
    expect(screen.getByText('Game in progress')).toBeVisible();
    expect(leave).toHaveBeenCalledTimes(1);
  });
});

describe('waiting room access after a disconnect', () => {
  beforeEach(() => {
    jest.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible');
  });

  afterEach(() => jest.restoreAllMocks());

  async function deniedRoom(status: number) {
    const room = render(view([host]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    room.rerender(view([host], 'A', false));
    get.mockRejectedValueOnce({ response: { status } });
    fireEvent(document, new Event('visibilitychange'));
    await act(async () => {});
    expect(screen.getByText('Room unavailable')).toBeVisible();
    expect(screen.queryByRole('list')).toBeNull();
    expect(screen.queryByRole('button')).toBeNull();
    fireEvent(document, new Event('visibilitychange'));
    expect(get).toHaveBeenCalledTimes(2);
    return room;
  }

  it.each([401, 403, 404])(
    'checks the returning seat once after a %i without flashing old controls',
    async (status) => {
      const room = await deniedRoom(status);
      let finish!: (game: Game) => void;
      get.mockReturnValueOnce(
        new Promise<Game>((resolve) => {
          finish = resolve;
        })
      );
      room.rerender(view([host]));
      expect(get).toHaveBeenCalledTimes(3);
      expect(screen.getByText('Checking room access…')).toBeVisible();
      expect(screen.queryByRole('button')).toBeNull();
      expect(screen.queryByText(/join\//)).toBeNull();
      await act(async () => finish({ ...details, inviteCode: 'fresh-b_' }));
      expect(screen.getByText(/join\/fresh-b_/)).toBeVisible();
      expect(screen.getByRole('button', { name: 'Cancel game' })).toBeEnabled();
      room.rerender(view([host]));
      expect(get).toHaveBeenCalledTimes(3);
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('keeps a refused seat closed without retrying on its own', async () => {
    const room = await deniedRoom(403);
    get.mockRejectedValueOnce({ response: { status: 403 } });
    room.rerender(view([host]));
    await act(async () => {});
    expect(get).toHaveBeenCalledTimes(3);
    expect(screen.getByText('Room unavailable')).toBeVisible();
    expect(screen.getByRole('link', { name: 'Back to lobby' })).toBeVisible();
    expect(screen.queryByRole('button')).toBeNull();
    expect(screen.queryByText(/join\//)).toBeNull();
    expect(leave).not.toHaveBeenCalled();
  });

  it('offers only a details retry if confirmation fails and can discover a missed start', async () => {
    const room = await deniedRoom(403);
    get.mockRejectedValueOnce(new Error('Offline'));
    room.rerender(view([host]));
    await act(async () => {});
    expect(screen.queryByRole('list')).toBeNull();
    expect(screen.getAllByRole('button')).toHaveLength(1);
    get.mockResolvedValueOnce({ ...details, status: 'active' });
    fireEvent.click(screen.getByRole('button', { name: 'Retry game details' }));
    await act(async () => {});
    expect(screen.getByText('Game in progress')).toBeVisible();
    expect(screen.getByRole('link', { name: 'Reload game' })).toBeVisible();
    expect(get).toHaveBeenCalledTimes(4);
    expect(leave).not.toHaveBeenCalled();
  });

  it('discards a late permission grant after the returning socket drops again', async () => {
    const room = await deniedRoom(403);
    let finish!: (game: Game) => void;
    get.mockReturnValueOnce(
      new Promise<Game>((resolve) => {
        finish = resolve;
      })
    );
    room.rerender(view([host]));
    room.rerender(view([host], 'A', false));
    expect(get.mock.calls[2]?.[1]?.aborted).toBe(true);
    await act(async () => finish(details));
    expect(screen.getByText('Room unavailable')).toBeVisible();
    expect(screen.queryByRole('button')).toBeNull();
    get.mockResolvedValueOnce({ ...details, status: 'abandoned' });
    room.rerender(view([host]));
    await act(async () => {});
    expect(screen.getByText('Room closed')).toBeVisible();
    expect(get).toHaveBeenCalledTimes(4);
  });
});

describe('public waiting room membership', () => {
  const publicRoom = { ...details, allowSpectators: true };
  const gone = {
    ...publicRoom,
    player2Id: null,
    player3Id: null,
    player4Id: null,
  } as unknown as Game;
  const seated = { ...gone, player2Id: 'B' };
  const leaveButton = () => screen.queryByRole('button', { name: 'Leave game' });
  const returnToTab = async () => {
    fireEvent(document, new Event('visibilitychange'));
    await act(async () => {});
  };

  beforeEach(() => {
    jest.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible');
  });
  afterEach(() => jest.restoreAllMocks());

  it.each([gone, { ...gone, player2Id: 'C' }])(
    'drops the stale guest controls when another tab gave up the seat (case %#)',
    async (fresh) => {
      get.mockResolvedValueOnce(seated).mockResolvedValueOnce(fresh);
      render(view([host, guest], 'B'));
      await act(async () => {});
      expect(leaveButton()).toBeEnabled();
      await returnToTab();
      expect(leaveButton()).toBeNull();
      expect(screen.queryByText(/Guest B/)).toBeNull();
      expect(screen.getByRole('heading', { name: 'You no longer have a seat' })).toBeVisible();
      expect(screen.getByRole('link', { name: 'Reload game' })).toBeVisible();
      expect(screen.getByRole('link', { name: 'Back to lobby' })).toBeVisible();
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('withdraws the previous host’s controls after another player inherits the room', async () => {
    get.mockResolvedValueOnce(seated).mockResolvedValueOnce({ ...gone, player1Id: 'B' });
    render(view([host, guest]));
    expect(await screen.findByText(/join\/invite-a/)).toBeVisible();
    await returnToTab();
    expect(leaveButton()).toBeNull();
    expect(screen.queryByText(/join\//)).toBeNull();
    expect(screen.queryByText(/Host A/)).toBeNull();
    expect(screen.getByText('You no longer have a seat')).toBeVisible();
    expect(leave).not.toHaveBeenCalled();
  });

  it('ignores a late loss of membership when the guest takes over as host', async () => {
    let finish!: (response: Game) => void;
    get
      .mockReturnValueOnce(
        new Promise<Game>((resolve) => {
          finish = resolve;
        })
      )
      .mockResolvedValueOnce({ ...gone, player1Id: 'B', inviteCode: 'fresh-b_' });
    const room = render(view([host, guest], 'B'));
    room.rerender(view([{ ...guest, playerNumber: 1 }], 'B'));
    expect(await screen.findByText(/join\/fresh-b_/)).toBeVisible();
    await act(async () => finish(gone));
    expect(screen.getByRole('button', { name: 'Cancel game' })).toBeEnabled();
    expect(leave).not.toHaveBeenCalled();
  });

  it('keeps a lost seat closed across reconnect until confirmed in a different slot', async () => {
    get.mockResolvedValueOnce(gone);
    const room = render(view([host, guest], 'B'));
    await act(async () => {});
    room.rerender(view([host, guest], 'B', false));
    expect(leaveButton()).toBeNull();
    get.mockResolvedValueOnce(publicRoom);
    room.rerender(view([host, guest], 'B'));
    await act(async () => {});
    expect(leaveButton()).toBeNull();
    get.mockResolvedValueOnce({ ...gone, player2Id: 'C', player3Id: 'B' });
    await returnToTab();
    expect(leaveButton()).toBeEnabled();
    expect(leave).not.toHaveBeenCalled();
  });

  it('rechecks the returning player when the guest changes but the count stays the same', async () => {
    const other = { ...guest, id: 'C', username: 'Guest C' };
    get.mockResolvedValueOnce(gone).mockResolvedValueOnce(seated).mockResolvedValueOnce(seated);
    const room = render(view([host, guest], 'B'));
    await act(async () => {});
    room.rerender(view([host, other], 'B'));
    await act(async () => {});
    expect(screen.getByText('Guest C')).toBeVisible();
    expect(leaveButton()).toBeNull();
    room.rerender(view([host, guest], 'B'));
    await act(async () => {});
    expect(leaveButton()).toBeEnabled();
    room.rerender(view([host, { ...guest }], 'B'));
    expect(get).toHaveBeenCalledTimes(3);
    expect(leave).not.toHaveBeenCalled();
  });

  it('respects incomplete details and a guest identified only by a profile', async () => {
    get
      .mockResolvedValueOnce(publicRoom)
      .mockResolvedValueOnce({ ...publicRoom, player3: { id: 'B', username: 'Guest B' } });
    render(view([host, guest], 'B'));
    await act(async () => {});
    expect(leaveButton()).toBeEnabled();
    await returnToTab();
    expect(leaveButton()).toBeEnabled();
  });
});

describe('lost departure reply', () => {
  // The detail endpoint sends explicit nulls for empty seats.
  const vacant = { ...details, player2Id: null, player3Id: null } as unknown as Game;

  it.each(['offline', 'incomplete', 'cleared id'])(
    'waits for a confirmed guest seat when the first check is %s',
    async (failure) => {
      const seated = { ...details, player2Id: 'B' };
      get.mockResolvedValueOnce(seated);
      if (failure === 'offline') get.mockRejectedValueOnce(new Error('offline'));
      else if (failure === 'incomplete') get.mockResolvedValueOnce(details);
      else get.mockResolvedValueOnce({ ...vacant, player2: { id: 'B', username: 'Guest B' } });
      leave.mockRejectedValueOnce({ code: 'ERR_NETWORK' });
      render(view([host, guest], 'B'));
      await screen.findByText(/2 of 3 seats filled/);
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
      });
      expect(get).toHaveBeenCalledTimes(2);
      expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
      get.mockResolvedValueOnce(seated);
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(await screen.findByRole('button', { name: 'Leave game' })).toBeEnabled();
      expect(screen.queryByRole('alert')).toBeNull();
      expect(leave.mock.calls).toEqual([['room', 'waiting', 'B']]);
      expect(get).toHaveBeenCalledTimes(3);
    }
  );

  it('uses the reconnected roster instead of a delayed pre-disconnect seat', async () => {
    const gone = { ...vacant, allowSpectators: true };
    const seated = { ...gone, player2Id: 'B' };
    let finish!: (game: Game) => void;
    get
      .mockResolvedValueOnce(seated)
      .mockReturnValueOnce(
        new Promise<Game>((resolve) => {
          finish = resolve;
        })
      )
      .mockResolvedValueOnce(gone);
    leave.mockRejectedValueOnce({ response: { status: 502 } });
    const room = render(view([host, guest], 'B'));
    await screen.findByText(/2 of 3 seats filled/);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
    });
    expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
    room.rerender(view([host, guest], 'B', false));
    room.rerender(view([host, guest], 'B'));
    await act(async () => finish(seated));
    expect(screen.getByText('You no longer have a seat')).toBeVisible();
    expect(get).toHaveBeenCalledTimes(3);
    expect(leave).toHaveBeenCalledTimes(1);
  });

  it('keeps host controls hidden across a failed check and a missed start', async () => {
    get.mockResolvedValueOnce(details).mockRejectedValueOnce(new Error('offline'));
    leave.mockRejectedValueOnce({ response: { status: 504 } });
    render(view([host]));
    await screen.findByText(/join\/invite-a/);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel game' }));
    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(screen.queryByText(/join\/invite-a/)).toBeNull();
    expect(screen.queryByRole('button', { name: 'Cancel game' })).toBeNull();
    get.mockResolvedValueOnce({ ...details, status: 'active' });
    fireEvent.click(retry);
    expect(await screen.findByText('Game in progress')).toBeVisible();
    expect(leave.mock.calls).toEqual([['room', 'waiting', 'A']]);
  });
});
