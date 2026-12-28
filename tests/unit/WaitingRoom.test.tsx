import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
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
function view(players: Player[], userId = 'A') {
  return (
    <MemoryRouter>
      <WaitingRoom gameId="room" boardLabel="Small Hex" players={players} userId={userId} />
    </MemoryRouter>
  );
}
beforeEach(() => {
  get.mockReset().mockResolvedValue(details);
  leave.mockReset();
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
  it.each([
    ...['seven77', 'longer123', 'bad/code', 'bad code', 42].map((inviteCode) => ({ inviteCode })),
    ...[1, 5, 2.5, NaN, '3'].map((maxPlayers) => ({ maxPlayers })),
    { allowSpectators: 'false' },
    { allowSpectators: null },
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
