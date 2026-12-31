import '@testing-library/jest-dom';
import { useLayoutEffect } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { Link, useLocation, MemoryRouter, Route, Routes, useParams } from 'react-router-dom';
import JoinByInvitePage from '../../src/client/pages/JoinByInvitePage';
import { gameApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
let mockViewer = 'guest';
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: mockViewer } }),
}));
const read = jest.mocked(gameApi.getGameByInvite);
const submit = jest.mocked(gameApi.joinByInvite);
const me = { id: 'guest', username: 'Guest', rating: 1200 };
const waiting = {
  id: 'expected',
  status: 'waiting',
  players: [],
  inviteCode: 'abcdefgh',
  boardType: 'hex8',
  maxPlayers: 2,
  playerCount: 1,
  isRated: false,
  createdAt: '2026-12-16',
  allowSpectators: false,
};
function Game() {
  return <div>Board {useParams().id}</div>;
}
function show() {
  render(
    <MemoryRouter initialEntries={['/join/abcdefgh']}>
      <Routes>
        <Route path="/join/:inviteCode" element={<JoinByInvitePage />} />
        <Route path="/game/:id" element={<Game />} />
      </Routes>
    </MemoryRouter>
  );
}
beforeEach(() => {
  mockViewer = 'guest';
  read.mockReset();
  submit.mockReset();
});

it.each(['active', 'waiting'])(
  'checks the seat after a lost reply with a %s game',
  async (status) => {
    read.mockResolvedValueOnce(waiting).mockResolvedValue({ ...waiting, status, players: [me] });
    submit.mockRejectedValue(new Error('Lost reply'));
    show();
    expect(await screen.findByText('Board expected')).toBeVisible();
    expect(read).toHaveBeenCalledTimes(2);
    expect(submit).toHaveBeenCalledTimes(1);
  }
);
it.each([false, true])('only offers permitted spectating (public %s)', async (allowSpectators) => {
  const active = { ...waiting, status: 'active', allowSpectators };
  read.mockResolvedValue(active);
  show();
  await screen.findByText('You can’t join this game');
  expect(Boolean(screen.queryByRole('button', { name: 'Watch this game' }))).toBe(allowSpectators);
  expect(submit).not.toHaveBeenCalled();
});
it('uses one read after a race without retrying a non-member write', async () => {
  read
    .mockResolvedValueOnce(waiting)
    .mockResolvedValue({ ...waiting, status: 'active', playerCount: 2 });
  submit.mockRejectedValue(new Error('Game changed'));
  show();
  expect(await screen.findByText('This game is already in progress.')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Watch this game' })).toBeNull();
  expect(read).toHaveBeenCalledTimes(2);
  expect(submit).toHaveBeenCalledTimes(1);
});
it('does not substitute a different room on recovery', async () => {
  read
    .mockResolvedValueOnce(waiting)
    .mockResolvedValue({ ...waiting, id: 'different', players: [me] });
  submit.mockRejectedValue(new Error('Game changed'));
  show();
  expect(await screen.findByText('You can’t join this game')).toBeVisible();
  expect(screen.queryByText(/Board different/)).toBeNull();
  expect(read).toHaveBeenCalledTimes(2);
  expect(submit).toHaveBeenCalledTimes(1);
});
it('returns a player already waiting without another join', async () => {
  read.mockResolvedValue({ ...waiting, players: [me] });
  show();
  expect(await screen.findByText('Board expected')).toBeVisible();
  expect(submit).not.toHaveBeenCalled();
});

it.each(['initial', 'after a lost reply', 'manual check'])(
  'stays off the board for a cancelled invitation with a listed seat (%s)',
  async (stage) => {
    if (stage !== 'initial') {
      read.mockResolvedValueOnce(waiting);
      submit.mockRejectedValueOnce(new Error('Lost reply'));
    }
    if (stage === 'manual check') read.mockRejectedValueOnce(new Error('Offline'));
    read.mockResolvedValue({
      ...waiting,
      status: 'cancelled',
      players: [me],
      allowSpectators: true,
    });
    await act(async () => {
      show();
    });
    if (stage === 'manual check') {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Check my seat' }));
      });
    }
    expect(screen.queryByText('Board expected')).toBeNull();
    expect(screen.getByText('This game was cancelled.')).toBeVisible();
    expect(screen.getByText(/go to (the )?lobby/i)).toBeVisible();
    expect(
      screen.queryByRole('button', {
        name: /check my seat|try again|join this game|spectate|watch this game/i,
      })
    ).toBeNull();
    expect(submit).toHaveBeenCalledTimes(stage === 'initial' ? 0 : 1);
  }
);

it.each(['active', 'paused', 'completed', 'finished', 'abandoned'])(
  'keeps access through an existing seat for a %s game',
  async (status) => {
    read.mockResolvedValue({ ...waiting, status, players: [me] });
    show();
    expect(await screen.findByText('Board expected')).toBeVisible();
    expect(submit).not.toHaveBeenCalled();
  }
);

describe('invitation seat terms', () => {
  function entry() {
    return (
      <MemoryRouter
        initialEntries={[{ pathname: '/join/abcdefgh', state: { confirmInvitation: true } }]}
      >
        <Routes>
          <Route path="/join/:inviteCode" element={<JoinByInvitePage />} />
          <Route path="/game/:id" element={<Game />} />
        </Routes>
      </MemoryRouter>
    );
  }

  function preview() {
    return render(entry());
  }

  it('checks a new viewer once and accepts only their own terms', async () => {
    read
      .mockResolvedValueOnce(waiting)
      .mockReturnValueOnce(new Promise(() => {}))
      .mockResolvedValue({ ...waiting, isRated: true, allowSpectators: true });
    submit.mockResolvedValueOnce({ id: waiting.id });
    const page = preview();
    await accept();
    mockViewer = 'different';
    await act(async () => {
      page.rerender(entry());
    });
    expect(screen.getByText('Rated. Spectators allowed.')).toBeVisible();
    expect(read).toHaveBeenCalledTimes(3);
    expect(submit).not.toHaveBeenCalled();
    await accept();
    expect(submit.mock.calls.map((args) => args[2])).toEqual(['different']);
    expect(screen.getByText('Board expected')).toBeVisible();
  });

  it('withholds a confirmed write if the rating vanishes and accepts a matching retry', async () => {
    read
      .mockResolvedValueOnce(waiting)
      .mockResolvedValueOnce({ ...waiting, isRated: undefined } as unknown as typeof waiting)
      .mockResolvedValueOnce(waiting);
    submit.mockResolvedValueOnce({ id: waiting.id });
    preview();
    await accept();
    expect(submit).not.toHaveBeenCalled();
    expect(screen.getByText(/verify whether this game is rated/i)).toBeVisible();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    });
    expect(submit).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Board expected')).toBeVisible();
  });

  async function accept() {
    const join = await screen.findByRole('button', { name: 'Join this game' });
    join.focus();
    await act(async () => {
      fireEvent.click(join);
    });
  }

  it.each([
    [false, false, 'Unrated. Spectators not allowed.'],
    [true, false, 'Rated. Spectators not allowed.'],
    [false, true, 'Unrated. Spectators allowed.'],
    [true, true, 'Rated. Spectators allowed.'],
  ] as const)(
    'shows the rating (%s) and spectator setting (%s) before the player accepts',
    async (isRated, allowSpectators, label) => {
      read.mockResolvedValue({ ...waiting, isRated, allowSpectators });
      submit.mockResolvedValueOnce({ id: waiting.id });
      preview();
      await screen.findByRole('button', { name: 'Join this game' });
      expect(screen.getByText(label)).toBeVisible();
      expect(submit).not.toHaveBeenCalled();
      await accept();
      expect(screen.getByText('Board expected')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
    }
  );

  it.each([
    ['rated', waiting, { ...waiting, isRated: true }],
    ['unrated', { ...waiting, isRated: true }, waiting],
    ['public', waiting, { ...waiting, allowSpectators: true }],
    ['private', { ...waiting, allowSpectators: true }, waiting],
  ] as const)(
    'requires the settings to remain unchanged when a game becomes %s',
    async (_, before, after) => {
      read.mockResolvedValueOnce(before).mockResolvedValueOnce(after);
      submit.mockResolvedValueOnce({ id: waiting.id });
      preview();
      await accept();
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText(/invitation changed/i)).toHaveFocus();
      expect(screen.queryByText('Board expected')).toBeNull();
    }
  );

  describe('invitation occupancy', () => {
    const room = { ...waiting, maxPlayers: 3, isRated: true };
    const last = { ...room, playerCount: 2 };

    it.each([
      { before: room, after: last },
      { before: last, after: room },
    ])(
      'asks again when the number of occupied seats changes from $before.playerCount',
      async ({ before, after }) => {
        read.mockResolvedValueOnce(before).mockResolvedValue(after);
        submit.mockResolvedValueOnce({ id: room.id });
        preview();
        await accept();
        expect(submit).not.toHaveBeenCalled();
        expect(read).toHaveBeenCalledTimes(2);
        expect(screen.getByText(/seat count changed/i)).toHaveFocus();
        expect(screen.getByText(new RegExp(after.playerCount + ' of 3 seats taken'))).toBeVisible();
        expect(Boolean(screen.queryByText(/can start the game/i))).toBe(after === last);
        await accept();
        expect(read).toHaveBeenCalledTimes(3);
        expect(submit).toHaveBeenCalledTimes(1);
        expect(screen.getByText('Board expected')).toBeVisible();
      }
    );

    it('checks for another change even after retrying a failed lookup', async () => {
      read
        .mockResolvedValueOnce(room)
        .mockRejectedValueOnce(new Error('Offline'))
        .mockResolvedValueOnce(last)
        .mockResolvedValue(room);
      submit.mockResolvedValueOnce({ id: room.id });
      preview();
      await accept();
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      });
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText(/2 of 3 seats taken/)).toBeVisible();
      await accept();
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText(/1 of 3 seats taken/)).toBeVisible();
      await accept();
      expect(screen.getByText('Board expected')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
    });

    it('restores a seat acquired elsewhere before asking about the changed count', async () => {
      read.mockResolvedValueOnce(room).mockResolvedValueOnce({ ...last, players: [me] });
      preview();
      await accept();
      expect(screen.getByText('Board expected')).toBeVisible();
      expect(submit).not.toHaveBeenCalled();
    });

    it('keeps recovery read-only if a confirmed join changes the count but the reply is lost', async () => {
      read.mockResolvedValueOnce(room).mockResolvedValueOnce(room).mockResolvedValue(last);
      submit.mockRejectedValueOnce(new Error('Offline'));
      preview();
      await accept();
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Check my seat' }));
      });
      expect(screen.queryByRole('button', { name: 'Join this game' })).toBeNull();
      expect(submit).toHaveBeenCalledTimes(1);
      expect(read).toHaveBeenCalledTimes(4);
    });
  });

  describe('invitation retry actions', () => {
    const full = { ...waiting, playerCount: 2 };
    const retry = () => screen.findByRole('button', { name: 'Try again' });
    async function pressRetry() {
      const button = await retry();
      await act(async () => {
        fireEvent.click(button);
      });
    }

    it.each([
      [true, false, 'Rated. Spectators not allowed.'],
      [false, true, 'Unrated. Spectators allowed.'],
    ] as const)(
      'explains the first retry for a full game (rated %s)',
      async (isRated, allowSpectators, terms) => {
        read
          .mockResolvedValueOnce({ ...full, isRated, allowSpectators })
          .mockResolvedValueOnce({ ...waiting, isRated, allowSpectators });
        submit.mockResolvedValueOnce({ id: waiting.id });
        show();
        const details = terms + ' Trying again can take an open seat and start the game.';
        expect(await retry()).toHaveAccessibleDescription(details);
        expect(screen.getByText(details)).toBeVisible();
        expect(submit).not.toHaveBeenCalled();
        await pressRetry();
        expect(submit).toHaveBeenCalledTimes(1);
        expect(screen.getByText('Board expected')).toBeVisible();
      }
    );

    it.each([
      ['rating', { isRated: true }],
      ['spectator access', { allowSpectators: true }],
    ] as const)(
      'never retries into changed %s after a full room and a failed read',
      async (_, change) => {
        read
          .mockResolvedValueOnce(full)
          .mockRejectedValueOnce(new Error('Offline'))
          .mockResolvedValueOnce({ ...waiting, ...change });
        submit.mockResolvedValueOnce({ id: waiting.id });
        show();
        await pressRetry();
        await pressRetry();
        expect(submit).not.toHaveBeenCalled();
        expect(screen.getByText(/invitation changed/i)).toBeVisible();
      }
    );

    it('stops before offering another retry when the full room changes its rating', async () => {
      read.mockResolvedValueOnce(full).mockResolvedValueOnce({ ...full, isRated: true });
      show();
      await pressRetry();
      expect(screen.getByText(/invitation changed/i)).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
      expect(submit).not.toHaveBeenCalled();
    });

    it('asks before taking a newly rated seat when its original rating was unknown', async () => {
      read
        .mockResolvedValueOnce({ ...full, isRated: undefined } as unknown as typeof full)
        .mockResolvedValue({ ...waiting, isRated: true });
      submit.mockResolvedValueOnce({ id: waiting.id });
      show();
      expect(await retry()).toHaveAccessibleDescription(/Rating unknown.*ask before/i);
      await pressRetry();
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText('Rated. Spectators not allowed.')).toBeVisible();
      await accept();
      expect(submit).toHaveBeenCalledTimes(1);
    });

    it('distinguishes another preview from a retry that can join', async () => {
      read.mockResolvedValueOnce(full).mockResolvedValueOnce(waiting);
      preview();
      expect(await retry()).toHaveAccessibleDescription(/ask before/i);
      await pressRetry();
      expect(screen.getByRole('button', { name: 'Join this game' })).toBeVisible();
      expect(submit).not.toHaveBeenCalled();
    });

    it('distinguishes retrying a lookup from checking a lost submission', async () => {
      read
        .mockRejectedValueOnce(new Error('Offline'))
        .mockResolvedValueOnce(waiting)
        .mockResolvedValue(full);
      submit.mockRejectedValueOnce(new Error('Lost reply'));
      show();
      expect(await retry()).toHaveAccessibleDescription(/take an open seat and start the game/i);
      await pressRetry();
      const check = screen.getByRole('button', { name: 'Check my seat' });
      expect(check).toHaveAccessibleDescription(/without requesting another/i);
      expect(screen.queryByText(/take an open seat/i)).toBeNull();
      await act(async () => {
        fireEvent.click(check);
      });
      expect(submit).toHaveBeenCalledTimes(1);
    });
  });

  it('rechecks the original terms after a failed confirmation lookup', async () => {
    read
      .mockResolvedValueOnce(waiting)
      .mockRejectedValueOnce(new Error('Offline'))
      .mockResolvedValueOnce({ ...waiting, isRated: true });
    submit.mockResolvedValueOnce({ id: waiting.id });
    preview();
    await accept();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    });
    expect(submit).not.toHaveBeenCalled();
    expect(screen.getByText(/invitation changed/i)).toBeVisible();
  });

  it.each([undefined, null, 'false', 0])(
    'requires a real rating flag to take a seat (%p)',
    async (isRated) => {
      read.mockResolvedValueOnce({ ...waiting, isRated } as unknown as typeof waiting);
      submit.mockResolvedValueOnce({ id: waiting.id });
      await act(async () => {
        show();
      });
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText(/verify whether this game is rated/i)).toBeVisible();
    }
  );

  it('does not offer an unknown rating after a viewer change', async () => {
    read.mockResolvedValueOnce({ ...waiting, isRated: undefined } as unknown as typeof waiting);
    await act(async () => {
      preview();
    });
    expect(screen.queryByRole('button', { name: 'Join this game' })).toBeNull();
    expect(screen.getByText(/verify whether this game is rated/i)).toBeVisible();
    expect(submit).not.toHaveBeenCalled();
  });

  it('still restores an existing seat when the rating is absent on a recovery read', async () => {
    read.mockResolvedValueOnce(waiting).mockResolvedValueOnce({
      ...waiting,
      players: [me],
      isRated: undefined,
    } as unknown as typeof waiting);
    submit.mockRejectedValueOnce(new Error('Lost reply'));
    show();
    expect(await screen.findByText('Board expected')).toBeVisible();
    expect(submit).toHaveBeenCalledTimes(1);
  });

  it('uses current spectator access after a missed start without writing', async () => {
    read
      .mockResolvedValueOnce(waiting)
      .mockResolvedValueOnce({ ...waiting, status: 'active', allowSpectators: true });
    preview();
    await accept();
    expect(screen.getByRole('button', { name: /^(Watch this game|Spectate)$/ })).toBeVisible();
    expect(submit).not.toHaveBeenCalled();
  });
});

describe('invite lifecycle', () => {
  type Lookup = Awaited<ReturnType<typeof gameApi.getGameByInvite>>;
  function pending<T>() {
    let resolve!: (value: T) => void;
    let reject!: (reason: Error) => void;
    const promise = new Promise<T>((done, fail) => {
      resolve = done;
      reject = fail;
    });
    return { promise, resolve, reject };
  }
  describe('waiting room capacity', () => {
    const host = { ...me, id: 'host' };
    const full = { ...waiting, players: [host], playerCount: 2, allowSpectators: true };

    it.each([
      ['human seats', [host, { ...me, id: 'friend' }]],
      ['a reserved AI seat', [host]],
    ] as const)('explains a room filled by %s without waiting for a write', async (_, players) => {
      read.mockResolvedValueOnce({ ...full, players: [...players] });
      submit.mockReturnValueOnce(pending<{ id: string }>().promise);
      await act(async () => {
        render(visit());
      });
      expect(submit).not.toHaveBeenCalled();
      expect(read).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/game is full/i)).toBeVisible();
      expect(screen.getByText(/2 of 2 seats taken/)).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Watch this game' })).toBeNull();
    });

    it('admits a member of a full waiting room without posting', async () => {
      read.mockResolvedValueOnce({ ...full, players: [host, me] });
      show();
      expect(await screen.findByText('Board expected')).toBeVisible();
      expect(submit).not.toHaveBeenCalled();
    });

    it('checks again before taking a newly open seat and never retries a lost write', async () => {
      const refresh = pending<Lookup>();
      read
        .mockResolvedValueOnce(full)
        .mockReturnValueOnce(refresh.promise)
        .mockResolvedValueOnce(full);
      submit.mockRejectedValueOnce(new Error('Lost reply'));
      await act(async () => {
        render(visit());
      });
      expect(submit).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      expect(read).toHaveBeenCalledTimes(2);
      expect(submit).not.toHaveBeenCalled();
      await act(async () => {
        refresh.resolve({ ...full, playerCount: 1 });
      });
      expect(submit).toHaveBeenCalledTimes(1);
      expect(read).toHaveBeenCalledTimes(3);
      expect(screen.getByText('Lost reply')).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    });
  });

  it('lets the invitee retry a failed lookup and join once from fresh details', async () => {
    const fresh = pending<Lookup>();
    read.mockRejectedValueOnce(new Error('Offline')).mockReturnValueOnce(fresh.promise);
    submit.mockResolvedValueOnce({ id: waiting.id });
    await act(async () => {
      render(visit());
    });
    expect(submit).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    expect(screen.getByText('Joining the game…')).toBeVisible();
    expect(read).toHaveBeenCalledTimes(2);
    expect(submit).not.toHaveBeenCalled();
    await act(async () => {
      fresh.resolve(waiting);
    });
    expect(screen.getByText('Board expected')).toBeVisible();
    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit.mock.calls[0][0]).toBe(waiting.inviteCode);
  });

  it('can verify an existing seat after malformed initial data without posting', async () => {
    read
      .mockResolvedValueOnce({ ...waiting, playerCount: 7 })
      .mockResolvedValueOnce({ ...waiting, players: [me] });
    await act(async () => {
      render(visit());
    });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    });
    expect(screen.getByText('Board expected')).toBeVisible();
    expect(submit).not.toHaveBeenCalled();
  });

  const closed = ['paused', 'completed', 'finished', 'abandoned', 'cancelled'];
  it.each(['invalid', 'active', ...closed, 'unconfirmed'])(
    'offers no retry for %s invitations',
    async (mode) => {
      read
        .mockResolvedValueOnce({ ...waiting, status: mode === 'unconfirmed' ? 'waiting' : mode })
        .mockRejectedValueOnce(new Error('Offline'));
      submit.mockRejectedValueOnce(new Error('Lost reply'));
      await act(async () => {
        render(
          <MemoryRouter initialEntries={[mode === 'invalid' ? '/join/bad' : '/join/abcdefgh']}>
            <Visit onCommit={jest.fn()} />
          </MemoryRouter>
        );
      });
      expect(
        screen.getByText(mode === 'unconfirmed' ? 'Seat not confirmed' : 'You can’t join this game')
      ).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
      expect(submit).toHaveBeenCalledTimes(mode === 'unconfirmed' ? 1 : 0);
      expect(read).toHaveBeenCalledTimes(mode === 'invalid' ? 0 : mode === 'unconfirmed' ? 2 : 1);
    }
  );

  describe('invalid invite data', () => {
    it.each([
      { id: undefined },
      { id: ' ', players: [me] },
      { id: 'wrong/room', players: [me] },
      { id: null, status: 'active', allowSpectators: true },
      { players: undefined },
      { players: [null] },
      { players: [{ id: '' }] },
      { players: [me, null] },
      { players: [me, { ...me }], playerCount: 2 },
      { players: [{ id: 'host' }, { id: 'host' }], playerCount: 2, maxPlayers: 3 },
      { players: [me], status: 'active ' },
      { status: 'unknown' },
      { allowSpectators: 'false', status: 'active' },
      { maxPlayers: 2, playerCount: 3 },
    ])(
      'keeps invalid details out of navigation, seat requests and spectating (case %#)',
      async (overrides) => {
        read.mockResolvedValue({ ...waiting, ...overrides } as unknown as Lookup);
        await act(async () => {
          render(visit());
        });
        expect(submit).not.toHaveBeenCalled();
        expect(screen.getByText('You can’t join this game')).toBeVisible();
        expect(screen.getByText(/could not verify the invitation/i)).toBeVisible();
        expect(screen.queryByText(/Board |undefined|Cannot read/)).toBeNull();
        expect(screen.queryByRole('button', { name: 'Watch this game' })).toBeNull();
      }
    );

    it.each(['member', 'spectator'])(
      'does not treat duplicated seats as confirmation for a %s after a lost reply',
      async (role) => {
        const player = role === 'member' ? me : { ...me, id: 'host' };
        read.mockResolvedValueOnce(waiting).mockResolvedValueOnce({
          ...waiting,
          status: 'active',
          allowSpectators: true,
          players: [player, { ...player }],
          playerCount: 2,
        });
        submit.mockRejectedValueOnce(new Error('Lost reply'));
        await act(async () => {
          render(visit());
        });
        expect(screen.queryByText('Board expected')).toBeNull();
        expect(screen.queryByRole('button', { name: /^(Spectate|Watch this game)$/i })).toBeNull();
        expect(screen.getByText('Lost reply')).toBeVisible();
        expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
        expect(read).toHaveBeenCalledTimes(2);
        expect(submit).toHaveBeenCalledTimes(1);
      }
    );

    it('does not follow a broken join reply or publish a malformed recovery seat', async () => {
      read
        .mockResolvedValueOnce(waiting)
        .mockResolvedValueOnce({ ...waiting, players: [me, null] } as unknown as Lookup);
      submit.mockResolvedValueOnce({} as { id: string });
      await act(async () => {
        render(visit());
      });
      expect(screen.getByText('Seat not confirmed')).toBeVisible();
      expect(screen.queryByText(/Board |undefined|Cannot read/)).toBeNull();
      expect(read).toHaveBeenCalledTimes(2);
      expect(submit).toHaveBeenCalledTimes(1);
    });
  });

  it.each(['retry', 'check', 'moved', 'switched'])(
    'returns focus to the invitation response only for the requesting viewer (%s)',
    async (stage) => {
      const next = pending<Lookup>();
      if (stage === 'check') {
        read.mockResolvedValueOnce(waiting);
        submit.mockRejectedValueOnce(new Error('Lost reply'));
      }
      read.mockRejectedValueOnce(new Error('Offline')).mockReturnValueOnce(next.promise);
      const page = render(visit());
      const button = await screen.findByRole('button', {
        name: stage === 'check' ? 'Check my seat' : 'Try again',
      });
      expect(document.body).toHaveFocus();
      button.focus();
      fireEvent.click(button);
      const leave = screen.getByText('Leave');
      if (stage === 'moved') leave.focus();
      if (stage === 'switched') {
        read.mockRejectedValueOnce(new Error('New viewer'));
        mockViewer = 'second';
        page.rerender(visit());
      }
      await act(async () => {
        next.reject(new Error('Still offline'));
      });
      if (stage === 'switched') {
        expect(screen.getByText('New viewer')).toBeVisible();
        expect(document.body).toHaveFocus();
      } else if (stage === 'moved') expect(leave).toHaveFocus();
      else expect(screen.getByText('Still offline')).toHaveFocus();
      expect(submit).toHaveBeenCalledTimes(stage === 'check' ? 1 : 0);
    }
  );

  describe('read-only seat checks after a lost response', () => {
    const check = () => screen.getByRole('button', { name: 'Check my seat' });
    async function loseJoin() {
      read.mockResolvedValueOnce(waiting).mockRejectedValueOnce(new Error('Offline'));
      submit.mockRejectedValueOnce(new Error('Lost reply'));
      await act(async () => {
        render(visit());
      });
      expect(screen.getByText('Lost reply')).toBeVisible();
      expect(read).toHaveBeenCalledTimes(2);
      expect(submit).toHaveBeenCalledTimes(1);
    }

    it('finds a late seat after another offline read and an open room without posting again', async () => {
      await loseJoin();
      const late = pending<Lookup>();
      read
        .mockRejectedValueOnce(new Error('Offline'))
        .mockResolvedValueOnce(waiting)
        .mockReturnValueOnce(late.promise);
      for (const n of [3, 4]) {
        await act(async () => {
          fireEvent.click(check());
        });
        expect(screen.getByText('Seat not confirmed')).toBeVisible();
        expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
        expect(read).toHaveBeenCalledTimes(n);
        expect(submit).toHaveBeenCalledTimes(1);
      }
      fireEvent.click(check());
      expect(screen.getByText('Checking your seat…')).toBeVisible();
      expect(screen.queryByText(/seats taken|Players:|Check my seat/)).toBeNull();
      expect(read.mock.calls[4]).toEqual([waiting.inviteCode, expect.any(AbortSignal), me.id]);
      await act(async () => {
        late.resolve({ ...waiting, status: 'active', players: [me] });
      });
      expect(screen.getByText('Board expected')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
    });

    it.each([
      { id: 'other' },
      { boardType: 'square8' },
      { maxPlayers: 3 },
      { inviteCode: 'ijklmnop' },
    ])('stops when the room changes (%#)', async (changed) => {
      await loseJoin();
      read.mockResolvedValueOnce({
        ...waiting,
        ...changed,
        players: [me],
        status: 'active',
        allowSpectators: true,
      });
      await act(async () => {
        fireEvent.click(check());
      });
      expect(screen.getByText(/invitation changed/i)).toBeVisible();
      expect(
        screen.queryByText(
          /Board |Check my seat|Try again|seats taken|Players:|Spectate|Watch this game/
        )
      ).toBeNull();
      expect(submit).toHaveBeenCalledTimes(1);
    });

    it('keeps a changed sign-in visible on a manual check', async () => {
      await loseJoin();
      read.mockRejectedValueOnce(new Error('Your sign-in changed.'));
      await act(async () => {
        fireEvent.click(check());
      });
      expect(screen.getByText('Your sign-in changed.')).toBeVisible();
      expect(screen.queryByText('Lost reply')).toBeNull();
      expect(submit).toHaveBeenCalledTimes(1);
    });

    it('aborts a check on departure and ignores a late seat', async () => {
      await loseJoin();
      const late = pending<Lookup>();
      read.mockReturnValueOnce(late.promise);
      fireEvent.click(check());
      fireEvent.click(screen.getByText('Leave'));
      expect(read.mock.calls[2][1]?.aborted).toBe(true);
      await act(async () => {
        late.resolve({ ...waiting, players: [me] });
      });
      expect(screen.getByText('Elsewhere')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
    });
  });

  describe('invite read deadline', () => {
    beforeEach(() => {
      jest.useFakeTimers({ doNotFake: ['queueMicrotask', 'nextTick'] });
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    it('aborts a stalled manual seat check without renewing the join', async () => {
      const late = pending<Lookup>();
      read
        .mockResolvedValueOnce(waiting)
        .mockResolvedValueOnce(waiting)
        .mockReturnValueOnce(late.promise);
      submit.mockRejectedValueOnce(new Error('Lost reply'));
      await act(async () => {
        render(visit());
      });
      fireEvent.click(screen.getByRole('button', { name: 'Check my seat' }));
      await act(async () => {
        jest.advanceTimersByTime(15_000);
      });
      expect(read.mock.calls[2][1]?.aborted).toBe(true);
      expect(screen.getByText(/seat check timed out/i)).toBeVisible();
      await act(async () => {
        late.resolve({ ...waiting, players: [me] });
      });
      expect(screen.queryByText('Board expected')).toBeNull();
      expect(screen.getByRole('button', { name: 'Check my seat' })).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
      expect(jest.getTimerCount()).toBe(0);
    });

    it.each(['initial', 'recovery'])(
      'ends a stalled %s read and ignores a late seat',
      async (stage) => {
        const lookup = pending<Lookup>();
        if (stage === 'recovery') {
          read.mockResolvedValueOnce(waiting);
          submit.mockRejectedValueOnce(new Error('Could not confirm your seat'));
        }
        read.mockReturnValueOnce(lookup.promise);
        await act(async () => {
          render(visit());
        });
        const signal = read.mock.calls[stage === 'initial' ? 0 : 1]?.[1];
        expect(screen.getByText('Joining the game…')).toBeVisible();
        await act(async () => {
          jest.advanceTimersByTime(15_000);
        });
        expect(
          screen.getByText(stage === 'recovery' ? 'Seat not confirmed' : 'You can’t join this game')
        ).toBeVisible();
        expect(
          screen.getByText(stage === 'initial' ? /reopen the link/i : 'Could not confirm your seat')
        ).toBeVisible();
        expect(Boolean(screen.queryByRole('button', { name: 'Try again' }))).toBe(
          stage === 'initial'
        );
        expect(signal?.aborted).toBe(true);
        await act(async () => {
          lookup.resolve({ ...waiting, players: [me] });
        });
        expect(screen.queryByText('Board expected')).toBeNull();
        expect(read).toHaveBeenCalledTimes(stage === 'initial' ? 1 : 2);
        expect(submit).toHaveBeenCalledTimes(stage === 'initial' ? 0 : 1);
        expect(jest.getTimerCount()).toBe(0);
      }
    );

    describe('fresh room details after a failed join', () => {
      it.each(['offline', 'timeout', 'room', 'code'])(
        'hides the initial seat count when recovery cannot confirm the invitation (%s)',
        async (problem) => {
          read.mockResolvedValueOnce(waiting);
          const late = pending<Lookup>();
          if (problem === 'offline') read.mockRejectedValueOnce(new Error('Offline'));
          else if (problem === 'timeout') read.mockReturnValueOnce(late.promise);
          else
            read.mockResolvedValueOnce({
              ...waiting,
              ...(problem === 'room' ? { id: 'other' } : { inviteCode: 'ijklmnop' }),
              status: 'active',
              allowSpectators: true,
              playerCount: 2,
            });
          submit.mockRejectedValueOnce(new Error('Game full'));
          await act(async () => {
            render(visit());
          });
          if (problem === 'timeout') {
            await act(async () => {
              jest.advanceTimersByTime(15_000);
            });
            await act(async () => {
              late.resolve({ ...waiting, players: [me] });
            });
          }
          expect(
            screen.getByText(problem === 'code' ? /invitation changed/i : 'Game full')
          ).toBeVisible();
          expect(screen.queryByText(/seats taken/)).toBeNull();
          expect(screen.queryByRole('button', { name: 'Watch this game' })).toBeNull();
          expect(read).toHaveBeenCalledTimes(2);
          expect(submit).toHaveBeenCalledTimes(1);
        }
      );

      it.each(['active', 'waiting'])(
        'keeps the verified %s count and permission',
        async (status) => {
          read.mockResolvedValueOnce(waiting).mockResolvedValueOnce({
            ...waiting,
            status,
            allowSpectators: true,
            playerCount: 2,
          });
          submit.mockRejectedValueOnce(new Error('Game full'));
          await act(async () => {
            render(visit());
          });
          expect(screen.getByText(/Small hex board/)).toHaveTextContent('2 of 2 seats taken');
          expect(Boolean(screen.queryByRole('button', { name: 'Watch this game' }))).toBe(
            status === 'active'
          );
          expect(submit).toHaveBeenCalledTimes(1);
        }
      );
    });

    it('cancels the lookup and its deadline on leaving the page', async () => {
      const lookup = pending<Lookup>();
      read.mockReturnValueOnce(lookup.promise);
      render(visit());
      fireEvent.click(screen.getByText('Leave'));
      expect(read.mock.calls[0]?.[1]?.aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
      await act(async () => {
        lookup.resolve(waiting);
      });
      expect(screen.getByText('Elsewhere')).toBeVisible();
      expect(submit).not.toHaveBeenCalled();
    });

    describe('invite write limit', () => {
      it.each(['member', 'unconfirmed', 'offline'])(
        'checks the seat once after an unanswered join (%s)',
        async (recovery) => {
          const join = pending<{ id: string }>();
          read.mockResolvedValueOnce(waiting);
          if (recovery === 'offline') read.mockReturnValueOnce(pending<Lookup>().promise);
          else
            read.mockResolvedValueOnce({
              ...waiting,
              players: recovery === 'member' ? [me] : [],
              playerCount: 2,
            });
          submit.mockReturnValueOnce(join.promise);
          await act(async () => {
            render(visit());
          });
          await act(async () => {
            jest.advanceTimersByTime(29_999);
          });
          expect(read).toHaveBeenCalledTimes(1);
          expect(screen.getByText('Joining the game…')).toBeVisible();
          await act(async () => {
            jest.advanceTimersByTime(1);
          });
          expect(read).toHaveBeenCalledTimes(2);
          expect(submit.mock.calls[0][1]?.aborted).toBe(true);
          expect(read.mock.calls[0][1]?.aborted).toBe(false);
          if (recovery === 'offline') {
            expect(screen.getByText('Joining the game…')).toBeVisible();
            await act(async () => {
              jest.advanceTimersByTime(15_000);
            });
            expect(read.mock.calls[1][1]?.aborted).toBe(true);
            expect(screen.queryByText(/seats taken/)).toBeNull();
          }
          const result =
            recovery === 'member' ? 'Board expected' : /could not confirm your seat.*lobby/i;
          expect(screen.getByText(result)).toBeVisible();
          await act(async () => {
            if (recovery === 'unconfirmed') join.reject(new Error('Late rejection'));
            else join.resolve({ id: 'expected' });
          });
          expect(screen.getByText(result)).toBeVisible();
          expect(read).toHaveBeenCalledTimes(2);
          expect(submit).toHaveBeenCalledTimes(1);
          expect(jest.getTimerCount()).toBe(0);
        }
      );

      it('aborts the pending submission on departure without checking the seat', async () => {
        read.mockResolvedValueOnce(waiting);
        submit.mockReturnValueOnce(pending<{ id: string }>().promise);
        await act(async () => {
          render(visit());
        });
        fireEvent.click(screen.getByText('Leave'));
        expect(submit.mock.calls[0][1]?.aborted).toBe(true);
        expect(jest.getTimerCount()).toBe(0);
        await act(async () => {
          jest.advanceTimersByTime(60_000);
        });
        expect(read).toHaveBeenCalledTimes(1);
        expect(submit).toHaveBeenCalledTimes(1);
        expect(screen.getByText('Elsewhere')).toBeVisible();
      });
    });

    it('clears a completed lookup deadline while a single write is pending', async () => {
      const join = pending<{ id: string }>();
      read.mockResolvedValueOnce(waiting);
      submit.mockReturnValueOnce(join.promise);
      await act(async () => {
        render(visit());
      });
      // Only the longer write deadline remains.
      expect(jest.getTimerCount()).toBe(1);
      await act(async () => {
        jest.advanceTimersByTime(16_000);
      });
      expect(read.mock.calls[0][1]?.aborted).toBe(false);
      expect(submit.mock.calls[0][1]?.aborted).toBe(false);
      expect(submit).toHaveBeenCalledTimes(1);
      expect(read).toHaveBeenCalledTimes(1);
      await act(async () => {
        join.resolve({ id: waiting.id });
      });
      expect(screen.getByText('Board expected')).toBeVisible();
      expect(jest.getTimerCount()).toBe(0);
    });
  });

  function Visit({ onCommit }: { onCommit: (s: string) => void }) {
    const path = useLocation().pathname;
    useLayoutEffect(() => {
      onCommit(document.body.textContent ?? '');
    }, [path, onCommit]);
    return (
      <>
        <Link to="/join/ijklmnop">Another invitation</Link>
        <Link to="/join/abcdefgh/">Same invitation</Link>
        <Link to="/elsewhere">Leave</Link>
        <Routes>
          <Route path="/join/:inviteCode" element={<JoinByInvitePage />} />
          <Route path="/game/:id" element={<Game />} />
          <Route path="/elsewhere" element={<p>Elsewhere</p>} />
        </Routes>
      </>
    );
  }
  function visit(onCommit = jest.fn()) {
    return (
      <MemoryRouter initialEntries={['/join/abcdefgh']}>
        <Visit onCommit={onCommit} />
      </MemoryRouter>
    );
  }

  it.each(['pending', 'lost', 'recovering'])(
    'keeps a single %s seat request across equivalent invitation paths',
    async (stage) => {
      const join = pending<{ id: string }>();
      const recovery = pending<Lookup>();
      read.mockResolvedValue(waiting);
      if (stage === 'recovering')
        read.mockResolvedValueOnce(waiting).mockReturnValueOnce(recovery.promise);
      if (stage === 'pending') submit.mockReturnValueOnce(join.promise);
      else submit.mockRejectedValue(new Error('Lost reply'));
      await act(async () => {
        render(visit());
      });
      expect(submit).toHaveBeenCalledTimes(1);
      const count = stage === 'pending' ? 1 : 2;
      expect(read).toHaveBeenCalledTimes(count);
      await act(async () => {
        fireEvent.click(screen.getByText('Same invitation'));
      });
      expect(submit).toHaveBeenCalledTimes(1);
      expect(read).toHaveBeenCalledTimes(count);
      if (stage === 'lost') {
        expect(screen.getByText('Lost reply')).toBeVisible();
        expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
        return;
      }
      if (stage === 'pending') {
        expect(submit.mock.calls[0][1]?.aborted).toBe(false);
        await act(async () => {
          join.resolve({ id: waiting.id });
        });
      } else {
        expect(read.mock.calls[1][1]?.aborted).toBe(false);
        await act(async () => {
          recovery.resolve({ ...waiting, players: [me] });
        });
      }
      expect(screen.getByText('Board expected')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['lookup', 'join', 'recovery'])(
    'ignores late %s after leaving the invite',
    async (stage) => {
      const lookup = pending<Lookup>();
      const join = pending<{ id: string }>();
      if (stage === 'lookup') read.mockReturnValueOnce(lookup.promise);
      else {
        read.mockResolvedValueOnce(waiting).mockReturnValueOnce(lookup.promise);
        if (stage === 'join') submit.mockReturnValueOnce(join.promise);
        else submit.mockRejectedValueOnce(new Error('Lost reply'));
      }
      await act(async () => {
        render(visit());
      });
      expect(read).toHaveBeenCalledTimes(stage === 'recovery' ? 2 : 1);
      expect(submit).toHaveBeenCalledTimes(stage === 'lookup' ? 0 : 1);
      fireEvent.click(screen.getByText('Leave'));
      await act(async () => {
        if (stage === 'join') join.resolve({ id: waiting.id });
        else lookup.resolve({ ...waiting, players: [me] });
      });
      expect(screen.getByText('Elsewhere')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(stage === 'lookup' ? 0 : 1);
    }
  );

  describe('one invitation across seat decisions', () => {
    const watch = /^(Spectate|Watch this game)$/i;
    const full = { ...waiting, playerCount: 2 };

    it.each([
      ['board', { boardType: 'square19' }],
      ['capacity', { maxPlayers: 4 }],
      ['link', { inviteCode: 'ijklmnop' }],
    ] as const)(
      'verifies a same-id join reply with a conflicting %s before following it',
      async (_, changed) => {
        read
          .mockResolvedValueOnce(waiting)
          .mockResolvedValueOnce({ ...waiting, ...changed, players: [me] });
        const reply = { ...waiting, ...changed };
        submit.mockResolvedValueOnce(reply);
        await act(async () => {
          render(visit());
        });
        expect(screen.queryByText(/Board |seats taken/)).toBeNull();
        expect(screen.getByText(/invitation changed/i)).toBeVisible();
        expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
        expect(read).toHaveBeenCalledTimes(2);
        expect(submit).toHaveBeenCalledTimes(1);
      }
    );

    it('accepts a matching seat check after an inconsistent join reply without a second write', async () => {
      read.mockResolvedValueOnce(waiting).mockResolvedValueOnce({ ...waiting, players: [me] });
      const reply = { ...waiting, maxPlayers: 4 };
      submit.mockResolvedValueOnce(reply);
      render(visit());
      expect(await screen.findByText('Board expected')).toBeVisible();
      expect(read).toHaveBeenCalledTimes(2);
      expect(submit).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['game', { id: 'replacement' }],
      ['board', { boardType: 'square8' }],
      ['capacity', { maxPlayers: 4 }],
    ] as const)('rejects a different %s on retry even after a failed read', async (_, changed) => {
      read
        .mockResolvedValueOnce(full)
        .mockRejectedValueOnce(new Error('Offline'))
        .mockResolvedValueOnce({ ...waiting, ...changed });
      submit.mockResolvedValueOnce({ id: 'id' in changed ? changed.id : waiting.id });
      show();
      await screen.findByText(/game is full/i);
      for (let i = 0; i < 2; i++) {
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
        });
      }
      expect(read).toHaveBeenCalledTimes(3);
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText(/invitation changed/i)).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
      expect(screen.queryByText(/seats taken|Players:|Board /)).toBeNull();
    });

    it('does not transfer an explicit confirmation to a different room after switching viewers', async () => {
      const first = pending<Lookup>();
      read
        .mockReturnValueOnce(first.promise)
        .mockResolvedValueOnce(waiting)
        .mockResolvedValueOnce({ ...waiting, id: 'replacement' });
      submit.mockResolvedValueOnce({ id: 'replacement' });
      const page = render(visit());
      mockViewer = 'next';
      page.rerender(visit());
      const confirm = await screen.findByRole('button', { name: 'Join this game' });
      await act(async () => {
        fireEvent.click(confirm);
        first.resolve({ ...waiting, players: [me] });
      });
      expect(submit).not.toHaveBeenCalled();
      expect(screen.getByText(/invitation changed/i)).toBeVisible();
      expect(screen.queryByText(/Board |seats taken|Players:/)).toBeNull();
    });

    it.each([
      ['watch', { boardType: 'square19', allowSpectators: true }],
      ['return', { maxPlayers: 3, players: [me] }],
    ] as const)('rejects a conflicting %s after a lost join reply', async (_, changed) => {
      read.mockResolvedValueOnce(waiting).mockResolvedValueOnce({
        ...waiting,
        ...changed,
        status: 'active',
        players: 'players' in changed ? [...changed.players] : [],
      });
      submit.mockRejectedValueOnce(new Error('Lost reply'));
      await act(async () => {
        render(visit());
      });
      expect(read).toHaveBeenCalledTimes(2);
      expect(submit).toHaveBeenCalledTimes(1);
      expect(screen.queryByRole('button', { name: watch })).toBeNull();
      expect(screen.queryByText(/Board |Players:|seats taken/)).toBeNull();
      expect(screen.getByText(/invitation changed/i)).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    });

    it('accepts a rejected room when it belongs to a different invitation', async () => {
      read
        .mockResolvedValueOnce(full)
        .mockResolvedValueOnce({ ...waiting, id: 'next' })
        .mockResolvedValueOnce({
          ...waiting,
          inviteCode: 'ijklmnop',
          id: 'next',
          boardType: 'square8',
        });
      submit.mockResolvedValueOnce({ id: 'next' });
      render(visit());
      await screen.findByText(/game is full/i);
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      expect(await screen.findByText(/invitation changed/i)).toBeVisible();
      expect(submit).not.toHaveBeenCalled();
      fireEvent.click(screen.getByText('Another invitation'));
      expect(await screen.findByText('Board next')).toBeVisible();
      expect(submit).toHaveBeenCalledTimes(1);
      expect(submit.mock.calls[0][0]).toBe('ijklmnop');
    });
  });

  it('does not let the first lookup displace a second invitation', async () => {
    const lookup = pending<Lookup>();
    read
      .mockReturnValueOnce(lookup.promise)
      .mockResolvedValueOnce({ ...waiting, id: 'next', inviteCode: 'ijklmnop', players: [me] });
    render(visit());
    fireEvent.click(screen.getByText('Another invitation'));
    await act(async () => {
      lookup.resolve({ ...waiting, players: [me] });
    });
    expect(screen.getByText('Board next')).toBeVisible();
    expect(submit).not.toHaveBeenCalled();
  });

  it.each(['invitation', 'viewer'])(
    'never commits departed game details to the next %s',
    async (change) => {
      read
        .mockResolvedValueOnce({ ...waiting, status: 'active', allowSpectators: true })
        .mockReturnValueOnce(pending<Lookup>().promise);
      const page = render(visit());
      expect(await screen.findByText('Watch this game')).toBeVisible();
      const commit = jest.fn();
      if (change === 'viewer') {
        mockViewer = 'next';
        page.rerender(visit(commit));
      } else {
        page.rerender(visit(commit));
        commit.mockClear();
        fireEvent.click(screen.getByText('Another invitation'));
      }
      expect(commit).toHaveBeenCalledTimes(1);
      expect(commit.mock.calls[0][0]).not.toMatch(/Spectate|hex8|Cannot Join Game/);
      expect(read).toHaveBeenCalledTimes(2);
      expect(submit).not.toHaveBeenCalled();
    }
  );

  it.each(['waiting', 'member', 'recovery'])(
    'rejects a mismatched invitation on %s',
    async (stage) => {
      const other = {
        ...waiting,
        inviteCode: 'ijklmnop',
        players: stage === 'waiting' ? [] : [me],
      };
      if (stage === 'recovery') {
        read.mockResolvedValueOnce(waiting);
        submit.mockRejectedValueOnce(new Error('Lost reply'));
      }
      read.mockResolvedValue(other);
      await act(async () => {
        render(visit());
      });
      expect(submit).toHaveBeenCalledTimes(stage === 'recovery' ? 1 : 0);
      expect(screen.getByText('You can’t join this game')).toBeVisible();
      expect(screen.queryByText('Board expected')).toBeNull();
    }
  );
});
