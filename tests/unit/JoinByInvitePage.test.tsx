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

  it.each(['invalid', 'active', 'completed', 'unconfirmed'])(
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
      expect(screen.getByText('You can’t join this game')).toBeVisible();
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

    it('does not follow a broken join reply or publish a malformed recovery seat', async () => {
      read
        .mockResolvedValueOnce(waiting)
        .mockResolvedValueOnce({ ...waiting, players: [me, null] } as unknown as Lookup);
      submit.mockResolvedValueOnce({} as { id: string });
      await act(async () => {
        render(visit());
      });
      expect(screen.getByText('You can’t join this game')).toBeVisible();
      expect(screen.queryByText(/Board |undefined|Cannot read/)).toBeNull();
      expect(read).toHaveBeenCalledTimes(2);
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
        expect(screen.getByText('You can’t join this game')).toBeVisible();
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
