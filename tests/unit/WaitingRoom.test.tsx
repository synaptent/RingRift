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
    .mockResolvedValueOnce({ ...details, player1Id: 'B', inviteCode: 'fresh-b' });
  const { rerender } = render(view([host, guest], 'B'));
  rerender(view([{ ...guest, playerNumber: 1 }], 'B'));
  expect(await screen.findByText(/join\/fresh-b/)).toBeVisible();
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
  fireEvent.click(screen.getByRole('button', { name: 'Copy Invite Link' }));
  expect(await screen.findByLabelText(/Select and copy/)).toHaveValue(
    window.location.origin + '/join/invite-a'
  );
});

it('a failed waiting-room departure never retries as an active resignation', async () => {
  leave.mockRejectedValueOnce(new Error('Status changed'));
  render(view([host, guest]));
  fireEvent.click(await screen.findByRole('button', { name: 'Leave game' }));
  await waitFor(() => expect(screen.getByRole('alert')).toBeVisible());
  expect(leave.mock.calls).toEqual([['room', 'waiting']]);
  expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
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
    expect(leave.mock.calls).toEqual([['room', 'waiting']]);
    return { rerender, finish, fail };
  }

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
      ['room', 'waiting'],
      ['room', 'waiting'],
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
