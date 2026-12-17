import { render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useParams } from 'react-router-dom';
import JoinByInvitePage from '../../src/client/pages/JoinByInvitePage';
import { gameApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'guest' } }),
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
  await screen.findByText('Cannot Join Game');
  expect(Boolean(screen.queryByRole('button', { name: 'Spectate' }))).toBe(allowSpectators);
  expect(submit).not.toHaveBeenCalled();
});
it('uses one read after a race without retrying a non-member write', async () => {
  read
    .mockResolvedValueOnce(waiting)
    .mockResolvedValue({ ...waiting, status: 'active', playerCount: 2 });
  submit.mockRejectedValue(new Error('Game changed'));
  show();
  expect(await screen.findByText('This game is already in progress.')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Spectate' })).toBeNull();
  expect(read).toHaveBeenCalledTimes(2);
  expect(submit).toHaveBeenCalledTimes(1);
});
it('does not substitute a different room on recovery', async () => {
  read
    .mockResolvedValueOnce(waiting)
    .mockResolvedValue({ ...waiting, id: 'different', players: [me] });
  submit.mockRejectedValue(new Error('Game changed'));
  show();
  expect(await screen.findByText('Cannot Join Game')).toBeVisible();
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
