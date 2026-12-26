import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { gameApi } from '../../../src/client/services/api';
import * as local from '../../../src/client/services/LocalGameStorage';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'player' } }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn(),
}));

const savedFetch = global.fetch;
type Game = Awaited<ReturnType<typeof gameApi.createGame>>;
const created = { id: 'hosted' } as Game;

beforeEach(() => {
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  jest.spyOn(gameApi, 'createGame').mockResolvedValue(created);
  jest.mocked(checkOpponents).mockReset().mockResolvedValue('service');
});
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

async function retainedBoard() {
  render(
    <MemoryRouter initialEntries={['/sandbox?preset=sq8-2h']}>
      <SandboxProvider>
        <Link to="/sandbox?preset=hex8-1h-1ai">Play Hex8</Link>
        <Routes>
          <Route path="/sandbox" element={<SandboxGameHost />} />
          <Route path="/game/hosted" element={<p>Hosted game</p>} />
        </Routes>
      </SandboxProvider>
    </MemoryRouter>
  );
  const board = await screen.findByTestId('board-view');
  expect(gameApi.createGame).not.toHaveBeenCalled();
  return board;
}
const start = () => fireEvent.click(screen.getByText('Play Hex8'));
const setup = () => screen.getByRole('button', { name: 'Change setup' });

it.each(['success', 'failure'])(
  'keeps the prior game mounted until creation returns %s',
  async (outcome) => {
    const board = await retainedBoard();
    let settle!: () => void;
    jest.mocked(gameApi.createGame).mockImplementationOnce(
      () =>
        new Promise((resolve, reject) => {
          settle = () => (outcome === 'success' ? resolve(created) : reject(new Error('Offline')));
        })
    );
    start();
    expect(await screen.findByText('Creating your game…')).toBeVisible();
    fireEvent.click(setup());
    expect(board).toBeInTheDocument();
    expect(setup()).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Start game' })).not.toBeInTheDocument();
    const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
    await act(async () => settle());
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
    if (outcome === 'success') {
      expect(screen.getByText('Hosted game')).toBeVisible();
    } else {
      expect(errors).toHaveBeenCalledWith(
        expect.stringContaining('falling back'),
        expect.any(Error)
      );
      expect(setup()).toBeEnabled();
      fireEvent.click(setup());
      expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
    }
  }
);

it('still cancels the reversible preset check when returning to setup', async () => {
  await retainedBoard();
  let finish!: () => void;
  jest.mocked(checkOpponents).mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = () => resolve('service');
      })
  );
  start();
  expect(await screen.findByText('Checking AI opponents…')).toBeVisible();
  expect(setup()).toBeEnabled();
  fireEvent.click(setup());
  await act(async () => finish());
  expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
  expect(gameApi.createGame).not.toHaveBeenCalled();
});
