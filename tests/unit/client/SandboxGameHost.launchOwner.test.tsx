import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { gameApi, UnconfirmedGameCreation } from '../../../src/client/services/api';
import * as local from '../../../src/client/services/LocalGameStorage';

let mockLoading = false;
let mockAccount: string | null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ isLoading: mockLoading, user: mockAccount ? { id: mockAccount } : null }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn(),
}));

const savedFetch = global.fetch;
type Game = Awaited<ReturnType<typeof gameApi.createGame>>;
const created = { id: 'old-game' } as Game;

function host(link = false) {
  return (
    <MemoryRouter initialEntries={[link ? '/sandbox?preset=sq8-1h-1ai' : '/sandbox']}>
      <SandboxProvider>
        <Routes>
          <Route path="/sandbox" element={<SandboxGameHost />} />
          <Route path="/game/:id" element={<p>Hosted game</p>} />
        </Routes>
      </SandboxProvider>
    </MemoryRouter>
  );
}

beforeEach(() => {
  mockAccount = 'first';
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  jest.spyOn(gameApi, 'createGame').mockResolvedValue(created);
  jest.mocked(checkOpponents).mockReset().mockResolvedValue('service');
});
afterEach(() => {
  mockLoading = false;
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

const start = () => screen.getByRole('button', { name: 'Start game' });

it.each(['second', null, 'first'])(
  'a readiness result belongs to the original player (now %s)',
  async (account) => {
    let finish!: () => void;
    jest.mocked(checkOpponents).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = () => resolve('service');
        })
    );
    const page = render(host());
    fireEvent.click(start());
    const signal = jest.mocked(checkOpponents).mock.calls[0][4];
    expect(signal?.aborted).toBe(false);
    mockAccount = account;
    page.rerender(host());
    await act(async () => finish());
    if (account === 'first') {
      expect(gameApi.createGame).toHaveBeenCalledTimes(1);
      expect(screen.getByText('Hosted game')).toBeVisible();
      return;
    }
    expect(gameApi.createGame).not.toHaveBeenCalled();
    expect(signal?.aborted).toBe(true);
    expect(start()).toBeEnabled();
    if (account) {
      fireEvent.click(start());
      expect(await screen.findByText('Hosted game')).toBeVisible();
      expect(gameApi.createGame).toHaveBeenCalledTimes(1);
    }
  }
);

it.each(['confirmed', 'unconfirmed'])(
  'ignores a late %s creation after a player switch',
  async (outcome) => {
    let finish!: () => void;
    jest.mocked(gameApi.createGame).mockImplementationOnce(
      () =>
        new Promise((resolve, reject) => {
          finish = () =>
            outcome === 'confirmed' ? resolve(created) : reject(new Error('Interrupted'));
        })
    );
    const page = render(host());
    fireEvent.click(start());
    await waitFor(() => expect(gameApi.createGame).toHaveBeenCalledTimes(1));
    mockAccount = 'other';
    page.rerender(host());
    await act(async () => finish());
    expect(screen.queryByText('Hosted game')).not.toBeInTheDocument();
    expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    expect(start()).toBeEnabled();
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
  }
);

it('the replacement can start immediately and keeps control when the old check settles', async () => {
  let old!: () => void;
  let current!: () => void;
  const check = jest.mocked(checkOpponents);
  check
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          old = () => resolve('service');
        })
    )
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          current = () => resolve('service');
        })
    );
  const page = render(host());
  fireEvent.click(start());
  mockAccount = 'other';
  page.rerender(host());
  fireEvent.click(start());
  expect(check).toHaveBeenCalledTimes(2);
  await act(async () => old());
  expect(start()).toBeDisabled();
  expect(gameApi.createGame).not.toHaveBeenCalled();
  expect(check.mock.calls[1][4]?.aborted).toBe(false);
  await act(async () => current());
  expect(gameApi.createGame).toHaveBeenCalledTimes(1);
  expect(screen.getByText('Hosted game')).toBeVisible();
});

it.each([true, false])(
  'keeps the original local start during profile loading (link %s)',
  async (link) => {
    mockLoading = true;
    mockAccount = null;
    let finish!: () => void;
    const ready = jest.mocked(checkOpponents);
    ready.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = () => resolve('service');
        })
    );
    const view = render(host(link));
    if (!link) fireEvent.click(start());
    await waitFor(() => expect(ready).toHaveBeenCalledTimes(1));
    const signal = ready.mock.calls[0][4];
    mockAccount = 'first';
    mockLoading = false;
    view.rerender(host(link));
    expect(signal?.aborted).toBe(false);
    await act(async () => finish());
    expect(await screen.findByTestId('board-view')).toBeVisible();
    expect(ready).toHaveBeenCalledTimes(1);
    expect(gameApi.createGame).not.toHaveBeenCalled();
  }
);

it.each(['dismiss', 'reset'])(
  'keeps the local board but limits online recovery to its creator until %s',
  async (action) => {
    jest.mocked(gameApi.createGame).mockRejectedValueOnce(new UnconfirmedGameCreation());
    const page = render(host());
    fireEvent.click(start());
    const board = await screen.findByTestId('board-view');
    const check = () => screen.queryByRole('link', { name: 'Check games in a new tab' });
    expect(check()).toBeVisible();
    mockAccount = 'second';
    page.rerender(host());
    expect(check()).toBeNull();
    expect(screen.getByTestId('board-view')).toBe(board);
    mockAccount = 'first';
    page.rerender(host());
    expect(check()).toBeVisible();
    if (action === 'reset') {
      fireEvent.click(screen.getByRole('button', { name: 'Change setup' }));
      expect(start()).toBeEnabled();
    } else {
      fireEvent.click(screen.getByRole('button', { name: 'Dismiss online game notice' }));
      expect(screen.getByTestId('board-view')).toBe(board);
    }
    expect(check()).toBeNull();
    expect(screen.queryByText(/its clock running/i)).toBeNull();
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
  }
);
