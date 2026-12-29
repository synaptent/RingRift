import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as opponents from '../../../src/client/utils/aiOpponent';
import * as local from '../../../src/client/services/LocalGameStorage';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null }),
}));

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

function showOptions() {
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  const game = {
    gameId: 'saved',
    boardType: 'square8',
    numPlayers: 2,
    totalMoves: 0,
    winner: null,
    completed: false,
    createdAt: '2026-01-01T00:00:00Z',
    source: 'saved games',
  };
  const requests: string[] = [];
  let valid = false;
  const ok = (payload: object) =>
    ({ ok: true, status: 200, json: async () => ({ success: true, ...payload }) }) as Response;
  global.fetch = jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (!url.startsWith('/api/selfplay/')) return { ok: false, status: 503 } as Response;
    requests.push(url);
    if (url.endsWith('/databases')) {
      return ok({ databases: [{ path: 'one', name: 'Archive', gameCount: 1 }] });
    }
    if (url.includes('/games?')) return ok({ games: [game] });
    const initialState = serializeGameState(
      createTestGameState({ currentPlayer: 1, boardType: valid ? 'square8' : 'hex8' })
    );
    return ok({ game: { ...game, initialState, moves: [] } });
  });

  render(
    <MemoryRouter initialEntries={['/sandbox']}>
      <SandboxProvider>
        <SandboxGameHost />
      </SandboxProvider>
    </MemoryRouter>
  );
  fireEvent.click(screen.getByRole('button', { name: 'More options' }));
  const correctOpening = () => {
    valid = true;
  };
  return { requests, correctOpening };
}

async function openArchive() {
  const options = showOptions();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: /browse self-play games/i }));
  });
  const dialog = screen.getByRole('dialog', { name: 'Self-Play Game Browser' });
  return { dialog, ...options };
}

it.each([
  ['Browse saved positions', 'Load Scenario'],
  ['Browse self-play games', 'Self-Play Game Browser'],
])('does not reopen %s on a held Enter after Close returns focus', async (button, title) => {
  const user = userEvent.setup();
  showOptions();
  const opener = screen.getByRole('button', { name: button });
  opener.focus();
  await user.keyboard('{Enter}');
  const dialog = await screen.findByRole('dialog', { name: title });
  within(dialog).getByRole('button', { name: 'Close' }).focus();
  await user.keyboard('{Enter}');
  expect(dialog).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
  expect(fireEvent.keyDown(opener, { key: 'Enter', repeat: true })).toBe(false);
  await user.keyboard('{Enter}');
  expect(await screen.findByRole('dialog', { name: title })).toBeVisible();
});

it('keeps the archive list and retries the same game after the sandbox rejects its opening', async () => {
  const { dialog, requests, correctOpening } = await openArchive();
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: 'Load' }));
  });
  expect(requests[2]).toBe('/api/selfplay/games/saved?db=one');
  expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
  expect(dialog).toBeInTheDocument();
  expect(within(dialog).getByText('Recording does not match the board or players.')).toBeVisible();
  expect(within(dialog).getByText('saved games', { selector: 'td' })).toBeVisible();

  correctOpening();
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: 'Retry' }));
  });
  expect(requests).toHaveLength(4);
  expect(requests[3]).toBe(requests[2]);
  expect(dialog).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
});

it('does not start playback after the player closes the archive during a check', async () => {
  const { dialog, correctOpening } = await openArchive();
  correctOpening();
  let finish!: () => void;
  const check = jest.spyOn(opponents, 'checkOpponents').mockReturnValueOnce(
    new Promise((resolve) => {
      finish = () => resolve('service');
    })
  );
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: 'Load' }));
  });
  expect(check).toHaveBeenCalledTimes(1);
  fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
  expect(dialog).not.toBeInTheDocument();
  await act(async () => finish());
  expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: /browse self-play games/i })).toBeEnabled();
});
