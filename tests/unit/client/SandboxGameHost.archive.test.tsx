import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as opponents from '../../../src/client/utils/aiOpponent';
import * as local from '../../../src/client/services/LocalGameStorage';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../../src/client/sandbox/scenarioTypes';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

let mockViewer: string | null | undefined = null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    user: mockViewer ? { id: mockViewer } : null,
    isLoading: mockViewer === undefined,
  }),
}));

const savedFetch = global.fetch;
afterEach(() => {
  mockViewer = null;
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

  const host = () => (
    <MemoryRouter initialEntries={['/sandbox']}>
      <SandboxProvider>
        <SandboxGameHost />
      </SandboxProvider>
    </MemoryRouter>
  );
  const view = render(host());
  fireEvent.click(screen.getByRole('button', { name: 'More options' }));
  const correctOpening = () => {
    valid = true;
  };
  return { requests, correctOpening, refresh: () => view.rerender(host()) };
}

async function openRecordingFiles() {
  showOptions();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Browse saved positions' }));
  });
  fireEvent.click(screen.getByText(/My Scenarios/));
  const dialog = screen.getByRole('dialog', { name: 'Load Scenario' });
  const input = dialog.querySelector<HTMLInputElement>('input[accept=".json"]');
  if (!input) throw new Error('Missing JSON import');
  const add = async (name: string, player: number) => {
    const file = new File([''], name + '.json');
    Object.defineProperty(file, 'text', {
      value: async () =>
        JSON.stringify({
          kind: 'ringrift_sandbox_fixture_v1',
          id: name,
          name,
          boardType: 'square8',
          moveHistory: [{ type: 'place_ring', player, to: { x: 2, y: 3 } }],
        }),
    });
    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
    });
    expect(within(dialog).getByText(name)).toBeVisible();
  };
  await add('Good opening', 1);
  return { dialog, add };
}

function saveRecordingSnapshot(metadata: object) {
  const bytes = JSON.stringify([
    {
      id: 'saved',
      name: 'Saved snapshot',
      source: 'custom',
      tags: [],
      boardType: 'square8',
      playerCount: 2,
      state: serializeGameState(createTestGameState({ currentPlayer: 1 })),
      selfPlayMeta: { dbPath: 'sandbox_fixture', gameId: 'saved', totalMoves: 0, ...metadata },
    },
  ]);
  localStorage.setItem(CUSTOM_SCENARIOS_STORAGE_KEY, bytes);
  return bytes;
}

it.each([{ completed: true }, { rows: [] }, { winner: 1 }])(
  'keeps the file preview when a saved recording has %j but no actions',
  async (metadata) => {
    const saved = saveRecordingSnapshot(metadata);
    const { dialog } = await openRecordingFiles();
    const [good, broken] = within(dialog).getAllByRole('button', { name: 'Load' });
    broken.focus();
    await act(async () => {
      fireEvent.click(broken);
    });
    expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    expect(localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY)).toBe(saved);
    expect(dialog).toBeInTheDocument();
    expect(broken).toHaveFocus();
    expect(within(dialog).getByRole('alert')).toHaveTextContent('Recording has no actions.');
    await act(async () => {
      fireEvent.click(good);
    });
    expect(dialog).not.toBeInTheDocument();
    expect(screen.getByTestId('board-view')).toBeInTheDocument();
  }
);

it('opens an ordinary saved snapshot with recording metadata but no separate action list', async () => {
  saveRecordingSnapshot({});
  const { dialog } = await openRecordingFiles();
  const [, snapshot] = within(dialog).getAllByRole('button', { name: 'Load' });
  await act(async () => {
    fireEvent.click(snapshot);
  });
  expect(dialog).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
});

it('keeps a second file available when an imported recording fails replay', async () => {
  const { dialog, add } = await openRecordingFiles();
  await add('Wrong player', 2);
  const [broken, good] = within(dialog).getAllByRole('button', { name: 'Load' });
  broken.focus();
  await act(async () => {
    fireEvent.click(broken);
  });
  expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
  expect(dialog).toBeInTheDocument();
  expect(broken).toHaveFocus();
  expect(within(dialog).getByRole('alert')).toHaveTextContent(
    /conflicts with the position at action 1/i
  );
  await act(async () => {
    fireEvent.click(good);
  });
  expect(dialog).not.toBeInTheDocument();
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
});

function delayPlayback() {
  let finish!: () => void;
  const check = jest.spyOn(opponents, 'checkOpponents').mockReturnValueOnce(
    new Promise((resolve) => {
      finish = () => resolve('service');
    })
  );
  return { check, finish };
}

it.each(['valid', 'invalid', 'cancelled'])(
  'only a chosen file supersedes a pending recording (%s)',
  async (choice) => {
    const { dialog, add } = await openRecordingFiles();
    const { check, finish } = delayPlayback();
    const load = within(dialog).getByRole('button', { name: 'Load' });
    fireEvent.click(load);
    const input = dialog.querySelector<HTMLInputElement>('input[accept=".json"]');
    if (!input) throw new Error('Missing JSON import');
    if (choice === 'valid') {
      await add('Another file', 1);
    } else {
      const file = new File([''], 'broken.json');
      Object.defineProperty(file, 'text', { value: async () => '{' });
      const files = choice === 'cancelled' ? [] : [file];
      await act(async () => {
        fireEvent.change(input, { target: { files } });
      });
    }
    await act(async () => finish());
    if (choice === 'cancelled') {
      expect(screen.getByTestId('board-view')).toBeInTheDocument();
      return;
    }
    expect(dialog).toBeInTheDocument();
    expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    expect(check.mock.calls[0][4]?.aborted).toBe(true);
    expect(within(dialog).getByText('Good opening')).toBeVisible();
    expect(
      within(dialog).getByText(choice === 'valid' ? 'Another file' : 'Invalid JSON file')
    ).toBeVisible();
    await act(async () => {
      fireEvent.click(load);
    });
    expect(screen.getByTestId('board-view')).toBeInTheDocument();
  }
);

it('checks the newly chosen recording without waiting for the old answer', async () => {
  const { dialog, add } = await openRecordingFiles();
  await add('Wrong player', 2);
  const { check, finish } = delayPlayback();
  const [wrong, good] = within(dialog).getAllByRole('button', { name: 'Load' });
  fireEvent.click(good);
  fireEvent.click(good);
  expect(check).toHaveBeenCalledTimes(1);
  await act(async () => {
    fireEvent.click(wrong);
  });
  expect(check).toHaveBeenCalledTimes(2);
  expect(within(dialog).getByRole('alert')).toHaveTextContent(
    /conflicts with the position at action 1/i
  );
  await act(async () => finish());
  expect(dialog).toBeInTheDocument();
  expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
  await act(async () => {
    fireEvent.click(good);
  });
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
});

it.each(['close', 'switch tabs'])(
  'retires an imported recording still being checked on %s',
  async (action) => {
    const { dialog } = await openRecordingFiles();
    let finish!: () => void;
    const check = jest.spyOn(opponents, 'checkOpponents').mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve('service');
      })
    );
    fireEvent.click(within(dialog).getByRole('button', { name: 'Load' }));
    expect(check).toHaveBeenCalledTimes(1);
    if (action === 'close') fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
    else fireEvent.click(within(dialog).getByRole('button', { name: /Learning/ }));
    await act(async () => finish());
    expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    if (action === 'switch tabs') expect(dialog).toBeInTheDocument();
  }
);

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

it.each([
  ['a different player', 'original', 'next'],
  ['sign-out', 'original', null],
  ['sign-in from a guest', null, 'next'],
  ['the initial profile', undefined, 'original'],
] as const)('handles a pending recording across %s', async (_, before, after) => {
  mockViewer = before;
  const { dialog, correctOpening, refresh } = await openArchive();
  correctOpening();
  const fetchNow = global.fetch;
  let release!: () => void;
  const waiting = new Promise<void>((resolve) => {
    release = resolve;
  });
  global.fetch = jest.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
    if (String(url).includes('/games/saved?')) await waiting;
    return fetchNow(url, options);
  });
  fireEvent.click(within(dialog).getByRole('button', { name: 'Load' }));
  expect(within(dialog).getByRole('button', { name: 'Loading...' })).toBeDisabled();
  mockViewer = after;
  await act(async () => refresh());
  await act(async () => release());
  if (before === undefined) {
    expect(screen.getByTestId('board-view')).toBeInTheDocument();
    return;
  }
  expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
  expect(dialog).not.toBeInTheDocument();
  const current = screen.getByRole('dialog', { name: 'Self-Play Game Browser' });
  await act(async () => {
    fireEvent.click(within(current).getByRole('button', { name: 'Load' }));
  });
  expect(screen.getByTestId('board-view')).toBeInTheDocument();
});
