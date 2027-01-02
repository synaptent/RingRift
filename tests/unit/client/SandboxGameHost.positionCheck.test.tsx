import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as picker from '../../../src/client/components/ScenarioPickerModal';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { gameApi, type GameHistoryMove, type GameSummary } from '../../../src/client/services/api';
import { saveCurrentGameState } from '../../../src/client/sandbox/statePersistence';
import { loadCustomScenarios } from '../../../src/client/sandbox/scenarioLoader';
import * as local from '../../../src/client/services/LocalGameStorage';
import { getSquareCell } from './SandboxGameHost.testUtils';

let mockViewer: { id: string } | null = null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockViewer }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn().mockResolvedValue('service'),
}));

const savedFetch = global.fetch;
afterEach(() => {
  mockViewer = null;
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

it.each(['immediate', 'delayed', 'guided', 'move away', 'automatic'])(
  'keeps keyboard control when setup opens the playable board (%s)',
  async (path) => {
    const user = userEvent.setup();
    global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
    jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
    const check = jest.mocked(checkOpponents).mockClear();
    const delayed = path === 'delayed' || path === 'move away';
    let accept!: () => void;
    if (delayed) {
      check.mockReturnValueOnce(
        new Promise((resolve) => {
          accept = () => resolve('local_heuristic');
        })
      );
    }
    const automatic = path === 'automatic';
    render(
      <MemoryRouter initialEntries={[automatic ? '/sandbox?preset=sq8-2h' : '/sandbox']}>
        <button type="button">Outside setup</button>
        <SandboxProvider>
          <SandboxGameHost />
        </SandboxProvider>
      </MemoryRouter>
    );

    const outside = screen.getByRole('button', { name: 'Outside setup' });
    if (!automatic) {
      expect(screen.getByRole('heading', { level: 1, name: 'Start a game' })).not.toHaveFocus();
      const start = screen.getByRole('button', {
        name: path === 'guided' ? 'Start the guided game' : 'Start game',
      });
      start.focus();
      await user.keyboard('{Enter}');
      if (delayed) {
        expect(screen.getByRole('button', { name: 'Cancel check' })).toHaveFocus();
        if (path === 'move away') outside.focus();
        await act(async () => accept());
      }
      // The guided opponent plays on this device, so there is no level to check.
      expect(check).toHaveBeenCalledTimes(path === 'guided' ? 0 : 1);
    }
    const board = await screen.findByTestId('board-view');
    if (automatic) {
      expect(board).not.toHaveFocus();
    } else if (path === 'move away') {
      expect(outside).toHaveFocus();
    } else {
      expect(board).toHaveFocus();
      expect(fireEvent.keyDown(board, { key: 'Enter', repeat: true })).toBe(false);
      await user.keyboard('{Home}');
      expect(board).not.toHaveFocus();
      expect(board).toContainElement(document.activeElement as HTMLElement);
    }
  }
);

async function pendingLoad() {
  const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  let sandbox!: ReturnType<typeof useSandbox>;
  function Board() {
    sandbox = useSandbox();
    return <SandboxGameHost />;
  }
  render(
    <MemoryRouter initialEntries={['/sandbox?preset=sq8-2h']}>
      <SandboxProvider>
        <Board />
      </SandboxProvider>
    </MemoryRouter>
  );
  await screen.findByTestId('board-view');
  const engine = () => {
    if (!sandbox.sandboxEngine) throw new Error('No sandbox');
    return sandbox.sandboxEngine;
  };
  const place = getSquareCell(3, 4);
  await act(async () => {
    fireEvent.click(place);
  });
  expect(engine().getGameState().currentPhase).toBe('movement');
  const original = engine();
  const card = {
    id: 'ordinary',
    name: 'Ordinary position',
    description: '',
    category: 'custom',
    boardType: 'square8',
    playerCount: 2,
    createdAt: '2026-01-01T00:00:00Z',
    source: 'custom',
    state: original.getSerializedState(),
  } as const;
  const check = jest.mocked(checkOpponents).mockClear();
  const load = async (teaching = false) => {
    let finish!: () => void;
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve('local_heuristic');
      })
    );
    await act(async () => {
      modal.mock.calls.at(-1)?.[0].onSelectScenario({
        ...card,
        tags: [],
        ...(teaching ? { onboarding: true, rulesConcept: 'capture_basic' } : {}),
      });
    });
    const call = check.mock.calls.at(-1);
    if (!call?.[4]) throw new Error('Expected an opponent check with cancellation');
    expect(call[2].length).toBeGreaterThan(0);
    return { signal: call[4], finish: () => act(async () => finish()) };
  };
  return { original, engine, load, ...(await load()) };
}

it.each(['Play again', 'See the result'])(
  'requires a fresh Space after tabbing to %s on the finished board',
  async (action) => {
    jest.useFakeTimers();
    try {
      const pending = await pendingLoad();
      fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
      await pending.finish();
      jest.setSystemTime(Date.now() + 60 * 60_000);
      await act(async () => jest.advanceTimersByTimeAsync(2000));
      const result = await screen.findByTestId('victory-modal', {}, { timeout: 5000 });
      fireEvent.click(within(result).getByRole('button', { name: 'See the board' }));
    } finally {
      jest.useRealTimers();
    }

    const user = userEvent.setup();
    const reverse = action === 'See the result';
    const target = screen.getByRole('button', { name: action });
    screen.getByRole('button', { name: reverse ? 'Play again' : 'See the result' }).focus();
    await user.keyboard('[Space>]');
    await user.tab({ shift: reverse });
    expect(target).toHaveFocus();
    expect(fireEvent.keyDown(target, { key: ' ', repeat: true })).toBe(false);
    await user.keyboard('[/Space]');
    expect(target).toHaveFocus();
    expect(screen.queryByTestId('victory-modal')).toBeNull();
    expect(fireEvent.keyDown(target, { key: 'Enter', repeat: true })).toBe(false);
    if (reverse) {
      await user.keyboard('[Space]');
      expect(screen.getByTestId('victory-modal')).toBeVisible();
    }
  }
);

it('keeps the keyboard on the new board after Play again from the final position', async () => {
  const user = userEvent.setup();
  jest.useFakeTimers();
  try {
    const pending = await pendingLoad();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
    await pending.finish();
    jest.setSystemTime(Date.now() + 60 * 60_000);
    await act(async () => jest.advanceTimersByTimeAsync(2000));
    const result = await screen.findByTestId('victory-modal', {}, { timeout: 5000 });
    fireEvent.click(within(result).getByRole('button', { name: 'See the board' }));
  } finally {
    jest.useRealTimers();
  }

  const again = screen.getByRole('button', { name: 'Play again' });
  again.focus();
  await user.keyboard('[Enter]');
  const board = screen.getByTestId('board-view');
  expect(again).not.toBeInTheDocument();
  expect(board).toHaveFocus();
  await user.keyboard('{ArrowRight}');
  expect(within(board).getByRole('grid')).toContainElement(document.activeElement as HTMLElement);
});

async function setupReturn(path: string) {
  jest.useFakeTimers();
  let pending: Awaited<ReturnType<typeof pendingLoad>>;
  try {
    pending = await pendingLoad();
    if (path !== 'checking') {
      fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
      await pending.finish();
    }
    if (path === 'result') {
      jest.setSystemTime(Date.now() + 60 * 60 * 1000);
      await act(async () => jest.advanceTimersByTimeAsync(2000));
      await screen.findByTestId('victory-modal', {}, { timeout: 5000 });
    }
  } finally {
    jest.useRealTimers();
  }
  const change = screen.getByRole('button', {
    name: path === 'result' ? 'Change the game' : /^Change setup$/i,
  });
  return { pending, change };
}

it.each(['board', 'result'])(
  'keeps the opponent when a repeat tap from the %s lands on another seat option',
  async (path) => {
    jest.spyOn(local, 'storeGameLocally').mockResolvedValue({ success: true, id: 'saved' });
    const { change } = await setupReturn(path);

    function tap(target: Element, time: number) {
      for (const type of ['pointerdown', 'click']) {
        const event = new MouseEvent(type, {
          bubbles: true,
          cancelable: true,
          detail: 1,
          clientX: 206,
          clientY: 690,
        });
        Object.defineProperty(event, 'timeStamp', { value: time });
        fireEvent(target, event);
      }
    }

    await act(async () => tap(change, 1000));
    const watch = screen.getByText('Two computers');
    const choice = screen.getByLabelText(/^Two computers/);
    expect(choice).not.toBeChecked();
    tap(watch, 1070);
    tap(watch, 1180);
    expect(choice).not.toBeChecked();
    await act(async () => tap(watch, 1350));
    expect(choice).toBeChecked();
  }
);

it.each(['board', 'checking', 'result'])(
  'returns the keyboard to setup when the %s control disappears',
  async (path) => {
    const { pending, change } = await setupReturn(path);
    const user = userEvent.setup();
    change.focus();
    await user.keyboard('{Enter}');
    const title = await screen.findByRole('heading', { level: 1, name: /start a game/i });
    expect(title).toHaveFocus();
    if (path === 'checking') {
      expect(pending.signal.aborted).toBe(true);
      await pending.finish();
      expect(title).toHaveFocus();
    }
    await user.keyboard('{Enter}');
    expect(screen.queryByTestId('board-view')).not.toBeInTheDocument();
    await user.tab();
    expect(title).not.toHaveFocus();
    expect(title.closest('fieldset')).toContainElement(document.activeElement as HTMLElement);
    const start = screen.getByRole('button', { name: 'Start game' });
    start.focus();
    await user.keyboard('{Enter}');
    const board = await screen.findByTestId('board-view');
    expect(board).toHaveFocus();
    await user.keyboard('{Home}');
    expect(board).toContainElement(document.activeElement as HTMLElement);
  }
);

it('ends a loaded game at its own deadline between the previous board’s clock ticks', async () => {
  jest.useFakeTimers();
  try {
    const pending = await pendingLoad();
    await act(() => jest.advanceTimersByTimeAsync(137));
    await pending.finish();
    const loaded = pending.engine();
    expect(loaded).not.toBe(pending.original);
    expect(loaded.getGameState()).toMatchObject({ currentPlayer: 1, gameStatus: 'active' });
    expect(loaded.getGameState().players[0].type).toBe('human');
    expect(screen.getByTestId('player-clock-1')).toHaveTextContent('15:00');
    act(() => jest.advanceTimersByTime(15 * 60_000 - 1));
    expect(loaded.getVictoryResult()).toBeNull();
    await act(() => jest.advanceTimersByTimeAsync(1));
    expect(loaded.getVictoryResult()).toMatchObject({ winner: 2, reason: 'timeout' });
    expect(pending.original.getVictoryResult()).toBeNull();
  } finally {
    jest.useRealTimers();
  }
});

it('keeps a move played while a position is checking opponents', async () => {
  const game = await pendingLoad();
  await act(async () => {
    fireEvent.click(getSquareCell(3, 2));
  });
  expect(game.original.getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
  await game.finish();
  expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
  expect(game.engine()).toBe(game.original);
  expect(game.signal.aborted).toBe(true);
});

it('cancels on a changed placement even though the move number stays the same', async () => {
  const game = await pendingLoad();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: '3', pressed: false }));
  });
  const moves = game.engine().getGameState().moveHistory;
  expect(moves).toHaveLength(1);
  expect(moves[0].placementCount).toBe(3);
  expect(game.signal.aborted).toBe(true);
  const newer = await game.load();
  await game.finish();
  expect(game.engine()).toBe(game.original);
  expect(newer.signal.aborted).toBe(false);
  await newer.finish();
  expect(game.engine()).not.toBe(game.original);
  expect(game.engine().getGameState().board.stacks.get('3,4')?.rings).toEqual([1]);
});

it('keeps checking when a click made no move', async () => {
  const game = await pendingLoad();
  await act(async () => {
    fireEvent.click(getSquareCell(1, 1));
  });
  expect(game.signal.aborted).toBe(false);
  await game.finish();
  expect(game.engine()).not.toBe(game.original);
  expect(game.engine().getGameState().players[1].type).toBe('ai');
});

async function showHistory() {
  const tools = screen.getByTestId('sandbox-advanced-sidebar-panels');
  if (!tools.hasAttribute('open')) fireEvent.click(within(tools).getByText('More'));
  return screen.findByLabelText('Move scrubber');
}

it('keeps a newer history selection when an old load finishes', async () => {
  const game = await pendingLoad();
  const slider = await showHistory();
  expect(slider).toHaveValue('1');
  expect(game.signal.aborted).toBe(false);
  fireEvent.change(slider, { target: { value: '0' } });
  expect(slider).toHaveValue('0');
  await game.finish();
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
  expect(game.signal.aborted).toBe(true);
  expect(game.engine()).toBe(game.original);

  // A deliberate new selection from history still loads normally.
  const next = await game.load();
  expect(next.signal.aborted).toBe(false);
  await next.finish();
  expect(game.engine()).not.toBe(game.original);
  expect(game.engine().getGameState().players[1].type).toBe('ai');
});

async function recordingReady(moves: GameHistoryMove[] = []) {
  mockViewer = { id: 'first' };
  const game: GameSummary = {
    id: 'previous',
    boardType: 'hex8',
    status: 'completed',
    maxPlayers: 2,
    playerCount: 2,
    moveCount: moves.length,
    createdAt: '2026-01-01T00:00:00Z',
  };
  jest.spyOn(gameApi, 'getUserGames').mockResolvedValue({
    games: [game],
    pagination: { total: 1, offset: 0, limit: 100, hasMore: false },
  });
  jest.spyOn(gameApi, 'getGameDetails').mockResolvedValue({
    ...game,
    isRated: false,
    allowSpectators: false,
    updatedAt: game.createdAt,
    players: [{ id: 'first', username: 'First', rating: 1200 }],
  });
  const data = { gameId: game.id, totalMoves: moves.length, moves };
  let deliver!: () => void;
  let fail!: () => void;
  const read = jest
    .spyOn(gameApi, 'getGameHistory')
    .mockReturnValueOnce(
      new Promise((resolve, reject) => {
        deliver = () => resolve(data);
        fail = () => reject(new Error('Outdated recording'));
      })
    )
    .mockResolvedValue(data);
  const pending = await pendingLoad();
  const slider = await showHistory();
  fireEvent.click(await screen.findByText('Game Replay'));
  const select = async () => {
    const row = await screen.findByText(game.id);
    await act(async () => {
      fireEvent.click(row);
    });
  };
  const board = () => screen.getByTestId('board-view');
  return { pending, slider, select, board, read, deliver, fail };
}

it.each(['history', 'recording', 'new position', 'guided position'])(
  'retires the live lesson when switching to %s',
  async (destination) => {
    const { pending, slider, select, deliver, board } = await recordingReady();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
    await pending.finish();
    const open = () => fireEvent.click(screen.getByTestId('turn-guide-help'));
    const title = () => {
      const card = screen.queryByRole('dialog');
      return card && within(card).getByRole('heading', { level: 2 });
    };
    open();
    expect(title()).toBeVisible();

    if (destination === 'new position' || destination === 'guided position') {
      const previous = title()?.textContent;
      const guided = destination === 'guided position';
      const next = await pending.load(guided);
      expect(title()).toBeVisible();
      await next.finish();
      expect(pending.engine()).not.toBe(pending.original);
      if (guided) {
        expect(title()).toBeVisible();
        expect(title()?.textContent).not.toBe(previous);
      } else expect(title()).toBeNull();
      return;
    }
    if (destination === 'recording') {
      await select();
      expect(title()).toBeVisible();
      await act(async () => deliver());
      expect(board()).toHaveAccessibleName(/^Hex 8/);
    } else {
      fireEvent.change(slider, { target: { value: '0' } });
      expect(slider).toHaveValue('0');
    }
    expect(title()).toBeNull();
    fireEvent.click(within(screen.getByTestId('turn-guide')).getByText('Back to the game'));
    expect(pending.engine()).toBe(pending.original);
    expect(pending.original.getGameState().currentPhase).toBe('movement');
    expect(title()).toBeNull();
    open();
    expect(title()).toBeVisible();
  }
);

it.each(['Escape', 'Enter', 'board', 'pointer', 'automatic', 'controls'])(
  'handles keyboard focus for a practice lesson (%s)',
  async (path) => {
    const user = userEvent.setup();
    const pending = await pendingLoad();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
    await pending.finish();
    const button = screen.getByTestId('turn-guide-help');
    const close = () => within(screen.getByRole('dialog')).getByRole('button', { name: 'Close' });
    if (path === 'automatic') {
      const next = await pending.load(true);
      await next.finish();
      expect(close()).not.toHaveFocus();
      return;
    }
    if (path === 'pointer') {
      await user.click(button);
      expect(close()).not.toHaveFocus();
      expect(button).toHaveFocus();
      return;
    }

    button.focus();
    await user.keyboard('{Enter}');
    const dismiss = close();
    expect(dismiss).toHaveFocus();
    expect(fireEvent.keyDown(dismiss, { key: 'Enter', repeat: true })).toBe(false);
    expect(dismiss).toBeVisible();
    if (path === 'controls') {
      await user.keyboard('?');
      const controls = await screen.findByTestId('board-controls-close-button');
      expect(controls).toHaveFocus();
      fireEvent.keyDown(controls, { key: 'Escape', isComposing: true });
      expect(controls).toHaveFocus();
      expect(dismiss).toBeInTheDocument();
      await user.keyboard('{Escape}');
      expect(controls).not.toBeInTheDocument();
      expect(dismiss).toHaveFocus();
    }
    const board = screen.getByTestId('board-view');
    if (path === 'board') board.focus();
    await user.keyboard(path === 'Enter' ? '{Enter}' : '{Escape}');
    expect(dismiss).not.toBeInTheDocument();
    expect(path === 'board' ? board : button).toHaveFocus();
    if (path === 'Enter')
      expect(fireEvent.keyDown(button, { key: 'Enter', repeat: true })).toBe(false);
    expect(pending.engine()).toBe(pending.original);
    expect(pending.original.getGameState().moveHistory).toHaveLength(1);
  }
);

it.each(['rewind', 'seek again', 'return to live', 'late error'])(
  'keeps local history ahead of a pending recording (%s)',
  async (action) => {
    const { pending, slider, select, board, read, deliver, fail } = await recordingReady();
    const exit = action === 'return to live';
    const seek = (value: string) => {
      fireEvent.change(slider, { target: { value } });
    };
    if (action === 'seek again') {
      await act(async () => {
        fireEvent.click(getSquareCell(3, 2));
      });
      expect(Number(slider.getAttribute('max'))).toBeGreaterThan(1);
      seek('1');
      expect(slider).toHaveValue('1');
    }
    if (exit) seek('0');
    await select();
    await pending.finish();
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    if (exit)
      fireEvent.click(
        within(screen.getByTestId('sandbox-advanced-sidebar-panels')).getByText('Back to the game')
      );
    else seek('0');
    await act(async () => (action === 'late error' ? fail() : deliver()));
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(screen.getByLabelText('Move scrubber')).toHaveValue(exit ? '1' : '0');
    expect(read.mock.calls[0][1]?.aborted).toBe(true);
    expect(screen.queryByText(/Outdated recording/)).not.toBeInTheDocument();
    expect(pending.engine()).toBe(pending.original);
    await select();
    expect(board()).toHaveAccessibleName(/^Hex 8/);
  }
);

it('pauses local history when the player chooses a recording', async () => {
  const { pending, select, board, deliver } = await recordingReady();
  fireEvent.click(screen.getByLabelText('Play'));
  expect(screen.getByLabelText('Pause')).toBeEnabled();
  await select();
  expect(screen.getByLabelText('Play')).toBeEnabled();
  await pending.finish();
  await act(async () => deliver());
  expect(board()).toHaveAccessibleName(/^Hex 8/);
});

it.each(['recording first', 'old check first', 'new load'])(
  'honours the latest request while opening a recording (%s)',
  async (order) => {
    const { pending, select, board, deliver } = await recordingReady();
    await select();
    if (order === 'old check first') await pending.finish();
    const newer = order === 'new load' ? await pending.load() : null;
    await act(async () => deliver());
    expect(board()).toHaveAccessibleName(/^Hex 8/);
    if (order !== 'old check first') await pending.finish();
    expect(board()).toHaveAccessibleName(/^Hex 8/);
    expect(pending.signal.aborted).toBe(true);
    if (newer) {
      expect(newer.signal.aborted).toBe(false);
      await newer.finish();
      expect(board()).toHaveAccessibleName(/^8x8/);
      expect(pending.engine()).not.toBe(pending.original);
      expect(pending.engine().getGameState().players[1].type).toBe('ai');
      return;
    }
    fireEvent.click(screen.getByRole('button', { name: 'Exit Replay' }));
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(pending.engine()).toBe(pending.original);
    expect(pending.engine().getGameState().currentPhase).toBe('movement');
  }
);

async function loadFromHistory() {
  const pending = await pendingLoad();
  await act(async () => {
    fireEvent.click(getSquareCell(3, 2));
  });
  await pending.finish();
  expect(pending.signal.aborted).toBe(true);
  const slider = await showHistory();
  const last = pending.engine().getGameState().moveHistory.length;
  expect(last).toBeGreaterThan(1);
  fireEvent.change(slider, { target: { value: '1' } });
  expect(slider).toHaveValue('1');
  const next = await pending.load();
  expect(next.signal.aborted).toBe(false);
  return { pending, next, slider, last };
}

it.each(['scrub', 'step back', 'timeline return', 'guide return'])(
  'keeps a later decision during a load from history (%s)',
  async (action) => {
    const { pending, next, slider, last } = await loadFromHistory();
    const returning = action.endsWith('return');
    if (action === 'scrub') fireEvent.change(slider, { target: { value: '0' } });
    else if (action === 'step back') fireEvent.click(screen.getByLabelText('Step back'));
    else if (action === 'guide return') {
      const back = within(screen.getByTestId('turn-guide')).getByText('Back to the game');
      back.focus();
      fireEvent.click(back);
      expect(screen.getByTestId('board-view')).toHaveFocus();
    } else {
      const tools = within(screen.getByTestId('sandbox-advanced-sidebar-panels'));
      fireEvent.click(tools.getByText('Back to the game'));
    }
    const chosen = returning ? String(last) : '0';
    expect(slider).toHaveValue(chosen);
    await next.finish();
    expect(screen.getByLabelText('Move scrubber')).toHaveValue(chosen);
    expect(next.signal.aborted).toBe(true);
    expect(pending.engine()).toBe(pending.original);
  }
);

it('resuming playback supersedes a pending load from history before the first tick', async () => {
  const { pending, next, slider } = await loadFromHistory();
  fireEvent.click(screen.getByLabelText('Play'));
  expect(slider).toHaveValue('1');
  expect(next.signal.aborted).toBe(true);
  await next.finish();
  expect(pending.engine()).toBe(pending.original);
  expect(screen.getByLabelText('Pause')).toBeEnabled();
});

it('an automatic return to live play leaves a newer load from history alone', async () => {
  const pending = await pendingLoad();
  const slider = await showHistory();
  fireEvent.change(slider, { target: { value: '0' } });
  await pending.finish();
  expect(pending.signal.aborted).toBe(true);
  jest.useFakeTimers();
  try {
    fireEvent.click(screen.getByLabelText('Play'));
    const next = await pending.load();
    expect(next.signal.aborted).toBe(false);
    await act(async () => {
      jest.advanceTimersByTime(1100);
    });
    expect(slider).toHaveValue('1');
    expect(next.signal.aborted).toBe(false);
    await next.finish();
    expect(pending.engine()).not.toBe(pending.original);
  } finally {
    jest.useRealTimers();
  }
});

async function openRecording() {
  const { pending, select, deliver, board } = await recordingReady([
    {
      moveNumber: 1,
      playerId: 'first',
      playerName: 'First',
      moveType: 'place_ring',
      moveData: { type: 'place_ring', player: 1, to: { x: 0, y: 0, z: 0 }, placementCount: 1 },
      timestamp: '2026-01-01T00:00:00Z',
    },
  ]);
  await select();
  await pending.finish();
  expect(pending.signal.aborted).toBe(true);
  await act(async () => deliver());
  expect(board()).toHaveAccessibleName(/^Hex 8/);
  const slider = screen.getByLabelText('Playback position');
  expect(slider).toHaveValue('1');
  return { pending, board, slider };
}

describe.each(['history', 'recording', 'recording over history'])('timeout during %s', (mode) => {
  const actions = ['See the board', 'Keep reviewing', 'Escape'];
  it.each(actions)('respects the chosen view after %s', async (action) => {
    jest.useFakeTimers();
    try {
      const { pending, slider, select, deliver, board } = await recordingReady();
      if (mode !== 'recording') fireEvent.change(slider, { target: { value: '0' } });
      if (mode !== 'history') {
        await select();
        await act(async () => deliver());
        expect(board()).toHaveAccessibleName(/^Hex 8/);
      }
      await pending.finish();
      expect(screen.getByRole('timer', { name: 'Time left in the live game' })).toBeVisible();
      jest.setSystemTime(Date.now() + 60 * 60_000);
      await act(async () => jest.advanceTimersByTimeAsync(2000));
      const result = await screen.findByTestId('victory-modal', {}, { timeout: 5000 });
      expect(pending.original.getVictoryResult()).toMatchObject({ winner: 2, reason: 'timeout' });
      if (action === 'Escape') fireEvent.keyDown(document, { key: 'Escape' });
      else if (action === 'Keep reviewing')
        fireEvent.click(within(result).getByRole('button', { name: action }));
      else {
        const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
        within(result).getByRole('button', { name: 'See the board' }).focus();
        await user.keyboard('{Enter}');
      }
      expect(result).not.toBeInTheDocument();
      expect(pending.engine()).toBe(pending.original);
      expect(pending.original.getGameState().moveHistory).toHaveLength(1);
      if (action !== 'See the board') {
        if (mode === 'history') expect(await showHistory()).toHaveValue('0');
        else expect(board()).toHaveAccessibleName(/^Hex 8/);
        return;
      }
      expect(board()).toHaveAccessibleName(/^8x8/);
      expect(getSquareCell(3, 4)).toHaveAccessibleName(/Stack height 1, cap 1, player 1/);
      expect(document.body).not.toHaveFocus();
      expect(await showHistory()).toHaveValue('1');
      expect(screen.queryByText('Exit Replay')).toBeNull();
      const reopen = screen.getByRole('button', { name: 'See the result' });
      fireEvent.click(reopen);
      expect(screen.getByTestId('victory-modal')).toBeVisible();
    } finally {
      jest.useRealTimers();
    }
  });
});

it.each(['history', 'history with tools closed', 'recording', 'recording over history'])(
  'takes one fresh Escape from a focused board cell in %s',
  async (mode) => {
    const user = userEvent.setup();
    const { pending, slider, select, deliver, board } = await recordingReady();
    const recorded = mode.startsWith('recording');
    if (mode !== 'recording') fireEvent.change(slider, { target: { value: '0' } });
    if (recorded) {
      await select();
      await act(async () => deliver());
      expect(board()).toHaveAccessibleName(/^Hex 8/);
    }
    await pending.finish();
    if (mode === 'history with tools closed') {
      const tools = screen.getByTestId('sandbox-advanced-sidebar-panels');
      tools.removeAttribute('open');
      fireEvent(tools, new Event('toggle'));
    }
    board().focus();
    await user.keyboard('{Home}');
    const cells = within(board()).getByRole('grid');
    expect(cells).toContainElement(document.activeElement as HTMLElement);
    const first = document.activeElement;
    await user.keyboard('{ArrowRight}');
    expect(document.activeElement).not.toBe(first);
    const cell = document.activeElement as HTMLElement;
    expect(cells).toContainElement(cell);
    if (mode === 'recording') {
      fireEvent.keyDown(cell, { key: '?' });
      expect(screen.getByTestId('board-controls-overlay')).toBeVisible();
      await user.keyboard('{Escape}');
      expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
      expect(cell).toHaveFocus();
    }
    fireEvent.keyDown(cell, { key: 'Escape', altKey: true });
    fireEvent.keyDown(cell, { key: 'Escape', isComposing: true });
    fireEvent.keyDown(cell, { key: 'Escape', repeat: true });
    expect(screen.getByRole('timer', { name: 'Time left in the live game' })).toBeVisible();
    if (recorded) expect(board()).toHaveAccessibleName(/^Hex 8/);
    const newer = await pending.load();
    expect(newer.signal.aborted).toBe(false);
    cell.focus();
    await user.keyboard('{Escape}');
    expect(newer.signal.aborted).toBe(true);
    await newer.finish();
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(board()).toContainElement(document.activeElement as HTMLElement);
    if (mode === 'recording over history') {
      expect(await showHistory()).toHaveValue('0');
      fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'Escape', repeat: true });
      expect(await showHistory()).toHaveValue('0');
      await user.keyboard('{Escape}');
    }
    expect(await showHistory()).toHaveValue('1');
    expect(pending.engine()).toBe(pending.original);
    expect(pending.original.getGameState().moveHistory).toHaveLength(1);
  }
);

it.each(['live', 'rewound', 'tools closed'])(
  'returns straight to play from a recording (%s)',
  async (path) => {
    const user = userEvent.setup();
    const { pending, slider, select, deliver, board } = await recordingReady();
    if (path !== 'live') fireEvent.change(slider, { target: { value: '0' } });
    await select();
    await pending.finish();
    await act(async () => deliver());
    expect(board()).toHaveAccessibleName(/^Hex 8/);
    if (path === 'tools closed') {
      const tools = screen.getByTestId('sandbox-advanced-sidebar-panels');
      tools.removeAttribute('open');
      fireEvent(tools, new Event('toggle'));
    }
    expect(screen.getByRole('timer', { name: 'Time left in the live game' })).toBeVisible();
    const back = screen.getByRole('button', { name: 'Back to the game' });
    back.focus();
    await user.keyboard(path === 'rewound' ? ' ' : '{Enter}');
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(board()).toHaveFocus();
    expect(screen.queryByLabelText('Playback position')).toBeNull();
    expect(screen.queryByRole('timer', { name: 'Time left in the live game' })).toBeNull();
    expect(pending.engine()).toBe(pending.original);
    expect(pending.engine().getGameState().moveHistory).toHaveLength(1);
    expect(await showHistory()).toHaveValue('1');
  }
);

it('keeps the earlier history frame when only the recording is closed', async () => {
  const { pending, slider, select, deliver, board } = await recordingReady();
  fireEvent.change(slider, { target: { value: '0' } });
  await pending.finish();
  await select();
  await act(async () => deliver());
  expect(board()).toHaveAccessibleName(/^Hex 8/);
  fireEvent.click(screen.getByRole('button', { name: 'Exit Replay' }));
  expect(board()).toHaveAccessibleName(/^8x8/);
  expect(await showHistory()).toHaveValue('0');
});

it.each(['Back to the game', 'Exit Replay', 'Escape', 'Step backward', 'scrub', 'Play', 'Pause'])(
  'keeps a newer recording choice during a position check (%s)',
  async (action) => {
    const { pending, board, slider } = await openRecording();
    jest.useFakeTimers();
    try {
      if (action === 'Pause' || action === 'Back to the game') {
        fireEvent.click(screen.getByLabelText('Play'));
      }
      const next = await pending.load();
      expect(next.signal.aborted).toBe(false);
      if (action === 'Escape') fireEvent.keyDown(window, { key: 'Escape' });
      else if (action === 'scrub') fireEvent.change(slider, { target: { value: '0' } });
      else fireEvent.click(screen.getByRole('button', { name: action }));
      const exit = action === 'Back to the game' || action === 'Exit Replay' || action === 'Escape';
      if (exit) expect(board()).toHaveAccessibleName(/^8x8/);
      else expect(slider).toHaveValue('0');
      await next.finish();
      expect(pending.engine().getGameState().players[1].type).toBe('human');
      expect(pending.engine()).toBe(pending.original);
      expect(next.signal.aborted).toBe(true);
      expect(board()).toHaveAccessibleName(exit ? /^8x8/ : /^Hex 8/);
    } finally {
      jest.useRealTimers();
    }
  }
);

it('a recording timer and an unavailable step leave a newer position check alone', async () => {
  const { pending, slider } = await openRecording();
  jest.useFakeTimers();
  try {
    fireEvent.click(screen.getByLabelText('Play'));
    const next = await pending.load();
    expect(slider).toHaveValue('0');
    await act(async () => {
      jest.advanceTimersByTime(1500);
    });
    expect(slider).toHaveValue('1');
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    expect(next.signal.aborted).toBe(false);
    await next.finish();
    expect(pending.engine().getGameState().players[1].type).toBe('ai');
    expect(pending.engine()).not.toBe(pending.original);
  } finally {
    jest.useRealTimers();
  }
});

it.each(['move', 'extra ring', 'no change', 'late error'])(
  'keeps newer play during a recording download (%s)',
  async (action) => {
    const { pending, select, deliver, board, read, fail } = await recordingReady();
    await select();
    await pending.finish();
    expect(pending.signal.aborted).toBe(true);
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    await act(async () => {
      if (action === 'extra ring')
        fireEvent.click(screen.getByRole('button', { name: '3', pressed: false }));
      else if (action === 'no change') fireEvent.click(getSquareCell(1, 1));
      else fireEvent.click(getSquareCell(3, 2));
    });
    if (action === 'extra ring')
      expect(pending.engine().getGameState().moveHistory[0].placementCount).toBe(3);
    else if (action !== 'no change')
      expect(pending.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
    // A rendered move cancels the network read even if the service never answers.
    expect(read.mock.calls[0][1]?.aborted).toBe(action !== 'no change');
    await act(async () => (action === 'late error' ? fail() : deliver()));
    if (action === 'no change') {
      expect(board()).toHaveAccessibleName(/^Hex 8/);
      return;
    }
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(screen.queryByText(/Outdated recording/)).not.toBeInTheDocument();
    expect(read.mock.calls[0][1]?.aborted).toBe(true);
    expect(pending.engine()).toBe(pending.original);
    await select();
    expect(board()).toHaveAccessibleName(/^Hex 8/);
  }
);

it('keeps a move made before the host rerenders during a recording download', async () => {
  const { pending, select, deliver, board, read } = await recordingReady();
  await select();
  await pending.finish();
  await act(async () => {
    await pending.original.handleHumanCellClick({ x: 3, y: 2 });
    expect(pending.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    deliver();
  });
  expect(board()).toHaveAccessibleName(/^8x8/);
  expect(read.mock.calls[0][1]?.aborted).toBe(true);
  expect(pending.engine()).toBe(pending.original);
});

it.each(['history', 'recording'])(
  'Home cancels a load only when it can move the %s timeline',
  async (source) => {
    const opening = source === 'history' ? await loadFromHistory() : await openRecording();
    const { pending, slider } = opening;
    const first = 'next' in opening ? opening.next : await pending.load();
    expect(slider).toHaveValue('1');
    fireEvent.keyDown(window, { key: 'Home' });
    expect(slider).toHaveValue('0');
    expect(first.signal.aborted).toBe(true);
    await first.finish();
    expect(pending.engine()).toBe(pending.original);

    expect(screen.getByLabelText('Jump to start')).toBeDisabled();
    const next = await pending.load();
    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    expect(next.signal.aborted).toBe(false);
    fireEvent.keyDown(window, { key: 'Home' });
    expect(next.signal.aborted).toBe(false);
    await next.finish();
    expect(pending.engine()).not.toBe(pending.original);
    expect(pending.engine().getGameState().players[1].type).toBe('ai');
  }
);

it.each(['answer', 'failure'])(
  'keeps the draft and selected position when an earlier recording returns (%s)',
  async (outcome) => {
    const { pending, select, deliver, fail, board, read } = await recordingReady();
    await select();
    await pending.finish();
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    fireEvent.click(screen.getByRole('button', { name: 'Save this position' }));
    const name = screen.getByPlaceholderText('My saved game');
    fireEvent.change(name, { target: { value: 'Pin on Square8' } });
    const note = screen.getByRole('textbox', { name: /Description/ });
    fireEvent.change(note, { target: { value: 'Extra ring' } });
    await act(async () => (outcome === 'answer' ? deliver() : fail()));
    expect(name).toHaveValue('Pin on Square8');
    expect(note).toHaveValue('Extra ring');
    expect(read.mock.calls[0][1]?.aborted).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(loadCustomScenarios()).toMatchObject([
      { name: 'Pin on Square8', description: 'Extra ring', boardType: 'square8' },
    ]);
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(screen.queryByText(/Outdated recording/)).not.toBeInTheDocument();
    await select();
    expect(board()).toHaveAccessibleName(/^Hex 8/);
  }
);

it('does not reopen Save on a held Enter when focus returns to its button', async () => {
  const user = userEvent.setup();
  const pending = await pendingLoad();
  await showHistory();
  const opener = screen.getByRole('button', { name: 'Save this position' });
  opener.focus();
  await user.keyboard('{Enter}');
  await pending.finish();
  const name = screen.getByPlaceholderText('My saved game');
  expect(name).toHaveFocus();
  await user.type(name, 'One position');
  await user.keyboard('{Enter}');
  expect(loadCustomScenarios()).toHaveLength(1);
  expect(name).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
  expect(fireEvent.keyDown(opener, { key: 'Enter', repeat: true })).toBe(false);
  await user.keyboard('{Enter}');
  expect(screen.getByPlaceholderText('My saved game')).toHaveValue('');
  expect(loadCustomScenarios()).toHaveLength(1);
});

async function openSavedPosition(fromSetup = false) {
  const user = userEvent.setup();
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
  const pending = await pendingLoad();
  await pending.finish();
  jest.mocked(picker.ScenarioPickerModal).mockRestore();
  await showHistory();
  const before = pending.engine();
  saveCurrentGameState(before.getGameState(), { name: 'With a computer' });
  if (fromSetup) {
    fireEvent.click(screen.getByRole('button', { name: /^Change setup$/i }));
    fireEvent.click(screen.getByRole('button', { name: 'More options' }));
  }
  const opener = screen.getByRole('button', {
    name: fromSetup ? 'Browse saved positions' : 'Load a position',
  });
  opener.focus();
  await user.keyboard('{Enter}');
  const dialog = await screen.findByRole('dialog');
  fireEvent.click(within(dialog).getByText(/My Scenarios/));
  within(dialog).getByRole('button', { name: 'Load' }).focus();
  const check = jest.mocked(checkOpponents).mockClear();
  return { user, engine: pending.engine, before, opener, dialog, check };
}

it.each(['immediate', 'delayed', 'move away'])(
  'lets the keyboard play a saved position opened from setup (%s)',
  async (path) => {
    const { user, engine, before, dialog, check } = await openSavedPosition(true);
    let accept!: () => void;
    if (path === 'immediate') check.mockResolvedValueOnce('local_heuristic');
    else {
      check.mockReturnValueOnce(
        new Promise((resolve) => {
          accept = () => resolve('local_heuristic');
        })
      );
    }
    await user.keyboard('{Enter}');
    expect(dialog).not.toBeInTheDocument();
    if (path !== 'immediate') {
      expect(screen.getByRole('button', { name: 'Cancel check' })).toHaveFocus();
      if (path === 'move away') {
        const outside = render(<button type="button">Outside setup</button>).getByText(
          'Outside setup'
        );
        outside.focus();
        await act(async () => accept());
        expect(outside).toHaveFocus();
      } else await act(async () => accept());
    }
    expect(check).toHaveBeenCalledTimes(1);
    expect(engine()).not.toBe(before);
    expect(engine().getGameState().currentPhase).toBe('movement');
    if (path === 'move away') return;
    const board = screen.getByTestId('board-view');
    expect(board).toHaveFocus();
    await user.keyboard('{Home}');
    expect(board).not.toHaveFocus();
    expect(board).toContainElement(document.activeElement as HTMLElement);
  }
);

it.each(['cancel', 'decline', 'move away', 'cancel from setup'])(
  'hands keyboard focus to Cancel check when a saved position needs an opponent (%s)',
  async (action) => {
    const setup = action === 'cancel from setup';
    const cancelCheck = setup || action === 'cancel';
    const { user, engine, before, opener, dialog, check } = await openSavedPosition(setup);
    let reply!: () => void;
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        reply = () => resolve(cancelCheck ? 'service' : null);
      })
    );
    await user.keyboard('{Enter}');
    expect(dialog).not.toBeInTheDocument();
    const cancel = screen.getByRole('button', { name: 'Cancel check' });
    expect(cancel).toHaveFocus();
    expect(fireEvent.keyDown(cancel, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyUp(cancel, { key: ' ' })).toBe(false);
    const destination =
      action === 'move away' ? screen.getByRole('button', { name: /^Change setup$/i }) : opener;
    if (action === 'move away') destination.focus();
    if (cancelCheck) {
      if (setup) expect(opener).toBeDisabled();
      await user.keyboard('[Space]');
      expect(opener).toHaveFocus();
      expect(fireEvent.keyDown(opener, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyUp(opener, { key: ' ' })).toBe(false);
    }
    if (action === 'decline') await user.keyboard('[Space>]');
    await act(async () => reply());
    if (action === 'decline') await user.keyboard('[/Space]');
    expect(destination).toHaveFocus();
    expect(screen.queryByRole('dialog')).toBeNull();
    if (setup) expect(screen.queryByTestId('board-view')).toBeNull();
    else expect(engine()).toBe(before);
    expect(check).toHaveBeenCalledTimes(1);
    expect(check.mock.calls[0][4]?.aborted).toBe(cancelCheck);
  }
);

// Exercise the actual unavailable-service prompt. Only the level read is offline.
function failLevelCheck() {
  jest
    .mocked(checkOpponents)
    .mockImplementationOnce(
      jest.requireActual('../../../src/client/utils/aiOpponent').checkOpponents
    );
  global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
}

it.each(['load', 'setup', 'reset'])(
  'offers the right way back when the opponent is offline during %s',
  async (action) => {
    const setup = action === 'setup';
    const { user, engine, before, opener, check } = await openSavedPosition(setup);
    if (action === 'reset') {
      await user.keyboard('{Escape}');
      screen.getByRole('button', { name: 'Reset' }).focus();
    }
    failLevelCheck();
    await user.keyboard('{Enter}');
    const retry = await screen.findByRole('button', { name: 'Try again' });
    expect(retry).toHaveFocus();
    if (action === 'load') {
      await user.keyboard('{Enter}');
      const second = await screen.findByRole('button', { name: 'Try again' });
      expect(second).not.toBe(retry);
      expect(second).toHaveFocus();
    }
    await user.tab({ shift: true });
    expect(document.activeElement).toHaveAccessibleName(
      setup ? 'Back to setup' : 'Keep current board'
    );
    await user.keyboard(action === 'reset' ? '{Escape}' : '{Enter}');
    expect(screen.queryByText('Try again')).toBeNull();
    expect(check).toHaveBeenCalledTimes(1);
    if (setup) expect(screen.queryByTestId('board-view')).toBeNull();
    else expect(engine()).toBe(before);
    expect(
      action === 'reset' ? screen.getByRole('button', { name: 'Reset' }) : opener
    ).toHaveFocus();
  }
);

it('lets a failed fork stay on the same recording and frame', async () => {
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
  const { pending, board, slider } = await openRecording();
  failLevelCheck();
  const user = userEvent.setup();
  const fork = screen.getByRole('button', { name: 'Fork' });
  await user.click(fork);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  expect(retry).toHaveFocus();
  await user.tab({ shift: true });
  expect(document.activeElement).toHaveAccessibleName('Stay in replay');
  await user.keyboard('{Enter}');
  expect(retry).not.toBeInTheDocument();
  expect(fork).toHaveFocus();
  expect(board()).toHaveAccessibleName(/^Hex 8/);
  expect(slider).toHaveValue('1');
  expect(pending.engine()).toBe(pending.original);
});

it.each(['immediate', 'delayed', 'move away', 'decline'])(
  'keeps play reachable after an offscreen position picker returns (%s)',
  async (path) => {
    const { user, engine, before, opener, check } = await openSavedPosition();
    jest.spyOn(opener, 'getBoundingClientRect').mockReturnValue({
      top: window.innerHeight + 120,
      bottom: window.innerHeight + 164,
    } as DOMRect);
    let finish!: () => void;
    if (path === 'immediate') check.mockResolvedValueOnce('local_heuristic');
    else {
      check.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve(path === 'decline' ? null : 'local_heuristic');
        })
      );
    }

    await user.keyboard('{Enter}');
    if (path !== 'immediate') {
      expect(screen.getByRole('button', { name: 'Cancel check' })).toHaveFocus();
      if (path === 'move away') {
        const other = render(<button type="button">Outside game</button>).getByText('Outside game');
        other.focus();
        await act(async () => finish());
        expect(engine()).not.toBe(before);
        expect(other).toHaveFocus();
        return;
      }
      await act(async () => finish());
    }
    if (path === 'decline') {
      expect(engine()).toBe(before);
      expect(opener).toHaveFocus();
      return;
    }

    const board = screen.getByTestId('board-view');
    expect(engine()).not.toBe(before);
    expect(board).toHaveFocus();
    expect(fireEvent.keyDown(board, { key: 'Enter', repeat: true })).toBe(false);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(check).toHaveBeenCalledTimes(1);
    await user.keyboard('{Home}');
    expect(board).not.toHaveFocus();
    expect(board).toContainElement(document.activeElement as HTMLElement);
  }
);

it('loads once without reopening the picker when the opponent replies immediately', async () => {
  const { user, engine, before, opener, check } = await openSavedPosition();
  await user.keyboard('{Enter}');
  expect(check).toHaveBeenCalledTimes(1);
  expect(engine()).not.toBe(before);
  expect(screen.queryByRole('button', { name: 'Cancel check' })).toBeNull();
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(opener).toHaveFocus();
  expect(fireEvent.keyDown(opener, { key: 'Enter', repeat: true })).toBe(false);
});

it('keeps the picker closed on repeated Enter and lets a new press reopen it', async () => {
  const user = userEvent.setup();
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
  const pending = await pendingLoad();
  await pending.finish();
  jest.mocked(picker.ScenarioPickerModal).mockRestore();
  await showHistory();
  const opener = screen.getByRole('button', { name: 'Load a position' });
  opener.focus();
  await user.keyboard('{Enter}');
  const dialog = await screen.findByRole('dialog');
  const close = within(dialog).getByRole('button', { name: 'Close' });
  close.focus();
  await user.keyboard('{Enter}');
  expect(dialog).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
  expect(fireEvent.keyDown(opener, { key: 'Enter', repeat: true })).toBe(false);
  await user.keyboard('{Enter}');
  expect(await screen.findByRole('dialog')).toBeVisible();
});

it.each(['cancel', 'decline', 'move away', 'seek', 'accept', 'accept elsewhere'])(
  'hands the keyboard to Cancel check when forking a replay (%s)',
  async (action) => {
    const user = userEvent.setup();
    const { pending, slider, board } = await openRecording();
    const fork = screen.getByRole('button', { name: 'Fork' });
    let reply!: () => void;
    const check = jest.mocked(checkOpponents).mockClear();
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        reply = () =>
          resolve(
            action.startsWith('accept') || action === 'cancel' || action === 'seek'
              ? 'local_heuristic'
              : null
          );
      })
    );
    fork.focus();
    await user.keyboard('{Enter}');
    const signal = check.mock.calls[0][4];
    const cancel = screen.getByRole('button', { name: 'Cancel check' });
    expect(cancel).toHaveFocus();
    expect(fireEvent.keyDown(cancel, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyUp(cancel, { key: ' ' })).toBe(false);
    expect(signal?.aborted).toBe(false);
    if (action === 'cancel') {
      await user.keyboard('[Space]');
      expect(fork).toHaveFocus();
      expect(fireEvent.keyDown(fork, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyUp(fork, { key: ' ' })).toBe(false);
    }
    if (action === 'seek' || action === 'move away') slider.focus();
    if (action === 'seek') fireEvent.change(slider, { target: { value: '0' } });
    const change = screen.getByRole('button', { name: /^Change setup$/i });
    if (action === 'accept elsewhere') change.focus();
    if (action === 'decline') await user.keyboard('[Space>]');
    await act(async () => reply());
    if (action === 'decline') await user.keyboard('[/Space]');
    expect(cancel).not.toBeInTheDocument();
    expect(check).toHaveBeenCalledTimes(1);
    expect(signal?.aborted).toBe(action === 'cancel' || action === 'seek');
    if (action.startsWith('accept')) {
      expect(slider).not.toBeInTheDocument();
      expect(action === 'accept' ? board() : change).toHaveFocus();
      expect(pending.engine().getGameState().boardType).toBe('hex8');
      expect(pending.engine().getGameState().currentPhase).toBe('movement');
      return;
    }
    expect(action === 'seek' || action === 'move away' ? slider : fork).toHaveFocus();
    expect(slider).toHaveValue(action === 'seek' ? '0' : '1');
    expect(board()).toHaveAccessibleName(/^Hex 8/);
    expect(pending.engine()).toBe(pending.original);
  }
);

async function checkingFork() {
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
  const recording = await openRecording();
  return { ...recording, ...beginFork() };
}

function beginFork() {
  let answer!: () => void;
  const check = jest.mocked(checkOpponents).mockClear();
  check.mockReturnValueOnce(
    new Promise((resolve) => {
      answer = () => resolve('local_heuristic');
    })
  );
  fireEvent.click(screen.getByRole('button', { name: 'Fork' }));
  const signal = check.mock.calls[0]?.[4];
  if (!signal || signal.aborted) throw new Error('Expected a pending fork');
  return { signal, finish: () => act(async () => answer()) };
}

it('keeps a save draft on the replay frame when an older fork finishes', async () => {
  const { pending, slider, signal, finish } = await checkingFork();
  fireEvent.click(screen.getByRole('button', { name: 'Save this position' }));
  const input = screen.getByPlaceholderText('My saved game');
  fireEvent.change(input, { target: { value: 'Hex replay decision' } });
  await finish();
  expect(input).toHaveValue('Hex replay decision');
  expect(signal.aborted).toBe(true);
  expect(slider).toBeInTheDocument();
  expect(pending.engine()).toBe(pending.original);
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(loadCustomScenarios()).toMatchObject([{ name: 'Hex replay decision', boardType: 'hex8' }]);
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Fork' }));
  });
  expect(slider).not.toBeInTheDocument();
  expect(pending.engine().getGameState().boardType).toBe('hex8');
});

it('starts a new position check while the cancelled fork is still settling', async () => {
  const { pending, signal, finish, board } = await checkingFork();
  fireEvent.click(screen.getByRole('button', { name: 'Load a position' }));
  const next = await pending.load();
  await finish();
  expect(signal.aborted).toBe(true);
  expect(next.signal.aborted).toBe(false);
  expect(pending.engine()).toBe(pending.original);
  expect(board()).toHaveAccessibleName(/^Hex 8/);
  await next.finish();
  expect(board()).toHaveAccessibleName(/^8x8/);
  expect(pending.engine()).not.toBe(pending.original);
});

it('honours Fork over an older position check even if the earlier reply arrives first', async () => {
  const { pending, board, slider } = await openRecording();
  const earlier = await pending.load();
  expect(earlier.signal.aborted).toBe(false);
  const fork = beginFork();
  fireEvent.click(screen.getByRole('button', { name: 'Fork' }));
  expect(checkOpponents).toHaveBeenCalledTimes(1);
  await earlier.finish();
  expect(earlier.signal.aborted).toBe(true);
  expect(fork.signal.aborted).toBe(false);
  expect(board()).toHaveAccessibleName(/^Hex 8/);
  expect(pending.engine()).toBe(pending.original);
  await fork.finish();
  expect(slider).not.toBeInTheDocument();
  expect(pending.engine().getGameState().boardType).toBe('hex8');
  expect(pending.engine().getGameState().currentPhase).toBe('movement');
});

it.each(['answer after closing', 'error while browsing'])(
  'keeps an earlier recording from taking over the position picker (%s)',
  async (outcome) => {
    localStorage.setItem('ringrift_sandbox_mode', 'debug');
    const { pending, select, deliver, fail, board, read } = await recordingReady();
    await select();
    await pending.finish();
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    jest.mocked(picker.ScenarioPickerModal).mockRestore();
    const opener = screen.getByRole('button', { name: 'Load a position' });
    opener.focus();
    fireEvent.click(opener);
    const dialog = await screen.findByRole('dialog');
    const search = within(dialog).getByPlaceholderText('Search scenarios...');
    fireEvent.change(search, { target: { value: 'hex puzzle' } });
    if (outcome === 'error while browsing') {
      await act(async () => fail());
      expect(search).toHaveValue('hex puzzle');
      expect(search).toHaveFocus();
    }
    fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
    if (outcome === 'answer after closing') await act(async () => deliver());
    expect(board()).toHaveAccessibleName(/^8x8/);
    expect(screen.queryByText(/Outdated recording/)).not.toBeInTheDocument();
    expect(opener).toHaveFocus();
    expect(read.mock.calls[0][1]?.aborted).toBe(true);
    await select();
    expect(board()).toHaveAccessibleName(/^Hex 8/);
  }
);

it('keeps the timed-out board when a recording arrives before the result renders', async () => {
  const { pending, select, deliver, board, read } = await recordingReady();
  await select();
  await pending.finish();
  const engine = pending.original;
  const moves = engine.getGameState().moveHistory.length;
  await act(async () => {
    expect(engine.forfeitOnTime(1)).toBe(true);
    expect(engine.getGameState().moveHistory).toHaveLength(moves);
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    deliver();
  });
  expect(board()).toHaveAccessibleName(/^8x8/);
  expect(read.mock.calls[0][1]?.aborted).toBe(true);
  expect(engine.getVictoryResult()).toMatchObject({ winner: 2, reason: 'timeout' });
});

it('cancels a recording download as soon as the live clock expires', async () => {
  jest.useFakeTimers();
  try {
    const { pending, select, fail, read } = await recordingReady();
    await select();
    await pending.finish();
    expect(read.mock.calls[0][1]?.aborted).toBe(false);
    // Jump the wall clock, keeping the replay request inside its own deadline.
    jest.setSystemTime(Date.now() + 60 * 60 * 1000);
    await act(async () => jest.advanceTimersByTimeAsync(1001));
    expect(pending.original.getVictoryResult()).toMatchObject({ winner: 2, reason: 'timeout' });
    expect(read.mock.calls[0][1]?.aborted).toBe(true);
    await act(async () => fail());
    expect(screen.queryByText(/Outdated recording/)).not.toBeInTheDocument();
    expect(await screen.findByTestId('victory-modal', {}, { timeout: 5000 })).toBeVisible();
  } finally {
    jest.useRealTimers();
  }
});

it.each(['Play', 'Space'])(
  'keeps playback after %s while an older fork is checking the opening',
  async (control) => {
    const { pending, slider, board } = await openRecording();
    fireEvent.click(screen.getByLabelText('Jump to start'));
    expect(slider).toHaveValue('0');
    jest.useFakeTimers();
    try {
      const fork = beginFork();
      fireEvent.keyDown(window, { key: 'Home' });
      expect(fork.signal.aborted).toBe(false);
      if (control === 'Play') fireEvent.click(screen.getByLabelText('Play'));
      else fireEvent.keyDown(window, { key: ' ' });
      expect(screen.getByLabelText('Pause')).toBeEnabled();
      expect(slider).toHaveValue('0');
      // The old answer beats the first playback tick.
      await fork.finish();
      expect(pending.engine() === pending.original).toBe(true);
      expect(fork.signal.aborted).toBe(true);
      expect(board()).toHaveAccessibleName(/^Hex 8/);
      await act(async () => jest.advanceTimersByTimeAsync(1500));
      expect(slider).toHaveValue('1');
      const newer = beginFork();
      await newer.finish();
      expect(pending.engine().getGameState().currentPhase).toBe('movement');
      expect(slider).not.toBeInTheDocument();
    } finally {
      jest.useRealTimers();
    }
  }
);

it.each(['history', 'recording', 'live'])(
  'keeps the %s draft through a timeout and composition Escape',
  async (mode) => {
    jest.useFakeTimers();
    try {
      const pending = mode === 'recording' ? (await openRecording()).pending : await pendingLoad();
      if (mode !== 'recording') {
        if (mode === 'history') {
          await act(async () => {
            fireEvent.click(getSquareCell(3, 2));
          });
          const slider = await showHistory();
          fireEvent.change(slider, { target: { value: '1' } });
          expect(slider).toHaveValue('1');
        } else {
          fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
          await showHistory();
        }
        await pending.finish();
      }
      fireEvent.click(screen.getByRole('button', { name: 'Save this position' }));
      const name = screen.getByPlaceholderText('My saved game');
      fireEvent.change(name, { target: { value: 'Before time ran out' } });
      jest.setSystemTime(Date.now() + 60 * 60_000);
      await act(async () => jest.advanceTimersByTimeAsync(2000));
      expect(pending.original.getVictoryResult()?.reason).toBe('timeout');
      const field = mode === 'history' ? screen.getByLabelText(/Description/) : name;
      field.focus();
      fireEvent.compositionStart(field);
      fireEvent.keyDown(field, { key: 'Escape', isComposing: true });
      fireEvent.compositionEnd(field);
      expect(field).toHaveFocus();
      expect(name).toHaveValue('Before time ran out');
      expect(screen.queryByTestId('victory-modal')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
      const [saved] = loadCustomScenarios();
      expect(saved).toMatchObject({
        name: 'Before time ran out',
        boardType: mode === 'recording' ? 'hex8' : 'square8',
        state: { currentPlayer: 1, currentPhase: 'movement', gameStatus: 'active' },
      });
      expect(saved.state.moveHistory).toHaveLength(1);
      expect(saved.state.moveHistory[0]).toMatchObject({
        type: 'place_ring',
        to: mode === 'recording' ? { x: 0, y: 0, z: 0 } : { x: 3, y: 4 },
      });
      const cell = mode === 'recording' ? '0,0,0' : '3,4';
      expect(Object.keys(saved.state.board.stacks)).toEqual([cell]);
      expect(saved.state.board.stacks[cell]).toMatchObject({
        stackHeight: 1,
        controllingPlayer: 1,
      });
      if (mode === 'recording') expect(saved.opening).toBeUndefined();
      else {
        expect(saved.opening?.gameId).toBe(saved.state.gameId);
        expect(saved.opening?.moveHistory).toEqual([]);
        expect(saved.opening?.board.stacks).toEqual({});
      }
      expect(await screen.findByTestId('victory-modal', {}, { timeout: 5000 })).toBeVisible();
    } finally {
      jest.useRealTimers();
    }
  }
);
