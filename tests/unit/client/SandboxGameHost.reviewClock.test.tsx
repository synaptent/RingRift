import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { ThemeProvider } from '../../../src/client/contexts/ThemeContext';
import { SoundProvider } from '../../../src/client/contexts/SoundContext';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../../src/client/sandbox/scenarioTypes';
import { saveCurrentGameState } from '../../../src/client/sandbox/statePersistence';
import * as catalog from '../../../src/client/sandbox/scenarioLoader';
import * as replay from '../../../src/client/components/ReplayPanel';
import * as board from '../../../src/client/components/sandbox/SandboxBoardSection';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn().mockResolvedValue('local_heuristic'),
}));
jest.mock('../../../src/client/hooks/useSandboxAIServiceStatus', () => ({
  useSandboxAIServiceStatus: () => ({ state: {}, actions: { resetForNewGame: jest.fn() } }),
}));

beforeEach(() => {
  jest.useFakeTimers();
});
afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
  localStorage.clear();
});

function secondsOnLiveClock() {
  const clock = screen.getByTestId('player-clock-2');
  return secondsLeft(clock);
}

function secondsLeft(clock: HTMLElement | null) {
  expect(clock).toBeVisible();
  const value = clock?.textContent ?? '';
  expect(value).toMatch(/^\d+:\d\d$/);
  const [minutes, seconds] = value.split(':');
  return Number(minutes) * 60 + Number(seconds);
}

function reviewStatus() {
  const guide = screen.getByTestId('turn-guide');
  const status = within(guide).getByRole('status');
  expect(status).toBeVisible();
  expect(screen.queryByTestId('player-clock-1')).toBeNull();
  expect(screen.queryByTestId('player-clock-2')).toBeNull();
  return status.textContent ?? '';
}

async function open(timed: boolean, renderBoard = false) {
  const panel = jest.spyOn(replay, 'ReplayPanel').mockReturnValue(<div />);
  const surface = jest.spyOn(board, 'SandboxBoardSection');
  if (!renderBoard) surface.mockReturnValue(<div data-testid="board-view" />);
  let state!: ReturnType<typeof useSandbox>;
  function Host() {
    state = useSandbox();
    return <SandboxGameHost />;
  }
  render(
    <ThemeProvider>
      <MemoryRouter initialEntries={['/sandbox']}>
        <AccessibilityProvider>
          <SoundProvider>
            <SandboxProvider>
              <Host />
            </SandboxProvider>
          </SoundProvider>
        </AccessibilityProvider>
      </MemoryRouter>
    </ThemeProvider>
  );
  fireEvent.click(screen.getByLabelText(/^You and a friend/));
  const clock = screen.getByLabelText('Use a clock') as HTMLInputElement;
  if (clock.checked !== timed) fireEvent.click(clock);
  expect(clock.checked).toBe(timed);
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
  });
  const view = () => {
    const current = surface.mock.calls.at(-1)?.[0];
    if (!current) throw new Error('Missing board');
    return current;
  };
  const engine = () => state.sandboxEngine as ClientSandboxEngine;
  for (const y of [4, 2]) {
    await act(async () => {
      view().onCellClick({ x: 3, y });
    });
  }
  await act(() => jest.advanceTimersByTimeAsync(1800));
  expect(engine().getGameState()).toMatchObject({ currentPlayer: 2, gameStatus: 'active' });
  expect(view().boardState.stacks.has('3,2')).toBe(true);
  const details = screen.getByTestId('sandbox-advanced-sidebar-panels');
  if (!details.hasAttribute('open')) {
    fireEvent.click(within(details).getByText('More'));
    await act(() => jest.advanceTimersByTimeAsync(1));
  }
  const slider = within(details).getByLabelText('Move scrubber');
  expect(slider).toBeEnabled();
  const watch = (enabled: boolean) => {
    const first = engine().getStateAtMoveIndex(1);
    if (!first) throw new Error('Missing first placement');
    const archived = {
      ...first,
      id: 'elsewhere',
      players: first.players.map((player) => ({
        ...player,
        username: `Archive ${player.playerNumber}`,
      })),
    };
    const callbacks = panel.mock.calls.at(-1)?.[0];
    if (!callbacks) throw new Error('Missing replay controls');
    act(() => {
      callbacks.onStateChange(enabled ? archived : null);
      callbacks.onReplayModeChange(enabled);
    });
  };
  return { view, engine, slider, watch };
}

it.each(['live', 'history', 'replay'])(
  'shows the running game clock while saving a %s position',
  async (mode) => {
    const { slider, watch } = await open(true);
    const before = secondsOnLiveClock();
    if (mode === 'history') fireEvent.change(slider, { target: { value: '1' } });
    if (mode === 'replay') watch(true);
    fireEvent.click(screen.getByRole('button', { name: 'Save this position' }));
    const dialog = screen.getByRole('dialog', { name: 'Save Game State' });
    const name = within(dialog).getByLabelText(/Name/);
    fireEvent.change(name, { target: { value: 'My opening' } });
    const remaining = () =>
      within(dialog).getByRole('timer', { name: 'Time left in the live game' });
    const opened = secondsLeft(remaining());
    expect(screen.getAllByRole('timer', { name: 'Time left in the live game' })).toHaveLength(1);
    await act(() => jest.advanceTimersByTimeAsync(12_000));
    expect(name).toHaveValue('My opening');
    expect(dialog).toHaveAccessibleDescription('The live game clock is running for Player 2.');
    expect(remaining()).toBeVisible();
    const elapsed = opened - secondsLeft(remaining());
    expect(elapsed).toBeGreaterThanOrEqual(11);
    expect(elapsed).toBeLessThanOrEqual(13);
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    if (mode === 'history') {
      fireEvent.click(within(screen.getByTestId('turn-guide')).getByText('Back to the game'));
    }
    if (mode === 'replay') watch(false);
    expect(before - secondsOnLiveClock()).toBeGreaterThanOrEqual(11);
  }
);

it('omits a clock reminder when saving an untimed game', async () => {
  await open(false);
  fireEvent.click(screen.getByRole('button', { name: 'Save this position' }));
  const dialog = screen.getByRole('dialog', { name: 'Save Game State' });
  expect(within(dialog).queryByRole('timer')).toBeNull();
  expect(dialog).not.toHaveTextContent(/live game clock/i);
});

async function browse(timed: boolean, opponent: 'friend' | 'computer' = 'friend') {
  jest.spyOn(catalog, 'loadCuratedScenarios').mockResolvedValue([]);
  jest.spyOn(catalog, 'loadVectorScenarios').mockResolvedValue([]);
  const { watch, engine } = await open(timed);
  saveCurrentGameState(engine().getGameState(), {
    name: 'Bridge',
    opening: engine().getSerializedOpening(),
  });
  if (opponent === 'computer') {
    // A saved game without the original seats asks for a computer opponent.
    const [saved] = JSON.parse(localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY) ?? '[]');
    localStorage.setItem(
      CUSTOM_SCENARIOS_STORAGE_KEY,
      JSON.stringify([{ ...saved, keepSeats: false }])
    );
  }
  watch(true);
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Load a position' }));
  });
  const dialog = screen.getByRole('dialog', { name: 'Load Scenario' });
  const search = within(dialog).getByRole('textbox', { name: 'Search scenarios' });
  fireEvent.change(search, { target: { value: 'bridge' } });
  return { dialog, search, engine, watch };
}

it.each([true, false])(
  'identifies the live clock while browsing positions from a replay (timed = %s)',
  async (timed) => {
    const { dialog, search, watch } = await browse(timed);
    const timer = () => within(dialog).queryByRole('timer', { name: 'Time left in the live game' });
    const before = timer()?.textContent;
    await act(() => jest.advanceTimersByTimeAsync(12_000));
    expect(search).toHaveValue('bridge');
    if (timed) {
      expect(dialog).toHaveAccessibleDescription('The live game clock is running for Player 2.');
      expect(timer()).toBeVisible();
      expect(timer()?.textContent).not.toBe(before);
    } else {
      expect(timer()).toBeNull();
      expect(dialog).not.toHaveTextContent(/live game clock/i);
    }
    fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
    watch(false);
    expect(screen.queryByTestId('victory-modal')).toBeNull();
  }
);

it.each(['close', 'load'])('keeps a timeout behind the position picker (%s)', async (action) => {
  const { dialog, search, engine } = await browse(true);
  jest.setSystemTime(Date.now() + 16 * 60_000);
  await act(() => jest.advanceTimersByTimeAsync(2000));
  expect(engine().getVictoryResult()).toMatchObject({ reason: 'timeout' });
  expect(screen.queryByTestId('victory-modal')).toBeNull();
  expect(dialog).toHaveAccessibleDescription(/live game has ended/i);
  expect(search).toHaveValue('bridge');
  expect(within(dialog).queryByRole('timer')).toBeNull();
  if (action === 'load') {
    const previous = engine();
    fireEvent.click(within(dialog).getByText(/My Scenarios/));
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Load' }));
    });
    expect(engine()).not.toBe(previous);
    expect(engine().getGameState().gameStatus).toBe('active');
    expect(dialog).not.toBeInTheDocument();
    expect(screen.queryByTestId('victory-modal')).toBeNull();
    return;
  }
  fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
  expect(screen.getByTestId('victory-modal')).toBeVisible();
});

it.each(['cancel', 'accept', 'decline'])(
  'keeps the position check separate from the old result (%s)',
  async (action) => {
    const { dialog, engine } = await browse(true, 'computer');
    const previous = engine();
    jest.setSystemTime(Date.now() + 16 * 60_000);
    await act(() => jest.advanceTimersByTimeAsync(2000));
    expect(previous.getVictoryResult()).toMatchObject({ reason: 'timeout' });
    fireEvent.click(within(dialog).getByText(/My Scenarios/));
    let finish!: () => void;
    const check = jest.mocked(checkOpponents).mockClear();
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve(action === 'decline' ? null : 'local_heuristic');
      })
    );
    fireEvent.click(within(dialog).getByRole('button', { name: 'Load' }));
    expect(dialog).not.toBeInTheDocument();
    expect(check.mock.calls[0][2].length).toBeGreaterThan(0);
    const signal = check.mock.calls[0][4];
    expect(signal?.aborted).toBe(false);
    expect(screen.queryByTestId('victory-modal')).toBeNull();
    const stop = screen.getByRole('button', { name: 'Cancel check' });
    expect(stop).toBeVisible();
    if (action === 'cancel') {
      fireEvent.click(stop);
      expect(signal?.aborted).toBe(true);
      expect(screen.getByTestId('victory-modal')).toBeVisible();
    }
    await act(async () => finish());
    if (action === 'accept') {
      expect(engine()).not.toBe(previous);
      expect(engine().getGameState().gameStatus).toBe('active');
      expect(screen.queryByTestId('victory-modal')).toBeNull();
    } else {
      expect(engine()).toBe(previous);
      expect(screen.getByTestId('victory-modal')).toBeVisible();
    }
    expect(stop).not.toBeInTheDocument();
  }
);

describe.each(['history', 'replay'])('live local game during %s', (mode) => {
  it('stops showing live time when the player flags', async () => {
    const { engine, slider, watch } = await open(true);
    if (mode === 'history') fireEvent.change(slider, { target: { value: '1' } });
    else watch(true);
    const timer = () => screen.queryByRole('timer', { name: 'Time left in the live game' });
    expect(timer()).toBeVisible();
    jest.setSystemTime(Date.now() + 16 * 60_000);
    await act(() => jest.advanceTimersByTimeAsync(2000));
    expect(engine().getVictoryResult()).toMatchObject({ reason: 'timeout' });
    expect(timer()).toBeNull();
  });

  it.each([true, false])('identifies the person still on the clock (timed = %s)', async (timed) => {
    const { view, engine, slider, watch } = await open(timed);
    const live = engine();
    const position = live.getGameState().board;
    const before = timed ? secondsOnLiveClock() : null;
    if (!timed) expect(screen.queryByTestId('player-clock-2')).toBeNull();

    if (mode === 'history') fireEvent.change(slider, { target: { value: '1' } });
    else watch(true);
    expect(view().boardState.stacks.has('3,4')).toBe(true);
    const expectedName = mode === 'replay' ? 'Archive 2' : 'Player 2';
    const seat = () => screen.getByTestId('player-panel-2');
    expect(seat()).toHaveAttribute('aria-label', expectedName);
    // Capture the message now, but prove the live game spent time before checking it.
    const during = reviewStatus();
    const timer = () =>
      within(screen.getByTestId('turn-guide')).queryByRole('timer', {
        name: 'Time left in the live game',
      });
    if (before === null) expect(timer()).toBeNull();
    else {
      expect(timer()).toBeVisible();
      expect(timer()?.closest('[role="status"]')).toBeNull();
      expect(Math.abs(secondsLeft(timer()) - before)).toBeLessThanOrEqual(1);
    }
    expect(during).toContain(mode === 'history' ? 'Looking back' : 'Watching a replay');
    await act(() => jest.advanceTimersByTimeAsync(12_000));
    expect(live.getGameState().currentPlayer).toBe(2);
    expect(view().boardState.stacks.has('3,4')).toBe(true);
    expect(seat()).toHaveAttribute('aria-label', expectedName);
    const later = reviewStatus();
    if (before === null) expect(timer()).toBeNull();
    else {
      const elapsed = before - secondsLeft(timer());
      expect(elapsed).toBeGreaterThanOrEqual(11);
      expect(elapsed).toBeLessThanOrEqual(13);
    }

    if (mode === 'history') {
      fireEvent.click(within(screen.getByTestId('turn-guide')).getByText('Back to the game'));
    } else {
      watch(false);
    }
    expect(timer()).toBeNull();
    expect(engine()).toBe(live);
    expect(live.getGameState()).toMatchObject({ currentPlayer: 2, gameStatus: 'active' });
    expect(view().boardState).toEqual(position);
    expect(seat()).toHaveAttribute('aria-label', 'Player 2');
    expect(screen.getByTestId('turn-guide')).not.toHaveTextContent(/live game clock/i);
    expect(later).toBe(during);
    expect(during).not.toMatch(/Archive [12]/i);
    if (before !== null) {
      // The display reports whole seconds and samples the live clock on each tick.
      const elapsed = before - secondsOnLiveClock();
      expect(elapsed).toBeGreaterThanOrEqual(11);
      expect(elapsed).toBeLessThanOrEqual(13);
      expect(during).toMatch(/live game clock is running for Player 2/i);
    } else {
      expect(screen.queryByTestId('player-clock-2')).toBeNull();
      expect(during).not.toMatch(/live game clock/i);
    }
  });
});

it('pauses the local timeline at the board and restores Undo when playback finishes', async () => {
  const { slider, engine } = await open(true);
  const moves = [...engine().getGameState().moveHistory];
  const header = within(screen.getByRole('banner'));
  const tools = within(screen.getByTestId('sandbox-advanced-sidebar-panels'));
  expect(header.getByText('Undo')).toBeEnabled();
  fireEvent.click(tools.getByLabelText('Play'));
  await act(() => jest.advanceTimersByTimeAsync(950));
  const pause = header.getByLabelText('Pause history');
  fireEvent(pause, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
  await act(() => jest.advanceTimersByTimeAsync(350));
  fireEvent.click(pause, { detail: 1 });
  expect(slider).toHaveValue('0');
  expect(tools.getByLabelText('Play')).toBeEnabled();
  fireEvent.click(header.getByLabelText('Play history'));
  expect(tools.getByLabelText('Pause')).toBeEnabled();
  for (const _move of moves) await act(() => jest.advanceTimersByTimeAsync(1000));
  expect(header.getByText('Undo')).toBeEnabled();
  expect(header.queryByLabelText('Play history')).toBeNull();
  expect(engine().getGameState().moveHistory).toEqual(moves);
});

it('does not undo a live turn on a second tap when fast playback finishes', async () => {
  const { slider, engine } = await open(true, true);
  const moves = [...engine().getGameState().moveHistory];
  const header = within(screen.getByRole('banner'));
  const tools = within(screen.getByTestId('sandbox-advanced-sidebar-panels'));
  fireEvent.click(tools.getByText('5x'));
  fireEvent.change(slider, { target: { value: String(moves.length - 1) } });
  const tap = (target: Element, time: number) => {
    for (const type of ['pointerdown', 'click']) {
      const event = new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        detail: 1,
        clientX: 120,
        clientY: 24,
      });
      Object.defineProperty(event, 'timeStamp', { value: time });
      fireEvent(target, event);
    }
  };
  tap(header.getByLabelText('Play history'), 1000);
  await act(() => jest.advanceTimersByTimeAsync(220));
  expect(header.getByText('Undo')).toBeEnabled();
  tap(header.getByText('Undo'), 1220);
  expect(engine().getGameState().moveHistory).toEqual(moves);
  tap(header.getByText('Undo'), 1600);
  expect(engine().getGameState().moveHistory.length).toBeLessThan(moves.length);
});

it.each(['Play history', 'Change setup'])(
  'leaves the keyboard with the right control after the last tick from %s',
  async (label) => {
    const { slider, engine } = await open(false, true);
    const moves = [...engine().getGameState().moveHistory];
    const header = within(screen.getByRole('banner'));
    fireEvent.change(slider, { target: { value: String(moves.length - 1) } });
    const play = header.getByLabelText('Play history');
    const target = header.getByRole('button', { name: label });
    play.focus();
    fireEvent.click(play);
    target.focus();
    await act(() => jest.advanceTimersByTimeAsync(1000));
    if (target === play) {
      const board = screen.getByTestId('board-view');
      expect(board).toHaveFocus();
      fireEvent.keyDown(board, { key: 'Home' });
      expect(within(board).getByRole('grid').contains(document.activeElement)).toBe(true);
    } else {
      expect(target).toHaveFocus();
    }
    expect(slider).toHaveValue(String(moves.length));
    expect(engine().getGameState().moveHistory).toEqual(moves);
  }
);

it('lets a keyboard player resume board navigation straight from the guide', async () => {
  const { slider, engine } = await open(false, true);
  const originalMoves = [...engine().getGameState().moveHistory];
  fireEvent.change(slider, { target: { value: '1' } });
  const back = within(screen.getByTestId('turn-guide')).getByRole('button', {
    name: 'Back to the game',
  });
  back.focus();
  fireEvent.click(back);
  const grid = screen.getByTestId('board-view');
  expect(grid).toHaveFocus();
  fireEvent.keyDown(grid, { key: 'Home' });
  expect(within(grid).getByRole('grid').contains(document.activeElement)).toBe(true);
  expect(engine().getGameState().moveHistory).toEqual(originalMoves);
  expect(slider).toHaveValue(String(originalMoves.length));
});

it.each(['history', 'recording'])(
  'a second tap on Back to the game in the %s guide cannot place a ring',
  async (mode) => {
    const { slider, engine, watch } = await open(true, true);
    const originalMoves = [...engine().getGameState().moveHistory];
    if (mode === 'recording') watch(true);
    else fireEvent.change(slider, { target: { value: '1' } });

    const tap = (target: Element, time: number) =>
      act(async () => {
        for (const type of ['pointerdown', 'click']) {
          const event = new MouseEvent(type, {
            bubbles: true,
            cancelable: true,
            detail: 1,
            clientX: 201,
            clientY: 252,
          });
          Object.defineProperty(event, 'timeStamp', { value: time });
          fireEvent(target, event);
        }
      });
    const back = within(screen.getByTestId('turn-guide')).getByRole('button', {
      name: 'Back to the game',
    });
    await tap(back, 1000);
    const cell = screen.getByTestId('board-view').querySelector('button[data-x="1"][data-y="1"]');
    if (!cell) throw new Error('Missing empty space');
    await tap(cell, 1150);
    expect(engine().getGameState().moveHistory).toEqual(originalMoves);
    await tap(cell, 1400);
    expect(engine().getGameState().moveHistory).toHaveLength(originalMoves.length + 1);
  }
);
