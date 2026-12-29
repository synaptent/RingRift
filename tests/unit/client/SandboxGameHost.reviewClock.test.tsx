import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { ThemeProvider } from '../../../src/client/contexts/ThemeContext';
import { SoundProvider } from '../../../src/client/contexts/SoundContext';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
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
  expect(clock).toBeVisible();
  const value = clock.textContent ?? '';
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

describe.each(['history', 'replay'])('live local game during %s', (mode) => {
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
    expect(during).toContain(mode === 'history' ? 'Looking back' : 'Watching a replay');
    await act(() => jest.advanceTimersByTimeAsync(12_000));
    expect(live.getGameState().currentPlayer).toBe(2);
    expect(view().boardState.stacks.has('3,4')).toBe(true);
    expect(seat()).toHaveAttribute('aria-label', expectedName);
    const later = reviewStatus();

    if (mode === 'history') {
      fireEvent.click(within(screen.getByTestId('turn-guide')).getByText('Back to the game'));
    } else {
      watch(false);
    }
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
