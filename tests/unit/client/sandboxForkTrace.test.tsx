/** What happens to the game on the board while a replay is watched, and after playing on from it. */
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { ThemeProvider } from '../../../src/client/contexts/ThemeContext';
import { SoundProvider } from '../../../src/client/contexts/SoundContext';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadCustomScenarios } from '../../../src/client/sandbox/scenarioLoader';
import * as picker from '../../../src/client/components/ScenarioPickerModal';
import * as board from '../../../src/client/components/sandbox/SandboxBoardSection';
import * as tools from '../../../src/client/components/sandbox/SandboxGameTools';
import type { GameState } from '../../../src/shared/types/game';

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

async function open(choice: string) {
  const surface = jest.spyOn(board, 'SandboxBoardSection');
  const panel = jest.spyOn(tools, 'SandboxGameTools').mockReturnValue(null);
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
  fireEvent.click(screen.getByLabelText(new RegExp(`^${choice}`)));
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
  });
  const engine = () => state.sandboxEngine as ClientSandboxEngine;
  const watch = async (recorded: GameState | null) => {
    const { onReplayModeChange, onReplayStateChange } =
      panel.mock.calls[panel.mock.calls.length - 1][0];
    await act(async () => {
      onReplayModeChange(recorded !== null);
      onReplayStateChange(recorded);
    });
  };
  return {
    engine,
    watch,
    playOnFrom: async (recorded: GameState) => {
      await watch(recorded);
      await act(async () => {
        await panel.mock.calls[panel.mock.calls.length - 1][0].onForkFromReplay(recorded);
      });
    },
    press: async (x: number, y: number) => {
      await act(async () => {
        surface.mock.calls[surface.mock.calls.length - 1][0].onCellClick({ x, y });
      });
    },

    controls: () => panel.mock.calls[panel.mock.calls.length - 1][0],
    view: () => surface.mock.calls[surface.mock.calls.length - 1][0],
  };
}
afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
  localStorage.clear();
});
it.each(['history', 'replay', 'live'])(
  'saves the displayed %s position with its own history',
  async (mode) => {
    jest.useFakeTimers();
    const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
    const game = await open('You and a friend');
    await game.press(3, 4);
    await game.press(3, 2);
    await act(() => jest.advanceTimersByTimeAsync(1800));
    const parent = game.engine();
    const live = parent.getGameState();
    const first = parent.getStateAtMoveIndex(1) as GameState;
    expect(live.board.stacks.has('3,2')).toBe(true);
    if (mode === 'history') {
      await act(async () => {
        game.controls().onHistoryIndexChange(1);
        game.controls().onEnterHistoryView();
      });
    } else if (mode === 'replay') {
      await game.watch({ ...first, id: 'separate-replay' });
    }
    const key = mode === 'live' ? '3,2' : '3,4';
    expect(game.view().boardState.stacks.has(key)).toBe(true);
    await act(async () => game.controls().onSaveState());
    fireEvent.change(screen.getByLabelText(/Name/), { target: { value: 'Chosen board' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    const [saved] = loadCustomScenarios();
    expect(Object.keys(saved.state.board.stacks)).toEqual([key]);
    expect(saved.state.moveHistory.map((move) => move.type)).toEqual(
      mode === 'live' ? live.moveHistory.map((move) => move.type) : ['place_ring']
    );
    if (mode === 'replay') {
      expect(saved.state.gameId).toBe('separate-replay');
      expect(saved.opening).toBeUndefined();
    } else {
      expect(saved.opening?.moveHistory).toEqual([]);
    }
    expect(parent.getGameState().board.stacks.has('3,2')).toBe(true);

    if (mode === 'live') return;
    await act(async () => {
      modal.mock.calls.at(-1)?.[0].onSelectScenario(saved);
    });
    const loaded = game.engine();
    expect(loaded).not.toBe(parent);
    expect(loaded.getGameState().players.map((player) => player.type)).toEqual(['human', 'human']);
    expect(loaded.getGameState().moveHistory.map((move) => move.type)).toEqual(['place_ring']);
    expect(game.view().isInReplayMode).toBe(false);
    expect(game.view().validTargets).toContainEqual({ x: 5, y: 4 });
    await game.press(5, 4);
    const continued = loaded.getGameState();
    expect(continued.moveHistory[1]).toMatchObject({
      type: 'move_stack',
      from: { x: 3, y: 4 },
      to: { x: 5, y: 4 },
    });
    expect(continued.board.stacks.get('5,4')?.rings).toEqual([1]);
    expect(continued.board.stacks.has('3,2')).toBe(false);
    await act(() => jest.advanceTimersByTimeAsync(1800));
    const undo = () => screen.getByRole('button', { name: 'Undo' });
    expect(undo()).toBeEnabled();
    await act(async () => {
      fireEvent.click(undo());
    });
    const resumed = game.engine().getGameState();
    expect(resumed.moveHistory.map((move) => move.type)).toEqual(['place_ring']);
    expect([...resumed.board.stacks.keys()]).toEqual(['3,4']);
    expect(game.view().selectedPosition).toEqual({ x: 3, y: 4 });
    expect(game.view().validTargets).toContainEqual({ x: 3, y: 6 });
    await game.press(3, 6);
    const next = game.engine().getGameState();
    expect(next.moveHistory[1]).toMatchObject({ type: 'move_stack', to: { x: 3, y: 6 } });
    expect([...next.board.stacks.keys()]).toEqual(['3,6']);
    expect([...loaded.getGameState().board.stacks.keys()]).toEqual(['5,4']);
    expect(parent.getGameState().board.stacks.has('3,2')).toBe(true);
  }
);

it('does not carry a live arrow into a new game forked from a replay', async () => {
  jest.useFakeTimers();
  const game = await open('You and a friend');
  await game.press(3, 4);
  await game.press(3, 2);
  await act(() => jest.advanceTimersByTimeAsync(1800));
  const arrow = () =>
    screen.queryByTestId('last-move-trace')?.querySelector('polyline')?.getAttribute('points');
  const before = arrow();
  expect(before).toBeTruthy();
  const original = game.engine();
  const record = original.getStateAtMoveIndex(2) as GameState;
  await game.watch(record);
  expect(game.view().boardState.stacks.has('3,2')).toBe(true);
  expect(arrow()).toBeUndefined();
  await act(async () => {
    game.controls().onReplayAnimationChange({
      id: 'record',
      type: 'move',
      playerNumber: 1,
      from: { x: 1, y: 2 },
      to: { x: 3, y: 2 },
      settled: true,
    });
  });
  expect(arrow()).toBeTruthy();
  expect(arrow()).not.toBe(before);
  await game.playOnFrom(record);
  expect(game.engine()).not.toBe(original);
  expect(game.view().isInReplayMode).toBe(false);
  expect(game.view().boardState.stacks.has('3,2')).toBe(true);
  expect(arrow()).toBeUndefined();
});

it('keeps the placed stack ready to move when playing on from a replay', async () => {
  const game = await open('You and a friend');
  await game.press(3, 4);
  const original = game.engine();
  const recorded = original.getGameState();
  expect(recorded.mustMoveFromStackKey).toBe('3,4');
  await game.playOnFrom(recorded);
  expect(game.engine()).not.toBe(original);
  expect(game.view().selectedPosition).toEqual({ x: 3, y: 4 });
  expect(game.view().validTargets).toContainEqual({ x: 3, y: 2 });
  await game.press(3, 2);
  const state = game.engine().getGameState();
  expect(state.moveHistory.slice(0, 2).map((move) => move.type)).toEqual([
    'place_ring',
    'move_stack',
  ]);
  expect(state.board.stacks.get('3,2')?.rings).toEqual([1]);
});

it('reduces a replay placement only in the fork and moves one step', async () => {
  const game = await open('You and a friend');
  for (let i = 0; i < 3; i++) await game.press(3, 4);
  const parent = game.engine();
  const recorded = parent.getGameState();
  expect(recorded.moveHistory).toMatchObject([{ type: 'place_ring', placementCount: 3 }]);
  await game.playOnFrom(recorded);
  const fork = game.engine();
  expect(fork).not.toBe(parent);
  expect(fork.getGameState().id).not.toBe(recorded.id);
  const near = { x: 3, y: 3 };
  expect(game.view().validTargets).not.toContainEqual(near);
  expect(screen.queryByRole('button', { name: '3', pressed: true })).not.toBeNull();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: '1', pressed: false }));
  });
  expect(fork.getGameState().moveHistory).toMatchObject([
    { type: 'place_ring', placementCount: 1 },
  ]);
  expect(game.view().validTargets).toContainEqual(near);
  await game.press(3, 3);
  const moved = fork.getGameState();
  expect(moved.currentPlayer).toBe(2);
  expect(moved.board.stacks.get('3,3')?.rings).toEqual([1]);
  expect(moved.moveHistory.slice(0, 2).map((m) => m.type)).toEqual(['place_ring', 'move_stack']);
  expect(recorded.board.stacks.get('3,4')?.rings).toEqual([1, 1, 1]);
  expect(recorded.moveHistory).toMatchObject([{ type: 'place_ring', placementCount: 3 }]);
  expect(parent.getGameState().moveHistory).toEqual(recorded.moveHistory);
  expect(parent.getGameState().board.stacks.get('3,4')?.rings).toEqual([1, 1, 1]);
});
