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
