/** What happens to the game on the board while a replay is watched, and after playing on from it. */
import { act, fireEvent, render, screen, within } from '@testing-library/react';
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
import * as clock from '../../../src/client/hooks/useSandboxClock';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { toBoardViewModel } from '../../../src/client/adapters/gameViewModels';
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

async function open(choice: string, { renderTools = false } = {}) {
  const surface = jest.spyOn(board, 'SandboxBoardSection').mockReturnValue(null);
  const panel = jest.spyOn(tools, 'SandboxGameTools');
  if (!renderTools) panel.mockReturnValue(null);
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
    const { onReplayModeChange, onReplayStateChange } = panel.mock.calls.at(-1)![0];
    await act(async () => {
      onReplayModeChange(recorded !== null);
      onReplayStateChange(recorded);
    });
  };
  return {
    engine,
    watch,
    beginFork: async (recorded: GameState) => {
      await panel.mock.calls.at(-1)![0].onForkFromReplay(recorded);
    },
    lookBack: async (index: number) => {
      const controls = panel.mock.calls[panel.mock.calls.length - 1]?.[0];
      if (!controls) throw new Error('Expected sandbox history controls');
      const { onEnterHistoryView, onHistoryIndexChange } = controls;
      await act(async () => {
        onEnterHistoryView();
        onHistoryIndexChange(index);
      });
    },
    state: () => state,
    playOnFrom: async (recorded: GameState) => {
      await watch(recorded);
      await act(async () => {
        await panel.mock.calls.at(-1)![0].onForkFromReplay(recorded);
      });
    },
    press: async (x: number, y: number) => {
      await act(async () => {
        surface.mock.calls.at(-1)![0].onCellClick({ x, y });
      });
    },
    moves: () =>
      engine()
        .getGameState()
        .moveHistory.map((m) => m.type),
  };
}

afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
});

describe('playing on from a replay', () => {
  const turn = ['place_ring', 'move_stack', 'no_line_action', 'no_territory_action'];

  it.each([0, 1])(
    'returns from Game tools to the table on a tap only (detail %i)',
    async (detail) => {
      const game = await open('You and a friend', { renderTools: true });
      await game.press(3, 4);
      await game.press(3, 2);
      await game.lookBack(1);
      const panel = screen.getByTestId('sandbox-advanced-sidebar-panels') as HTMLDetailsElement;
      panel.open = true;
      fireEvent(panel, new Event('toggle'));
      const table = screen.getByRole('main');
      table.scrollIntoView = jest.fn();
      const back = within(panel).getByRole('button', { name: 'Back to the game' });
      back.focus();
      fireEvent.click(back, { detail });

      expect(screen.queryByText('Looking back')).not.toBeInTheDocument();
      expect(game.moves()).toEqual(turn);
      expect(table.scrollIntoView).toHaveBeenCalledTimes(detail);
      if (detail) {
        expect(table.scrollIntoView).toHaveBeenCalledWith({ block: 'start', behavior: 'instant' });
      } else {
        expect(within(panel).getByRole('slider', { name: 'Move scrubber' })).toHaveFocus();
      }
    }
  );

  it.each([5, 15])(
    'preserves the live result if the clock expires before the fork reply (%i seconds left)',
    async (seconds) => {
      jest.useFakeTimers();
      const readClock = jest.spyOn(clock, 'useSandboxClock');
      const remaining = () => readClock.mock.results.at(-1)?.value.playerTimes[2];
      const game = await open('You and a friend');
      await game.press(3, 4);
      await game.press(3, 2);
      const live = game.engine();
      expect(game.moves()).toEqual(turn);
      expect(live.getGameState().currentPlayer).toBe(2);
      const first = live.getStateAtMoveIndex(1);
      if (!first) throw new Error('Missing placement');
      const replay = { ...first, id: 'other-recording' };
      expect(replay).toMatchObject({
        gameStatus: 'active',
        currentPlayer: 1,
        currentPhase: 'movement',
      });

      // Move the fake wall clock before starting the opponent probe. Both
      // arms then wait the same seven seconds, inside its twenty-second limit.
      const full: number = remaining();
      expect(full).toBeGreaterThan(15_000);
      jest.setSystemTime(Date.now() + full - seconds * 1000);
      await game.watch(replay);
      expect(remaining()).toBe(seconds * 1000);
      const check = jest.mocked(checkOpponents).mockClear();
      let reply!: () => void;
      check.mockImplementationOnce(
        () =>
          new Promise<'local_heuristic'>((resolve) => {
            // A stale service may still answer after the signal is aborted.
            reply = () => resolve('local_heuristic');
          })
      );
      const init = jest.spyOn(ClientSandboxEngine.prototype, 'initFromSerializedState');
      let pending!: Promise<void>;
      await act(async () => {
        pending = game.beginFork(replay);
      });
      expect(check).toHaveBeenCalledTimes(1);
      const signal = check.mock.calls[0][4];
      expect(signal?.aborted).toBe(false);
      expect(screen.getByRole('button', { name: 'Cancel check' })).toBeEnabled();
      expect(live.getVictoryResult()).toBeNull();
      expect(init).not.toHaveBeenCalled();

      await act(async () => jest.advanceTimersByTimeAsync(7000));
      const aborted = signal?.aborted;
      const dialog = screen.queryByTestId('victory-modal');
      const offeredRematch =
        !!dialog && !!within(dialog).queryByRole('button', { name: 'Play again' });
      const result = live.getVictoryResult();
      const status = live.getGameState().gameStatus;
      await act(async () => {
        reply();
        await pending;
      });
      expect(check).toHaveBeenCalledTimes(1);
      if (seconds === 5) {
        expect(status).toBe('completed');
        expect(result).toMatchObject({ winner: 1, reason: 'timeout' });
        expect(dialog).not.toBeNull();
        expect({
          sameEngine: game.engine() === live,
          forkInitializations: init.mock.calls.length,
          aborted,
          offeredRematch,
        }).toEqual({
          sameEngine: true,
          forkInitializations: 0,
          aborted: true,
          offeredRematch: true,
        });
        expect(game.engine().getVictoryResult()).toEqual(result);
        expect(screen.getByTestId('victory-modal')).toBeVisible();
      } else {
        expect(status).toBe('active');
        expect(result).toBeNull();
        expect(dialog).toBeNull();
        expect(aborted).toBe(false);
        expect(game.engine() === live).toBe(false);
        expect(init).toHaveBeenCalledTimes(1);
        expect(game.moves()).toEqual(['place_ring']);
      }
    }
  );

  it.each([
    [1, 'movement', 1],
    [2, 'line_processing', 4],
    [3, 'territory_processing', 4],
  ])('after move %i, in %s, only takes steps that hold no choice', async (at, phase, played) => {
    const game = await open('You and a friend');
    await game.press(3, 4);
    await game.press(3, 2);
    expect(game.moves()).toEqual(turn);
    const recorded = game.engine().getStateAtMoveIndex(at) as GameState;
    expect([recorded.currentPhase, recorded.currentPlayer]).toEqual([phase, 1]);

    jest.useFakeTimers(); // the computer does not answer yet
    await game.playOnFrom(recorded);
    expect(game.moves()).toEqual(turn.slice(0, played));
    expect(game.engine().getGameState().currentPlayer).toBe(played === 4 ? 2 : 1);
    expect(screen.queryByText('You made a line')).toBeNull();
    expect(screen.queryByText(/^You sealed off/)).toBeNull();
  });
});

describe('watching a replay', () => {
  it('leaves the computer reply pending while looking back, then resumes on return', async () => {
    jest.useFakeTimers();
    const turn = jest
      .spyOn(ClientSandboxEngine.prototype, 'maybeRunAITurn')
      .mockResolvedValue(undefined);
    const game = await open('You and the computer');
    await game.press(3, 4);
    await game.press(3, 2);
    const before = game.moves();
    expect(before).toEqual(['place_ring', 'move_stack', 'no_line_action', 'no_territory_action']);
    expect(turn).not.toHaveBeenCalled();

    await game.lookBack(1);
    expect(screen.getByText('Looking back')).toBeInTheDocument();
    await act(async () => {
      await jest.advanceTimersByTimeAsync(500);
    });
    expect(turn).not.toHaveBeenCalled();
    expect(game.moves()).toEqual(before);

    fireEvent.click(screen.getByRole('button', { name: 'Back to the game' }));
    await act(async () => {
      await jest.advanceTimersByTimeAsync(100);
    });
    expect(turn).toHaveBeenCalled();
  });

  it('holds a game between two computers and carries on where it stopped', async () => {
    const turn = jest.spyOn(ClientSandboxEngine.prototype, 'maybeRunAITurn');
    jest.useFakeTimers();
    const pass = async (ms: number) => {
      for (let at = 0; at < ms; at += 100)
        await act(async () => {
          await jest.advanceTimersByTimeAsync(100);
        });
    };
    const game = await open('Two computers');
    await pass(3000);
    const recorded = game.engine().getStateAtMoveIndex(1) as GameState;
    await game.watch(recorded);
    const engine = game.engine();
    const held = engine.getGameState();
    const turns = turn.mock.calls.length;
    expect(held.moveHistory.length).toBeGreaterThan(0);
    await pass(20000);
    expect(turn).toHaveBeenCalledTimes(turns);
    expect(engine.getGameState().moveHistory).toEqual(held.moveHistory);
    expect(game.state().sandboxStallWarning).toBeNull();

    await game.watch(null);
    await pass(5000);
    expect(game.engine()).toBe(engine);
    const { moveHistory } = engine.getGameState();
    expect(moveHistory.length).toBeGreaterThan(held.moveHistory.length);
    expect(moveHistory.slice(0, held.moveHistory.length)).toEqual(held.moveHistory);
    expect(moveHistory.map((m) => m.moveNumber)).toEqual(moveHistory.map((_, i) => i + 1));
  });

  it('stays paused after the replay when it was paused before', async () => {
    const turn = jest.spyOn(ClientSandboxEngine.prototype, 'maybeRunAITurn');
    jest.useFakeTimers();
    const pass = (ms: number) =>
      act(async () => {
        await jest.advanceTimersByTimeAsync(ms);
      });
    const game = await open('Two computers');
    await pass(500);
    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    const turns = turn.mock.calls.length;
    await game.watch(game.engine().getStateAtMoveIndex(1) as GameState);
    await pass(5000);
    await game.watch(null);
    await pass(5000);
    expect(turn).toHaveBeenCalledTimes(turns);
    expect(screen.getByText('Paused')).toBeInTheDocument();
  });

  it.each([
    [false, 1],
    [true, 0],
  ])('shows marks of the live game: replay %s, %i of each', (isInReplayMode, count) => {
    const game = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: { requestChoice: jest.fn() },
    }).getGameState();
    const decisionHighlights = {
      choiceKind: 'capture_direction' as const,
      highlights: [{ positionKey: '3,3', intensity: 'primary' as const }],
    };
    const marks = { selectedPosition: { x: 1, y: 1 }, validTargets: [{ x: 2, y: 2 }] };
    const { container } = render(
      <board.SandboxBoardSection
        {...marks}
        boardState={game.board}
        boardViewModel={toBoardViewModel(game.board, { ...marks, decisionHighlights })}
        decisionHighlights={decisionHighlights}
        isInReplayMode={isInReplayMode}
        pendingAnimation={null}
        replayAnimation={null}
        chainCapturePath={undefined}
        shakingCellKey={null}
        overlays={{
          showMovementGrid: false,
          showLineOverlays: false,
          showTerritoryOverlays: false,
        }}
        onCellClick={jest.fn()}
        onCellDoubleClick={jest.fn()}
        onCellContextMenu={jest.fn()}
        onCellLongPress={jest.fn()}
        onAnimationComplete={jest.fn()}
        onReplayAnimationComplete={jest.fn()}
        onShowBoardControls={jest.fn()}
      />
    );
    for (const mark of ['.selected-cell', '.valid-move-cell', '[data-decision-highlight]'])
      expect(container.querySelectorAll(mark)).toHaveLength(count);
  });
});
