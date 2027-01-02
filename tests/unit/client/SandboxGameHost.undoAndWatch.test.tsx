/** The sandbox page's Undo button, and its controls while only computers play. */
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { MemoryRouter } from 'react-router-dom';
import {
  SandboxProvider,
  useSandbox,
  type LocalPlayerType,
} from '../../../src/client/contexts/SandboxContext';
import { ThemeProvider } from '../../../src/client/contexts/ThemeContext';
import { SoundProvider } from '../../../src/client/contexts/SoundContext';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { saveCurrentGameState } from '../../../src/client/sandbox/statePersistence';
import { loadCustomScenarios } from '../../../src/client/sandbox/scenarioLoader';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../../src/client/sandbox/scenarioTypes';
import * as rng from '../../../src/shared/utils/rng';
import * as storage from '../../../src/client/services/LocalGameStorage';
import * as picker from '../../../src/client/components/ScenarioPickerModal';
import * as board from '../../../src/client/components/sandbox/SandboxBoardSection';
import type { GameState, Position } from '../../../src/shared/types/game';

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

/** With a number of players the guided game starts instead of the ordinary one. */
async function open(choice: string, guided?: number) {
  const surface = jest.spyOn(board, 'SandboxBoardSection').mockReturnValue(null);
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
  if (guided) act(() => state.setConfig((c) => ({ ...c, numPlayers: guided })));
  await act(async () => {
    const start = guided ? 'Start the guided game' : 'Start game';
    fireEvent.click(screen.getByRole('button', { name: start }));
  });
  const engine = () => state.sandboxEngine as ClientSandboxEngine;
  const view = () => surface.mock.calls.at(-1)?.[0] as board.SandboxBoardSectionProps;
  const press = async (pos: Position) => {
    await act(async () => {
      view().onCellClick(pos);
    });
  };
  const undoButton = () => screen.getByRole('button', { name: 'Undo' });
  const moves = () =>
    engine()
      .getGameState()
      .moveHistory.map((m) => m.type);
  return { engine, view, press, undoButton, moves, state: () => state };
}

const finish = (engine: ClientSandboxEngine, winner: number) => {
  const game: GameState = { ...engine['gameState'], gameStatus: 'completed', winner };
  engine['gameState'] = { ...game, currentPhase: 'game_over' };
  engine['victoryResult'] = {
    winner,
    reason: 'ring_elimination',
    finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
  } as ReturnType<ClientSandboxEngine['getVictoryResult']>;
};

describe('seats when loading a saved position', () => {
  const friends = 'You and a friend';
  const computer = 'You and the computer';

  afterEach(() => {
    jest.restoreAllMocks();
    localStorage.removeItem(CUSTOM_SCENARIOS_STORAGE_KEY);
  });

  it.each([
    [friends, friends, 'human'],
    [friends, computer, 'ai'],
    [computer, computer, 'ai'],
  ])('saves with %s and reloads with %s', async (start, resume, expected) => {
    const game = await open(start);
    await game.press({ x: 3, y: 4 });
    const engine = game.engine();
    saveCurrentGameState(engine.getGameState(), {
      name: 'Before moving',
      opening: engine.getSerializedOpening(),
    });
    cleanup();
    jest.restoreAllMocks();
    const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
    const fresh = await open(resume);
    const before = fresh.engine();
    const [saved] = loadCustomScenarios();
    if (start === computer) expect(saved.keepSeats).toBeUndefined();
    await act(async () => {
      modal.mock.calls.at(-1)?.[0].onSelectScenario(saved);
    });
    expect(fresh.engine()).not.toBe(before);
    expect(fresh.moves()).toEqual(['place_ring']);
    expect(
      fresh
        .engine()
        .getGameState()
        .players.map((p) => p.type)
    ).toEqual(['human', expected]);
  });

  it.each([2, 3, 4])(
    'brings a guided game for %i players back with its own seats, also after Play again',
    async (count) => {
      jest.mocked(checkOpponents).mockClear();
      const seats = ['human', ...Array(count - 1).fill('ai')];
      const guide = async (players: number) => {
        const game = await open(computer, players);
        expect(game.engine().bestOfTwoActive).toBe(true);
        return game;
      };
      const game = await guide(count);
      await game.press({ x: 3, y: 4 });
      saveCurrentGameState(game.engine().getGameState(), {
        name: 'Lesson',
        opening: game.engine().getSerializedOpening(),
      });
      cleanup();
      jest.restoreAllMocks();
      const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
      // A guided game with another number of seats leaves its own setup behind.
      const fresh = await guide(count === 2 ? 4 : 2);
      const before = fresh.engine();
      await act(async () => {
        modal.mock.calls.at(-1)?.[0].onSelectScenario(loadCustomScenarios()[0]);
      });
      const loaded = fresh.engine();
      const expectSeats = () => {
        const { players } = fresh.engine().getGameState();
        expect(players.map((p) => p.type)).toEqual(seats);
        expect(players.slice(1).every((p) => p.username === 'Best of two')).toBe(true);
        expect(fresh.engine().bestOfTwoActive).toBe(true);
      };
      expect(loaded).not.toBe(before);
      expect(fresh.moves()).toEqual(['place_ring']);
      expectSeats();
      await act(async () => {
        finish(loaded, 1);
        fresh.state().setSandboxStateVersion((v) => v + 1);
      });
      for (let i = 0; i < 2; i++) {
        fireEvent.keyDown(document.body, { key: ' ' });
        fireEvent.keyUp(document.body, { key: ' ' });
      }
      fireEvent.click(screen.getAllByRole('button', { name: 'Play again' })[0]);
      await act(async () => {});
      expect(fresh.engine()).not.toBe(loaded);
      expect(fresh.moves()).toEqual([]);
      expectSeats();
      expect(checkOpponents).not.toHaveBeenCalled();
    }
  );

  it('keeps the ordinary two-player scenario opponent', async () => {
    const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
    const game = await open(friends);
    const before = game.engine();
    await act(async () => {
      modal.mock.calls.at(-1)?.[0].onSelectScenario({
        id: 'plain',
        name: 'Plain',
        description: '',
        category: 'custom',
        tags: [],
        boardType: 'square8',
        playerCount: 2,
        createdAt: '2026-01-01T00:00:00Z',
        source: 'custom',
        state: before.getSerializedState(),
      });
    });
    expect(game.engine()).not.toBe(before);
    expect(
      game
        .engine()
        .getGameState()
        .players.map((p) => p.type)
    ).toEqual(['human', 'ai']);
  });
});

describe('sandbox undo', () => {
  afterEach(() => jest.restoreAllMocks());

  it('updates landings when the ring count changes after Undo', async () => {
    const game = await open('You and a friend');
    const stack = { x: 3, y: 4 };
    const near = { x: 3, y: 3 };
    await game.press(stack);
    await game.press(near);
    await act(async () => {
      fireEvent.click(game.undoButton());
    });
    expect(game.view().validTargets).toContainEqual(near);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: '3', pressed: false }));
    });
    expect(game.view().selectedPosition).toEqual(stack);
    expect(game.view().validTargets).not.toContainEqual(near);
    expect(game.moves()).toEqual(['place_ring']);
    expect(game.engine().getGameState().moveHistory[0].placementCount).toBe(3);
    await game.press({ x: 3, y: 1 });
    expect(game.engine().getGameState().board.stacks.get('3,1')?.rings).toEqual([1, 1, 1]);
  });

  it.each(['Undo', 'the next turn'])(
    'ignores a late ring count result after %s',
    async (action) => {
      const game = await open('You and a friend');
      await game.press({ x: 3, y: 4 });
      const earlier = game.engine();
      const change = earlier.changePlacementCount.bind(earlier);
      let finishChange!: () => void;
      const pending = new Promise<void>((resolve) => {
        finishChange = resolve;
      });
      jest.spyOn(earlier, 'changePlacementCount').mockImplementationOnce(async (count) => {
        const changed = await change(count);
        await pending;
        return changed;
      });
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: '3', pressed: false }));
      });
      expect(earlier.getPlacementChoice()?.current).toBe(3);
      if (action === 'Undo') {
        await act(async () => {
          fireEvent.click(game.undoButton());
        });
        expect(game.engine()).not.toBe(earlier);
      } else {
        await game.press({ x: 3, y: 1 });
        expect(game.engine()).toBe(earlier);
        expect(earlier.getGameState().currentPlayer).toBe(2);
      }
      const stack = { x: 1, y: 2 };
      const landing = { x: 1, y: 3 };
      await game.press(stack);
      const targets = game.view().validTargets;
      expect(targets).toContainEqual(landing);
      await act(async () => finishChange());
      expect(game.view().selectedPosition).toEqual(stack);
      expect(game.view().validTargets).toEqual(targets);
      await game.press(landing);
      expect(game.engine().getGameState().board.stacks.get('1,3')?.rings).toEqual([
        action === 'Undo' ? 1 : 2,
      ]);
    }
  );

  it('takes back a move with the button, then the ring with the keyboard', async () => {
    const game = await open('You and a friend');
    expect(game.undoButton()).toBeDisabled();
    await game.press({ x: 3, y: 4 });
    await game.press({ x: 3, y: 2 });
    expect(game.engine().getGameState().currentPlayer).toBe(2);

    await act(async () => {
      fireEvent.click(game.undoButton());
    });
    expect(game.moves()).toEqual(['place_ring']);
    // The stack is picked up again, so the next press moves it.
    expect(game.view().selectedPosition).toEqual({ x: 3, y: 4 });
    expect(game.view().validTargets).toContainEqual({ x: 5, y: 4 });

    await act(async () => {
      fireEvent.keyDown(window, { key: 'z', ctrlKey: true });
    });
    expect(game.moves()).toEqual([]);
    expect(game.view().selectedPosition).toBeUndefined();
    expect(game.undoButton()).toBeDisabled();
  });

  async function tapUndo(undo: HTMLElement, time: number) {
    await act(async () => {
      for (const type of ['pointerdown', 'click']) {
        const event = new MouseEvent(type, {
          bubbles: true,
          detail: 1,
          clientX: 193,
          clientY: 94,
        });
        Object.defineProperty(event, 'timeStamp', { value: time });
        fireEvent(undo, event);
      }
    });
  }

  it('keeps rapid taps on Undo within one player’s turn on a shared board', async () => {
    const game = await open('You and a friend');
    const stack = { x: 3, y: 2 };
    await game.press({ x: 3, y: 4 });
    await game.press(stack);
    const opening = game.moves();
    await game.press(stack);
    await game.press(stack);
    expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([2, 1]);

    await tapUndo(game.undoButton(), 1000);
    expect(game.moves()).toEqual(opening);
    await tapUndo(game.undoButton(), 1080);
    expect(game.moves()).toEqual(opening);
    await tapUndo(game.undoButton(), 1299);
    expect(game.moves()).toEqual(opening);
    expect(game.engine().getGameState().currentPlayer).toBe(2);
    expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);

    // A fresh gesture can still take back both steps of the previous turn.
    await tapUndo(game.undoButton(), 1300);
    expect(game.moves()).toEqual(['place_ring']);
    await tapUndo(game.undoButton(), 1380);
    expect(game.moves()).toEqual([]);
  });

  it('keeps rapid taps on Undo from also taking back the computer’s reply', async () => {
    jest.spyOn(rng, 'generateGameSeed').mockReturnValue(1);
    jest.useFakeTimers();
    try {
      const game = await open('You and the computer', 2);
      await game.press({ x: 4, y: 0 });
      await game.press({ x: 3, y: 0 });
      for (let i = 0; i < 60 && game.engine().getGameState().currentPlayer !== 1; i++) {
        await act(async () => {
          await jest.advanceTimersByTimeAsync(100);
        });
      }
      const answered = game.moves();
      expect(game.engine().getGameState().moveHistory.at(-1)?.player).toBe(2);
      await game.press({ x: 0, y: 0 });
      expect(game.moves()).toEqual([...answered, 'place_ring']);

      await tapUndo(game.undoButton(), 1000);
      expect(game.moves()).toEqual(answered);
      await tapUndo(game.undoButton(), 1080);
      expect(game.moves()).toEqual(answered);
      await tapUndo(game.undoButton(), 1299);
      expect(game.moves()).toEqual(answered);
      await tapUndo(game.undoButton(), 1300);
      expect(game.moves()).toEqual(['place_ring']);
    } finally {
      jest.useRealTimers();
    }
  });

  it('takes back just the landing when Enter is held on Undo', async () => {
    const game = await open('You and a friend');
    const from = { x: 3, y: 4 };
    await game.press(from);
    await game.press({ x: 3, y: 2 });
    const undo = game.undoButton();
    undo.focus();
    // jsdom needs the native button click for an uncancelled Enter.
    const enter = async (repeat: boolean) => {
      expect(undo).toHaveFocus();
      await act(async () => {
        if (fireEvent.keyDown(undo, { key: 'Enter', repeat })) fireEvent.click(undo, { detail: 0 });
      });
    };
    await enter(false);
    expect(game.moves()).toEqual(['place_ring']);
    await enter(true);
    expect(game.moves()).toEqual(['place_ring']);
    expect(game.view().selectedPosition).toEqual(from);
    fireEvent.keyUp(undo, { key: 'Enter' });
    await enter(false);
    expect(game.moves()).toEqual([]);
  });

  it('clears a stack picked by touch without undoing either player’s move', async () => {
    jest.useFakeTimers();
    try {
      const finishMotion = () =>
        act(async () => {
          await jest.advanceTimersByTimeAsync(5500);
        });
      const game = await open('You and a friend');
      const stack = { x: 3, y: 2 };
      const other = { x: 7, y: 7 };
      const clear = () => screen.queryByRole('button', { name: 'Clear selection' });
      await game.press({ x: 3, y: 4 });
      expect(clear()).toBeNull();
      await game.press(stack);
      expect(clear()).toBeNull();

      // A first press on the other player's stack has not placed a ring.
      await finishMotion();
      const history = game.moves();
      await game.press(stack);
      expect(game.view().selectedPosition).toEqual(stack);
      fireEvent.click(screen.getByRole('button', { name: 'Clear selection' }));
      expect(game.moves()).toEqual(history);
      expect(game.view().selectedPosition).toBeUndefined();
      expect(clear()).toBeNull();
      await game.press({ x: 7, y: 6 });
      expect(clear()).toBeNull();
      await game.press(other);

      // A player can also change their mind about moving their own stack.
      await finishMotion();
      const round = game.moves();
      await game.press(stack);
      fireEvent.click(screen.getByRole('button', { name: 'Clear selection' }));
      expect(game.moves()).toEqual(round);
      expect(game.view().selectedPosition).toBeUndefined();
      await game.press(stack);
      await game.press(stack);
      expect(game.moves()).toEqual([...round, 'place_ring']);
      expect(clear()).toBeNull();
    } finally {
      jest.useRealTimers();
    }
  });

  it('keeps the required stack selected if tapped again after Undo', async () => {
    const game = await open('You and a friend');
    const stack = { x: 3, y: 2 };
    const landing = { x: 5, y: 2 };
    await game.press({ x: 3, y: 4 });
    await game.press(stack);
    await game.press({ x: 7, y: 6 });
    await game.press({ x: 7, y: 7 });
    // Place on the existing stack. Only one ring may be added.
    await game.press(stack);
    await game.press(stack);
    await game.press(landing);
    expect(game.engine().getGameState().currentPlayer).toBe(2);

    await act(async () => {
      fireEvent.click(game.undoButton());
    });
    expect(game.engine().getGameState().mustMoveFromStackKey).toBe('3,2');
    expect(game.engine().getPlacementChoice()).toBeNull();
    expect(game.view().selectedPosition).toEqual(stack);
    expect(game.view().validTargets).toContainEqual(landing);
    const history = game.moves();
    await game.press(stack);
    expect(game.moves()).toEqual(history);
    expect(game.view().selectedPosition).toEqual(stack);
    expect(game.view().validTargets).toContainEqual(landing);
    // That tap chose to leave a ring. The next one goes back to a marker.
    await game.press(stack);
    expect(game.view().selectedPosition).toEqual(stack);
    await game.press(landing);
    expect(game.engine().getGameState().board.stacks.get('5,2')?.rings).toEqual([1, 1]);
    expect(game.engine().getGameState().currentPlayer).toBe(2);
  });

  it('drops a question that belonged to the move it takes back', async () => {
    const game = await open('You and a friend');
    await game.press({ x: 3, y: 4 });
    await game.press({ x: 3, y: 2 });
    await act(async () => {
      void game.engine()['interactionHandler'].requestChoice({
        type: 'capture_direction',
        id: 'capture',
        gameId: game.engine().getGameState().id,
        playerNumber: 2,
        prompt: 'Select a landing',
        options: [
          { x: 5, y: 4 },
          { x: 6, y: 4 },
        ].map((landingPosition) => ({
          targetPosition: { x: 4, y: 4 },
          landingPosition,
          capturedCapHeight: 1,
        })),
      });
    });
    expect(game.state().sandboxCaptureChoice).not.toBeNull();
    await act(async () => {
      fireEvent.click(game.undoButton());
    });
    expect(game.state().sandboxCaptureChoice).toBeNull();
    expect(game.state().sandboxChoiceResolverRef.current).toBeNull();
    await game.press({ x: 5, y: 4 });
    expect(game.moves().slice(0, 2)).toEqual(['place_ring', 'move_stack']);
  });

  it.each([{ metaKey: true }, { ctrlKey: true }])(
    'limits Undo to an unobscured result (%j)',
    async (modifier) => {
      jest.spyOn(storage, 'storeGameLocally').mockResolvedValue({ success: true, id: 'x' });
      const game = await open('You and a friend');
      await game.press({ x: 3, y: 4 });
      await game.press({ x: 3, y: 2 });
      const first = game.engine().getGameState().id;
      await act(async () => {
        finish(game.engine(), 2);
        game.state().setSandboxStateVersion((v) => v + 1);
      });
      // Skip the final move and the pause on the last position.
      for (let i = 0; i < 2; i++) {
        fireEvent.keyDown(document.body, { key: ' ' });
        fireEvent.keyUp(document.body, { key: ' ' });
      }
      const result = screen.getByTestId('victory-modal');
      expect(result.closest('[aria-modal="true"]')).toBeInTheDocument();
      fireEvent.keyDown(result, { key: '?' });
      const controls = screen.getByTestId('board-controls-close-button');
      await act(async () => {
        fireEvent.keyDown(controls, { key: 'z', ...modifier });
      });
      expect(game.engine().getGameState().id).toBe(first);
      expect(game.engine().getGameState().gameStatus).toBe('completed');
      fireEvent.click(controls);
      expect(result).toBeInTheDocument();
      await act(async () => {
        fireEvent.keyDown(result, { key: 'z', ...modifier });
      });
      expect(result).not.toBeInTheDocument();
      expect(game.engine().getGameState().gameStatus).toBe('active');
      expect(game.engine().getGameState().id).not.toBe(first);
      expect(game.moves()).toEqual(['place_ring']);
    }
  );

  it.each(['board', 'result'])(
    'keeps the resumed position after Undo while checking a rematch from the %s',
    async (from) => {
      jest.spyOn(storage, 'storeGameLocally').mockResolvedValue({ success: true, id: 'x' });
      const game = await open('You and a friend');
      await game.press({ x: 3, y: 4 });
      await game.press({ x: 3, y: 2 });
      await act(async () => {
        finish(game.engine(), 2);
        game.state().setSandboxStateVersion((v) => v + 1);
      });
      for (let i = 0; i < 2; i++) {
        fireEvent.keyDown(document.body, { key: ' ' });
        fireEvent.keyUp(document.body, { key: ' ' });
      }
      if (from === 'board') fireEvent.click(screen.getByText('See the board'));
      let complete!: () => void;
      jest.mocked(checkOpponents).mockReturnValueOnce(
        new Promise<'service'>((resolve) => {
          complete = () => resolve('service');
        })
      );
      const actions = from === 'board' ? screen : within(screen.getByTestId('victory-modal'));
      fireEvent.click(actions.getByRole('button', { name: 'Play again' }));
      const signal = jest.mocked(checkOpponents).mock.calls.at(-1)?.[4];
      expect(signal?.aborted).toBe(false);
      if (from === 'board') fireEvent.click(game.undoButton());
      else fireEvent.keyDown(screen.getByTestId('victory-modal'), { key: 'z', ctrlKey: true });
      const resumed = game.engine();
      expect(game.moves()).toEqual(['place_ring']);
      await act(async () => complete());
      expect(game.moves()).toEqual(['place_ring']);
      expect(game.engine()).toBe(resumed);
      expect(signal?.aborted).toBe(true);
    }
  );

  it('plays on after a finished game, and saves the new ending as its own game', async () => {
    const store = jest
      .spyOn(storage, 'storeGameLocally')
      .mockResolvedValue({ success: true, id: 'x' });
    const game = await open('You and a friend');
    await game.press({ x: 3, y: 4 });
    await game.press({ x: 3, y: 2 });
    const first = game.engine().getGameState().id;
    await act(async () => {
      finish(game.engine(), 2);
      game.state().setSandboxStateVersion((v) => v + 1);
    });
    expect(store).toHaveBeenCalledTimes(1);

    await act(async () => {
      fireEvent.keyDown(window, { key: 'z', metaKey: true });
    });
    const resumed = game.engine().getGameState();
    expect(resumed.gameStatus).toBe('active');
    expect(resumed.id).not.toBe(first);
    expect(game.engine().getVictoryResult()).toBeNull();
    await game.press({ x: 5, y: 4 });
    await act(async () => {
      finish(game.engine(), 1);
      game.state().setSandboxStateVersion((v) => v + 1);
    });
    expect(store).toHaveBeenCalledTimes(2);
    const [opening, final, moves] = store.mock.calls[1] as unknown as [
      GameState,
      GameState,
      unknown[],
    ];
    expect([opening.id, final.id]).toEqual([resumed.id, resumed.id]);
    expect(opening.moveHistory).toEqual([]);
    expect(moves).toHaveLength(4);
  });

  it.each([
    ['a saved game', false],
    ['a finished game', true],
  ])('opens %s that began with pieces on the board', async (_name, ended) => {
    const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
    const load = jest.spyOn(ClientSandboxEngine.prototype, 'initFromSerializedState');
    const game = await open('You and a friend');
    const start = game.engine().getSerializedState();
    start.board.stacks['0,0'] = {
      position: { x: 0, y: 0 },
      rings: [2],
      controllingPlayer: 2,
      capHeight: 1,
      stackHeight: 1,
    };
    start.players[1].ringsInHand--;
    const interactionHandler = { requestChoice: jest.fn() };
    const saved = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler,
    });
    saved.initFromSerializedState(start, ['human', 'human'], interactionHandler);
    await saved.handleHumanCellClick({ x: 3, y: 4 });
    const opening = saved.getSerializedOpening();
    if (!opening) throw new Error('no opening');
    if (ended) expect(saved.forfeitOnTime(1)).toBe(true);
    load.mockClear();

    await act(async () => {
      modal.mock.calls.at(-1)?.[0].onSelectScenario({
        id: 'custom_1',
        name: 'Saved',
        description: '',
        category: 'custom',
        tags: [],
        boardType: 'square8',
        playerCount: 2,
        createdAt: '2026-01-01T00:00:00Z',
        source: 'custom',
        state: saved.getSerializedState(),
        opening,
      });
    });
    expect(load.mock.calls[0][5]).toBe(opening);
    const state = game.engine().getGameState();
    expect(state.board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(state.gameStatus).toBe('active');
    expect(state.winner).toBeUndefined();
    if (ended) return;

    await act(async () => {
      fireEvent.click(game.undoButton());
    });
    expect(game.moves()).toEqual([]);
    expect([...game.engine().getGameState().board.stacks.keys()]).toEqual(['0,0']);
  });

  // Two rings of player 2 are in the row where player 1 plays: 2,3 and 4,3.
  describe.each([
    ['after placing a ring', 'movement', [0]],
    ['with a capture on offer after a move', 'capture', [0, 1]],
    ['between two captures', 'chain_capture', [0, 3]],
  ] as const)('a game for two that is lost on time %s', (_name, phase, columns) => {
    it.each([
      ['a save with its opening', true],
      ['an older save', false],
    ])('goes on with the same turn when it is opened again: %s', async (_save, withOpening) => {
      const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
      const game = await open('You and a friend');
      const start = game.engine().getSerializedState();
      for (const x of [2, 4]) {
        start.board.stacks[`${x},3`] = {
          position: { x, y: 3 },
          rings: [2],
          controllingPlayer: 2,
          capHeight: 1,
          stackHeight: 1,
        };
        start.players[1].ringsInHand--;
      }
      const interactionHandler = { requestChoice: jest.fn() };
      const saved = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
        interactionHandler,
      });
      saved.initFromSerializedState(start, ['human', 'human'], interactionHandler);
      for (const x of columns) await saved.handleHumanCellClick({ x, y: 3 });

      const position = (engine: ClientSandboxEngine) => {
        const state = engine.getGameState();
        return {
          status: state.gameStatus,
          winner: state.winner,
          phase: state.currentPhase,
          player: state.currentPlayer,
          stacks: state.board.stacks,
          hands: state.players.map((p) => p.ringsInHand),
          played: state.moveHistory.map((m) => m.type),
          next: engine
            .getValidMoves(state.currentPlayer)
            .map(({ type, from, to }) => [type, from, to]),
        };
      };
      const before = position(saved);
      expect(before).toMatchObject({ status: 'active', phase, player: 1 });
      const undoIndex = saved.getUndoIndex();
      expect(saved.forfeitOnTime(1)).toBe(true);
      const opening = withOpening ? saved.getSerializedOpening() : null;
      expect(opening !== null).toBe(withOpening);

      await act(async () => {
        modal.mock.calls.at(-1)?.[0].onSelectScenario({
          id: 'custom_1',
          name: 'Saved',
          description: '',
          category: 'custom',
          tags: [],
          boardType: 'square8',
          playerCount: 2,
          createdAt: '2026-01-01T00:00:00Z',
          source: 'custom',
          state: saved.getSerializedState(),
          ...(opening && { opening }),
        });
      });
      expect(position(game.engine())).toEqual(before);
      if (withOpening) {
        expect(game.engine().getUndoIndex()).toBe(undoIndex);
        expect(game.engine().getPlaybackUntil(undoIndex ?? -1)).not.toBeNull();
        expect(game.undoButton()).toBeEnabled();
      } else {
        // A custom position cannot be recreated from an empty board.
        expect(game.engine().getStateAtMoveIndex(0)).toBeNull();
        expect(game.undoButton()).toBeDisabled();
        expect(game.engine().getUndoIndex()).toBeNull();
      }
      if (phase === 'chain_capture') {
        const previous = game.engine();
        const chain = previous.getChainCaptureContextForCurrentPlayer();
        if (!chain) throw new Error('expected the next capture');
        const landing = chain.landings[0];
        expect(game.view().validTargets).toContainEqual(landing);

        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
        });
        expect(game.engine()).not.toBe(previous);
        expect(position(game.engine())).toEqual(before);
        expect(game.view().selectedPosition).toEqual(chain.from);
        expect(game.view().validTargets).toContainEqual(landing);
        await game.press(landing);
        expect(game.moves()[before.played.length]).toBe('continue_capture_segment');
        expect(game.engine().getGameState().board.stacks.has(`${landing.x},${landing.y}`)).toBe(
          true
        );
        return;
      }
      if (phase !== 'movement') return;

      // The ring for this turn is on the board already, so this press places no other.
      await game.press({ x: 5, y: 1 });
      expect(position(game.engine())).toEqual(before);

      // The placed stack is already selected. Picking it again could add a ring.
      expect(game.view().selectedPosition).toEqual({ x: 0, y: 3 });
      expect(game.view().validTargets).toContainEqual({ x: 0, y: 1 });
      await game.press({ x: 0, y: 1 });
      expect(game.moves().slice(0, 2)).toEqual(['place_ring', 'move_stack']);
      expect(game.engine().getGameState().board.stacks.get('0,1')?.rings).toEqual([1]);
    });
  });

  it('changes the look from inside a game', async () => {
    const game = await open('You and a friend');
    await game.press({ x: 3, y: 4 });
    fireEvent.click(screen.getByRole('button', { name: 'Theme and settings' }));
    fireEvent.click(screen.getByRole('radio', { name: 'Poster' }));
    expect(document.documentElement.dataset.look).toBe('poster');
    expect(game.moves()).toEqual(['place_ring']);
  });
});

describe('two computers', () => {
  // The same game every time: a long chain of captures takes as long as several turns.
  beforeEach(() => {
    jest.spyOn(rng, 'generateGameSeed').mockReturnValue(1);
    jest.useFakeTimers();
  });
  afterEach(() => {
    localStorage.removeItem('ringrift_sandbox_sidebar_show_advanced');
    localStorage.removeItem(CUSTOM_SCENARIOS_STORAGE_KEY);
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  const pass = async (ms: number) => {
    for (let at = 0; at < ms; at += 100)
      await act(async () => {
        await jest.advanceTimersByTimeAsync(100);
      });
  };

  it.each(['Save', 'Cancel', 'Pause first'] as const)(
    'keeps a watched position in place while naming it (%s)',
    async (action) => {
      const game = await open('Two computers');
      const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
      if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText('More'));
      // Open while the displayed board is still catching up to the move.
      for (let i = 0; i < 60 && !game.view().pendingAnimation?.from; i++) await pass(100);
      expect(game.view().pendingAnimation?.from).toBeDefined();
      expect(game.view().boardState.stacks).not.toEqual(game.engine().getGameState().board.stacks);
      if (action === 'Pause first') fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
      const position = game.engine().getSerializedState();
      const moves = game.moves();
      fireEvent.click(within(panel).getByRole('button', { name: 'Save latest position' }));
      expect(game.view().boardState.stacks).toEqual(game.engine().getGameState().board.stacks);
      fireEvent.change(screen.getByPlaceholderText('My saved game'), {
        target: { value: 'Watched move' },
      });
      await pass(5000);
      expect(game.moves()).toEqual(moves);
      expect(screen.getByText('Move 4 · Player 2 · Ring placement')).toBeVisible();
      expect(game.view().boardState.stacks).toEqual(game.engine().getGameState().board.stacks);
      fireEvent.click(screen.getByRole('button', { name: action === 'Save' ? 'Save' : 'Cancel' }));
      if (action === 'Save') {
        const [saved] = loadCustomScenarios();
        expect(saved.state.board.stacks).toEqual(position.board.stacks);
        expect(saved.state.moveHistory).toHaveLength(moves.length);
      }
      await pass(3000);
      if (action === 'Pause first') expect(game.moves()).toEqual(moves);
      else expect(game.moves().length).toBeGreaterThan(moves.length);
    }
  );

  it('waits while browsing saved positions and resumes when the picker closes', async () => {
    const game = await open('Two computers');
    const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
    if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText('More'));
    await pass(2500);
    const before = game.moves();
    expect(before.length).toBeGreaterThan(0);
    fireEvent.click(within(panel).getByRole('button', { name: 'Load a position' }));
    await pass(5000);
    expect(game.moves()).toEqual(before);
    const dialog = screen.getByRole('dialog', { name: 'Load Scenario' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
    await pass(3000);
    expect(game.moves().length).toBeGreaterThan(before.length);
  });

  it.each(['cancel', 'decline', 'paused', 'replace', 'browse'] as const)(
    'holds the watched board through an opponent check when loading a position (%s)',
    async (result) => {
      const game = await open('Two computers');
      const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
      if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText('More'));
      await pass(2500);
      if (result === 'paused') fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
      const previous = game.engine();
      const moves = game.moves();
      const turn = jest.spyOn(previous, 'maybeRunAITurn');
      saveCurrentGameState(previous.getGameState(), {
        name: 'Watched position',
        opening: previous.getSerializedOpening(),
      });
      fireEvent.click(within(panel).getByRole('button', { name: 'Load a position' }));
      fireEvent.click(await screen.findByText(/My Scenarios/));

      let finish!: () => void;
      jest.mocked(checkOpponents).mockReturnValueOnce(
        new Promise<'local_heuristic' | null>((resolve) => {
          finish = () => resolve(result === 'decline' ? null : 'local_heuristic');
        })
      );
      fireEvent.click(screen.getByRole('button', { name: 'Load' }));
      await pass(5000);
      const cancel = screen.getByRole('button', { name: 'Cancel check' });
      expect(game.engine()).toBe(previous);
      expect(game.moves()).toEqual(moves);
      expect(turn).not.toHaveBeenCalled();
      expect(screen.queryByRole('button', { name: 'Next move' })).toBeNull();

      // A late success must not replace a cancelled game or start a second loop.
      if (result === 'cancel' || result === 'paused') fireEvent.click(cancel);
      if (result === 'browse')
        fireEvent.click(within(panel).getByRole('button', { name: 'Load a position' }));
      await act(async () => finish());
      await pass(500);
      expect(screen.queryByRole('button', { name: 'Cancel check' })).toBeNull();
      if (result === 'browse') {
        const dialog = screen.getByRole('dialog', { name: 'Load Scenario' });
        expect(game.engine() === previous).toBe(true);
        expect(game.moves()).toEqual(moves);
        fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }));
        await pass(500);
      }
      if (result === 'replace') {
        const replacement = game.engine();
        expect(replacement).not.toBe(previous);
        expect(replacement.getGameState().players[0].type).toBe('human');
        await pass(3000);
        expect(game.moves().length).toBeGreaterThan(moves.length);
        expect(replacement.getGameState().currentPlayer).toBe(1);
        expect(turn).not.toHaveBeenCalled();
        return;
      }
      expect(game.engine()).toBe(previous);
      if (result === 'paused') {
        expect(game.moves()).toEqual(moves);
        expect(screen.getByRole('button', { name: 'Next move' })).toBeEnabled();
      } else {
        expect(turn).toHaveBeenCalledTimes(1);
        expect(game.moves().length).toBeGreaterThan(moves.length);
      }
    }
  );

  it('pauses, steps one move at a time and plays on', async () => {
    const turn = jest.spyOn(ClientSandboxEngine.prototype, 'maybeRunAITurn');
    const game = await open('Two computers');
    const seats: LocalPlayerType[] = ['ai', 'ai'];
    expect(
      game
        .engine()
        .getGameState()
        .players.map((p) => p.type)
    ).toEqual(seats);
    expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull();
    await pass(3000);
    // One move a second at the normal speed.
    expect(turn.mock.calls.length).toBeGreaterThanOrEqual(2);
    expect(turn.mock.calls.length).toBeLessThanOrEqual(4);

    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    const held = turn.mock.calls.length;
    expect(screen.getByText(/^Paus(ed|ing after this turn)$/)).toBeInTheDocument();
    await pass(20000);
    expect(turn).toHaveBeenCalledTimes(held);
    expect(screen.getByText('Paused')).toBeInTheDocument();
    expect(game.state().sandboxStallWarning).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Next move' }));
    await pass(5000);
    expect(turn).toHaveBeenCalledTimes(held + 1);

    fireEvent.click(screen.getByRole('button', { name: 'Fast' }));
    fireEvent.click(screen.getByRole('button', { name: 'Play' }));
    await pass(3000);
    expect(turn.mock.calls.length).toBeGreaterThan(held + 1);
  });

  it('plays the same game in less than half the time at the fast speed', async () => {
    const turn = jest.spyOn(ClientSandboxEngine.prototype, 'maybeRunAITurn');
    const watch = async (speed: 'Normal' | 'Fast') => {
      turn.mockClear();
      const game = await open('Two computers');
      fireEvent.click(screen.getByRole('button', { name: speed }));
      let ms = 0;
      for (; turn.mock.calls.length < 9 && ms < 60000; ms += 50)
        await act(async () => {
          await jest.advanceTimersByTimeAsync(50);
        });
      const moves = game.moves();
      cleanup();
      return { ms, moves };
    };
    const normal = await watch('Normal');
    const fast = await watch('Fast');
    expect(fast.moves.length).toBeGreaterThan(8);
    expect(fast.moves).toEqual(normal.moves);
    expect(fast.ms).toBeLessThan(normal.ms / 2);
  });
});
