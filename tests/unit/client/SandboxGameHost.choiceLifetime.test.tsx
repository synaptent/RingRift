import { readFileSync } from 'node:fs';
import { basename, resolve } from 'node:path';
import {
  loadVectorScenarios,
  loadCuratedScenarios,
} from '../../../src/client/sandbox/scenarioLoader';
import { CLASSIC_POSITION_NOTE } from '../../../src/client/sandbox/scenarioRules';
import { logSandboxScenarioLoaded } from '../../../src/client/sandbox/sandboxRulesUxTelemetry';
import React from 'react';
import { toast } from 'react-hot-toast';
import { getSquareCell } from './SandboxGameHost.testUtils';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { gameApi } from '../../../src/client/services/api';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { MemoryRouter, useNavigate, Route, Routes } from 'react-router-dom';
import { addCornerClaim } from '../../helpers/territoryChoices';
import { setUpSoleJump } from '../../helpers/soleJump';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as lifecycle from '../../../src/client/hooks/useSandboxGameLifecycle';
import * as interactions from '../../../src/client/hooks/useSandboxInteractions';
import * as clock from '../../../src/client/hooks/useSandboxClock';
import * as board from '../../../src/client/components/sandbox/SandboxBoardSection';
import * as sidebar from '../../../src/client/components/sandbox/SandboxGameTools';
import { addMarker, addStack, createTestMove } from '../../utils/fixtures';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { GameState, Move, PlayerChoice } from '../../../src/shared/types/game';
import * as picker from '../../../src/client/components/ScenarioPickerModal';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { fingerprintGameState } from '../../../src/shared/engine/core';
import { serializeGameNotation } from '../../../src/shared/engine/gameNotation';

let mockSignedIn = false;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: mockSignedIn ? { id: 'test-player' } : null }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn(),
}));
jest.mock('../../../src/client/hooks/useSandboxAIServiceStatus', () => ({
  useSandboxAIServiceStatus: () => ({ state: {}, actions: { resetForNewGame: jest.fn() } }),
}));
jest.mock('../../../src/client/hooks/useSandboxEvaluation', () => ({
  useSandboxEvaluation: () => ({
    evaluationHistory: [],
    requestEvaluation: jest.fn(),
    clearHistory: jest.fn(),
  }),
}));
jest.mock('../../../src/client/hooks/useSandboxPersistence', () => ({
  ...jest.requireActual('../../../src/client/hooks/useSandboxPersistence'),
  useSandboxPersistence: () => ({ initialGameStateRef: { current: null }, syncState: {} }),
}));
jest.mock('../../../src/client/sandbox/sandboxRulesUxTelemetry', () => ({
  logSandboxScenarioLoaded: jest.fn(),
  logSandboxScenarioCompleted: jest.fn(),
}));

const stack = { x: 5, y: 4 };
const cell = { x: 3, y: 2 };

function setup(numPlayers = 2, renderBoard = false, rulesSnippet?: string) {
  jest.mocked(checkOpponents).mockReset().mockResolvedValue('service');
  const lifetime = jest.spyOn(lifecycle, 'useSandboxGameLifecycle');
  const interact = jest.spyOn(interactions, 'useSandboxInteractions');
  const surface = jest.spyOn(board, 'SandboxBoardSection');
  if (!renderBoard) surface.mockReturnValue(null);
  const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
  const readClock = clock.useSandboxClock;
  let flagged = false;
  jest.spyOn(clock, 'useSandboxClock').mockImplementation((...args) => {
    const value = readClock(...args);
    return flagged ? { ...value, flaggedPlayer: 1 } : value;
  });

  let navigate!: ReturnType<typeof useNavigate>;
  let state!: ReturnType<typeof useSandbox>;
  function Host(): React.ReactElement {
    state = useSandbox();
    navigate = useNavigate();
    return (
      <Routes>
        <Route path="/sandbox" element={<SandboxGameHost />} />
        <Route path="/help" element={null} />
      </Routes>
    );
  }
  render(
    <MemoryRouter initialEntries={['/sandbox']}>
      <SandboxProvider>
        <Host />
      </SandboxProvider>
    </MemoryRouter>
  );
  const actions = () =>
    (lifetime.mock.results.at(-1)?.value as ReturnType<typeof lifecycle.useSandboxGameLifecycle>)
      .actions;
  const resolver = () => interact.mock.calls.at(-1)?.[0].choiceResolverRef.current;
  const view = () => {
    const props = surface.mock.calls.at(-1)?.[0];
    if (!props) throw new Error('No board');
    return props;
  };
  const engine = () => {
    if (!state.sandboxEngine) throw new Error('No engine');
    return state.sandboxEngine;
  };
  function start() {
    act(() => actions().startLocalGame(state.config));
  }
  act(() => state.setSandboxMode('debug'));
  act(() =>
    state.setConfig({
      ...state.config,
      boardType: 'square8',
      numPlayers,
      playerTypes: ['human', 'human', 'human', 'human'],
      // Stacks leave only markers, so that a sole landing is one move.
      rules: { level: 'simple' },
    })
  );
  start();

  // Drive a synthetic human request through the exact handler installed by the host.
  function request() {
    const old = engine();
    const answered = jest.fn();
    act(() => {
      void old['interactionHandler']
        .requestChoice({
          type: 'capture_direction',
          id: 'capture',
          gameId: old.getGameState().id,
          playerNumber: 1,
          prompt: 'Select a landing',
          options: [stack, cell].map((landingPosition) => ({
            targetPosition: { x: 4, y: 3 },
            landingPosition,
            capturedCapHeight: 1,
          })),
        })
        .then(answered);
    });
    expect(state.sandboxCaptureTargets).toEqual([stack, cell]);
    expect(typeof resolver()).toBe('function');
    return answered;
  }

  async function restore(
    withPayment = true,
    saved?: GameState,
    opening?: GameState,
    source: 'custom' | 'curated' | 'vector' = 'custom'
  ) {
    const position = saved ?? engine().getGameState();
    if (withPayment) {
      position.currentPhase = 'territory_processing';
      position.board.collapsedSpaces.set('3,2', 1);
      position.players[0].territorySpaces = 1;
      position.players[0].ringsInHand -= 2;
      position.board.stacks.set('5,4', {
        position: stack,
        rings: [1, 1],
        controllingPlayer: 1,
        stackHeight: 2,
        capHeight: 2,
      });
      position.moveHistory = [
        {
          type: 'choose_territory_option',
          id: 'claim',
          player: 1,
          moveNumber: 1,
          thinkTime: 0,
          timestamp: new Date(),
          to: cell,
          disconnectedRegions: [{ spaces: [cell], controllingPlayer: 1, isDisconnected: true }],
        },
      ];
    }
    const select = modal.mock.calls.at(-1)?.[0].onSelectScenario;
    if (!select) throw new Error('No scenario picker');
    await act(async () => {
      await select({
        id: withPayment ? 'payment' : 'practice',
        name: 'Territory',
        description: 'Synthetic',
        ...(rulesSnippet && { onboarding: true, rulesSnippet }),
        category: 'custom',
        tags: [],
        boardType: 'square8',
        playerCount: numPlayers,
        createdAt: '2026-01-01T00:00:00Z',
        source,
        ...(saved && source === 'custom' && { keepSeats: true }),
        ...(opening && { opening: serializeGameState(opening) }),
        state: serializeGameState(position),
      });
    });
    if (withPayment) expect(state.sandboxPendingChoice?.type).toBe('ring_elimination');
    else expect(state.sandboxPendingChoice).toBeNull();
  }
  async function finishOnTime(first: ReturnType<typeof engine>) {
    jest.useFakeTimers();
    try {
      act(() => {
        expect(first.forfeitOnTime(first.getGameState().currentPlayer)).toBe(true);
        state.setSandboxStateVersion((v) => v + 1);
      });
      // Finish any board animation before using the result dialog.
      return within(await screen.findByTestId('victory-modal', {}, { timeout: 6000 }));
    } finally {
      jest.useRealTimers();
    }
  }
  function flag() {
    flagged = true;
    act(() => state.setSandboxStateVersion((v) => v + 1));
  }
  async function visit(path: string) {
    await act(async () => {
      await navigate(path);
    });
  }
  // A game that came from a saved position can go back to it.
  const fromScenario = () => screen.queryByRole('button', { name: 'Reset' }) !== null;
  const changeSetup = () => fireEvent.click(screen.getByRole('button', { name: 'Change setup' }));
  return {
    visit,
    fromScenario,
    changeSetup,
    state: () => state,
    actions,
    engine,
    view,
    resolver,
    start,
    request,
    restore,
    finishOnTime,
    flag,
  };
}

function heldReplay() {
  mockSignedIn = true;
  const createdAt = '2026-01-01T00:00:00Z';
  const row = {
    id: 'old',
    boardType: 'hex8',
    status: 'completed',
    playerCount: 2,
    maxPlayers: 2,
    moveCount: 0,
    createdAt,
  } as const;
  jest.spyOn(gameApi, 'getUserGames').mockResolvedValue({
    games: [row],
    pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
  });
  // Resolve even if the transport ignores cancellation.
  let finish!: () => void;
  const held = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const history = jest.spyOn(gameApi, 'getGameHistory').mockImplementation(async () => {
    await held;
    return {
      gameId: row.id,
      totalMoves: 0,
      moves: [],
      result: { reason: 'timeout', winner: 2 },
    };
  });
  jest.spyOn(gameApi, 'getGameDetails').mockImplementation(async () => {
    await held;
    return {
      ...row,
      updatedAt: createdAt,
      isRated: false,
      allowSpectators: false,
      players: ['a', 'b'].map((id) => ({ id, username: id, rating: 1200 })),
    };
  });
  return {
    finish,
    async open() {
      if (!screen.queryByText('Game Replay')) {
        fireEvent.click(screen.getByText('More'));
        fireEvent(screen.getByTestId('sandbox-advanced-sidebar-panels'), new Event('toggle'));
      }
      await act(async () => {
        fireEvent.click(screen.getByText('Game Replay'));
      });
      fireEvent.click(screen.getByText('old'));
      return history.mock.calls[0][1];
    },
  };
}

describe('sandbox choice lifetime across game boundaries', () => {
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
    mockSignedIn = false;
  });

  const tapSameSpot = (button: Element, time: number) =>
    act(async () => {
      for (const type of ['pointerdown', 'click']) {
        const event = new MouseEvent(type, {
          bubbles: true,
          cancelable: true,
          detail: 1,
          clientX: 329,
          clientY: 362,
        });
        Object.defineProperty(event, 'timeStamp', { value: time });
        fireEvent(button, event);
      }
    });

  it('keeps help through a clock tick but retires it when a move changes the instruction', async () => {
    jest.useFakeTimers();
    const game = setup(2, true);
    const open = (name: string) => {
      fireEvent.click(screen.getByTestId('turn-guide-help'));
      return screen.getByRole('dialog', { name });
    };
    const play = (x: number) =>
      act(async () => {
        fireEvent.click(getSquareCell(x, 0));
      });
    const placement = open('Placing rings');
    await act(() => jest.advanceTimersByTimeAsync(1200));
    expect(placement).toBeVisible();
    await play(0);
    expect(game.engine().getGameState().currentPhase).toBe('movement');
    expect(placement).not.toBeInTheDocument();

    const moving = open('Moving a stack');
    await play(1);
    expect(game.engine().getGameState().currentPlayer).toBe(2);
    expect(moving).not.toBeInTheDocument();

    const reply = open('Placing rings');
    await act(() => jest.advanceTimersByTimeAsync(2400));
    expect(reply).toBeVisible();
    await play(3);
    expect(game.engine().getGameState().currentPhase).toBe('movement');
    expect(reply).not.toBeInTheDocument();
  });

  it('keeps board controls open when Close overlaps the help button', async () => {
    setup(2, true);
    await tapSameSpot(screen.getByTestId('board-controls-button'), 1000);
    const close = screen.getByTestId('board-controls-close-button');
    await tapSameSpot(close, 1080);
    expect(close.isConnected).toBe(true);
    await tapSameSpot(close, 1420);
    expect(close.isConnected).toBe(false);
  });

  it.each(['Cancel', 'Place', 'backdrop'])(
    'keeps a second tap on %s in the ring chooser off the board',
    async (action) => {
      const game = setup(2, true);
      const history = () => game.engine().getGameState().moveHistory;
      const space = (x: number, y: number) => {
        const cell = screen
          .getByTestId('board-view')
          .querySelector(`button[data-x="${x}"][data-y="${y}"]`);
        if (!cell) throw new Error('Missing board space');
        return cell;
      };
      fireEvent.contextMenu(space(3, 3));
      const overlay = screen.getByTestId('ring-placement-count-overlay');
      await tapSameSpot(
        action === 'backdrop' ? overlay : screen.getByRole('button', { name: action }),
        1000
      );
      expect(overlay.isConnected).toBe(false);
      const placed = action === 'Place';
      expect(history()).toHaveLength(placed ? 1 : 0);
      if (placed)
        expect(history()[0]).toMatchObject({
          type: 'place_ring',
          placementCount: 2,
          to: { x: 3, y: 3 },
        });
      // On a short phone the Place button uncovers a legal diagonal landing.
      const exposed = () => space(placed ? 7 : 5, 7);
      await tapSameSpot(exposed(), 1080);
      expect(history()).toHaveLength(placed ? 1 : 0);
      await tapSameSpot(exposed(), 1420);
      expect(history()[placed ? 1 : 0]).toMatchObject({
        type: placed ? 'move_stack' : 'place_ring',
        to: { x: placed ? 7 : 5, y: 7 },
      });
    }
  );

  it('does not let a finger held across a move place the next player’s ring', async () => {
    jest.useFakeTimers();
    const game = setup(2, true);
    const state = () => game.engine().getGameState();
    const space = (x: number, y = 0) => {
      const button = screen
        .getByTestId('board-view')
        .querySelector(`button[data-x="${x}"][data-y="${y}"]`);
      if (!button) throw new Error('Missing board space');
      return button;
    };
    const play = (x: number, y = 0) =>
      act(async () => {
        fireEvent.click(space(x, y));
      });
    const wait = (ms: number) => act(() => jest.advanceTimersByTimeAsync(ms));
    await play(0);
    await play(1);
    await wait(2400);
    await play(0, 2);
    await play(1, 2);
    await wait(2400);
    // A finger rests on the destination while another input completes the move.
    await play(1);
    const hold = () => fireEvent.touchStart(space(2), { touches: [{ clientX: 20, clientY: 20 }] });
    hold();
    await play(2);
    expect(state()).toMatchObject({ currentPlayer: 2, currentPhase: 'ring_placement' });
    const count = state().moveHistory.length;
    await wait(750);
    fireEvent.touchEnd(space(2));
    expect(state().moveHistory).toHaveLength(count);
    await wait(1800);
    hold();
    await wait(750);
    fireEvent.touchEnd(space(2));
    expect(state().moveHistory).toHaveLength(count + 1);
    expect(state().moveHistory.at(-1)).toMatchObject({
      type: 'place_ring',
      player: 2,
      placementCount: 1,
    });
  });

  it('says which practice positions use the classic rules', async () => {
    const game = setup(2, true, 'Close the square along the top edge.');
    await game.restore(false);
    expect(screen.getByText('Scenario: Territory')).toBeVisible();
    expect(screen.queryByText(CLASSIC_POSITION_NOTE)).toBeNull();

    const { rulesOptions: _, ...classic } = game.engine().getGameState();
    await game.restore(false, classic);
    expect(screen.getByText(CLASSIC_POSITION_NOTE)).toBeVisible();
  });

  it('keeps the exercise and Reset on return without reloading the board or repeating the lesson event', async () => {
    const lesson = 'Close the square along the top edge.';
    const game = setup(2, true, lesson);
    jest.mocked(logSandboxScenarioLoaded).mockClear();
    await game.restore(false, undefined, undefined, 'curated');
    const exercise = game.engine();
    expect(screen.getByText(lesson)).toBeVisible();
    await game.visit('/help');
    await game.visit('/sandbox');
    expect(game.engine()).toBe(exercise);
    expect(screen.getByText(lesson)).toBeVisible();
    expect(logSandboxScenarioLoaded).toHaveBeenCalledTimes(1);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
    });
    expect(game.engine()).not.toBe(exercise);
    expect(screen.getByText(lesson)).toBeVisible();
    expect(logSandboxScenarioLoaded).toHaveBeenCalledTimes(2);
    const result = await game.finishOnTime(game.engine());
    await act(async () => {
      fireEvent.click(result.getByRole('button', { name: 'Play again' }));
    });
    await game.visit('/help');
    await game.visit('/sandbox');
    expect(screen.queryByText(lesson)).toBeNull();
    expect(game.fromScenario()).toBe(false);
  });

  it('shows a saved position name only with its own board', async () => {
    const { open, finish } = heldReplay();
    const game = setup(2, true);
    await game.restore(false);
    const title = 'Scenario: Territory';
    expect(screen.getByText(title)).toBeVisible();
    await open();
    expect(screen.getByText(title)).toBeVisible();
    await act(async () => finish());
    expect(game.view().boardState.type).toBe('hex8');
    expect(screen.queryByText(title)).toBeNull();

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Exit Replay' }));
    });
    expect(game.view().boardState.type).toBe('square8');
    expect(screen.getByText(title)).toBeVisible();
  });

  it('keeps the practice lesson with its original board across replay', async () => {
    const { open, finish } = heldReplay();
    const lesson = 'Close the square along the top edge.';
    const game = setup(2, true, lesson);
    await game.restore(false);
    const original = game.engine();
    await open();
    expect(screen.getByText(lesson)).toBeVisible();
    await act(async () => finish());
    expect(game.view().boardState.type).toBe('hex8');
    expect(screen.queryByText(lesson)).toBeNull();
    expect(screen.queryByText('Scenario: Territory')).toBeNull();

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Exit Replay' }));
    });
    expect(game.engine()).toBe(original);
    expect(game.view().boardState.type).toBe('square8');
    expect(screen.getByText(lesson)).toBeVisible();
    expect(game.fromScenario()).toBe(true);
  });

  it.each([
    ['Reset', 'pending'],
    ['Reset', 'loaded'],
    ['Play again', 'pending'],
    ['Play again', 'loaded'],
  ] as const)('preserves the new sandbox on %s with a %s recording', async (action, when) => {
    const { open, finish } = heldReplay();
    const game = setup(2, true);
    if (action === 'Reset') await game.restore(false);
    const first = game.engine();
    const signal = await open();
    expect(signal).toBeDefined();
    if (when === 'loaded') {
      await act(async () => finish());
      expect(game.view().boardState.type).toBe('hex8');
    } else {
      expect(signal?.aborted).toBe(false);
    }

    if (action === 'Play again') await game.finishOnTime(first);
    // A live timeout retires the download before the rematch check.
    // A rejected Reset on a still-active board leaves it pending.
    if (when === 'pending') expect(signal?.aborted).toBe(action === 'Play again');
    const replace = async () => {
      await act(async () => {
        const area = action === 'Play again' ? within(screen.getByTestId('victory-modal')) : screen;
        fireEvent.click(area.getByRole('button', { name: action }));
      });
    };
    jest.mocked(checkOpponents).mockResolvedValueOnce(null);
    await replace();
    expect(game.engine()).toBe(first);
    expect(game.view().boardState.type).toBe(when === 'loaded' ? 'hex8' : 'square8');
    if (when === 'pending') expect(signal?.aborted).toBe(action === 'Play again');
    await replace();
    expect(game.engine()).not.toBe(first);
    await act(async () => finish());
    expect(game.view().boardState.type).toBe('square8');
    expect(game.view().isInReplayMode).toBe(false);
    if (when === 'pending') expect(signal?.aborted).toBe(true);
    await act(async () => {
      fireEvent.click(getSquareCell(cell.x, cell.y));
    });
    expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
  });

  it('lets a restored territory be declined exactly once without claiming or paying', async () => {
    const game = setup(2, true);
    const position = game.engine().getGameState();
    position.currentPhase = 'territory_processing';
    addCornerClaim(position);
    await game.restore(false, position);
    const engine = game.engine();
    expect(engine.getValidMoves(1).map((m) => m.type)).toEqual(
      expect.arrayContaining(['choose_territory_option', 'skip_territory_processing'])
    );
    const submit = jest.spyOn(engine, 'applyCanonicalMove');
    const button = screen.getByTestId('sandbox-skip-territory-button');
    await act(async () => {
      fireEvent.click(button);
      fireEvent.click(button);
    });
    expect(submit).toHaveBeenCalledTimes(1);
    const after = engine.getGameState();
    expect(after.moveHistory.slice(1).map((m) => m.type)).toEqual(['skip_territory_processing']);
    expect(after.board.stacks.get('4,4')?.capHeight).toBe(1);
    expect(after.board.collapsedSpaces.size).toBe(0);
    expect(after.currentPlayer).toBe(2);
    expect(screen.queryByTestId('sandbox-skip-territory-button')).not.toBeInTheDocument();
  });

  it('highlights the legal corner of a restored territory without cached regions', async () => {
    const game = setup(2, true);
    const position = game.engine().getGameState();
    position.currentPhase = 'territory_processing';
    addCornerClaim(position);
    expect(position.board.territories.size).toBe(0);
    await game.restore(false, position);
    expect(game.view().validTargets).toEqual([{ x: 7, y: 0 }]);
    expect(getSquareCell(7, 0)).toHaveAccessibleName(/Territory region option/);
    expect(screen.getByTestId('turn-guide')).toHaveTextContent('You can claim an area');
    expect(game.state().sandboxPendingChoice).toBeNull();
  });

  it('never offers a restored territory decline during mandatory payment', async () => {
    const game = setup(2, true);
    await game.restore();
    expect(
      game
        .engine()
        .getValidMoves(1)
        .map((m) => m.type)
    ).toContain('eliminate_rings_from_stack');
    expect(screen.queryByTestId('sandbox-skip-territory-button')).not.toBeInTheDocument();
  });

  it('only the returned page starts the AI after a synthetic cross-route choice', async () => {
    jest.useFakeTimers();
    const game = setup();
    const engine = game.engine();
    let finish!: () => void;
    const hold = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const next = engine.getGameState();
    const aiState = {
      ...next,
      currentPlayer: 2,
      players: next.players.map((p) => (p.playerNumber === 2 ? { ...p, type: 'ai' as const } : p)),
    };
    const ai = jest.spyOn(engine, 'maybeRunAITurn').mockImplementation(async () => {
      await hold;
      jest.spyOn(engine, 'getGameState').mockReturnValue(next);
    });
    const answer = jest.fn();
    jest.spyOn(engine, 'handleHumanCellClick').mockImplementationOnce(async () => {
      const response = await engine['interactionHandler'].requestChoice({
        type: 'capture_direction',
        id: 'cross-route',
        gameId: next.id,
        playerNumber: 1,
        prompt: 'Select',
        options: [stack, cell].map((landingPosition) => ({
          targetPosition: { x: 4, y: 3 },
          landingPosition,
          capturedCapHeight: 1,
        })),
      });
      answer(response);
      jest.spyOn(engine, 'getGameState').mockReturnValue(aiState);
    });
    try {
      act(() => {
        game.view().onCellClick(stack);
      });
      expect(game.state().sandboxCaptureTargets).toEqual([stack, cell]);
      await game.visit('/help');
      await game.visit('/sandbox');
      expect(game.engine()).toBe(engine);
      await act(async () => {
        game.view().onCellClick(cell);
      });
      expect(answer).toHaveBeenCalledTimes(1);
      await act(async () => {
        await jest.advanceTimersByTimeAsync(25);
      });
      expect(ai).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId('player-panel-2')).toHaveAttribute('aria-current', 'true');
    } finally {
      await act(async () => {
        finish();
        await jest.advanceTimersByTimeAsync(200);
      });
      jest.useRealTimers();
    }
  });

  // Clicks outside act(): it would let the engine finish before React draws.
  it.each([
    ['line reward', 'Take all of it for free'],
    ['declined territory', 'sandbox-skip-territory-button'],
    ['dialog', 'Line of 1'],
  ])(
    'shows the board and starts the AI after a %s answered on return from Help',
    async (kind, name) => {
      const game = setup();
      const engine = game.engine();
      const next = engine.getGameState();
      const base = { id: 'button', gameId: next.id, playerNumber: 1, prompt: 'Select' };
      const choice: PlayerChoice =
        kind === 'line reward'
          ? {
              ...base,
              type: 'line_reward_option',
              options: [
                'option_1_collapse_all_and_eliminate',
                'option_2_min_collapse_no_elimination',
              ],
            }
          : kind === 'dialog'
            ? {
                ...base,
                type: 'line_order',
                options: [stack, cell].map((pos, i) => ({
                  lineId: String(i),
                  markerPositions: [pos],
                  moveId: 'line-' + i,
                })),
              }
            : {
                ...base,
                type: 'region_order',
                options: [
                  { regionId: '0', size: 1, representativePosition: stack, moveId: 'region-0' },
                  { regionId: 'skip', size: 0, representativePosition: stack, moveId: 'skip' },
                ],
              };
      const aiState = {
        ...next,
        currentPlayer: 2,
        players: next.players.map((p) =>
          p.playerNumber === 2 ? { ...p, type: 'ai' as const } : p
        ),
      };
      let finish!: () => void;
      const hold = new Promise<void>((resolve) => {
        finish = resolve;
      });
      const ai = jest.spyOn(engine, 'maybeRunAITurn').mockImplementation(async () => {
        await hold;
        jest.spyOn(engine, 'getGameState').mockReturnValue(next);
      });
      const answered = jest.fn();
      jest.spyOn(engine, 'handleHumanCellClick').mockImplementationOnce(async () => {
        answered(await engine['interactionHandler'].requestChoice(choice));
        for (let i = 0; i < 20; i++) await Promise.resolve();
        jest.spyOn(engine, 'getGameState').mockReturnValue(aiState);
      });
      act(() => {
        game.view().onCellClick(stack);
      });
      expect(game.state().sandboxPendingChoice).toBe(choice);
      await game.visit('/help');
      await game.visit('/sandbox');
      const button =
        kind === 'declined territory'
          ? screen.getByTestId(name)
          : screen.getAllByRole(kind === 'dialog' ? 'option' : 'button', {
              name: new RegExp(name),
            })[0];
      const environment = globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean };
      environment.IS_REACT_ACT_ENVIRONMENT = false;
      try {
        button.click();
        await new Promise((resolve) => setTimeout(resolve, 300));
        expect(answered).toHaveBeenCalledTimes(1);
        expect(ai).toHaveBeenCalledTimes(1);
        expect(screen.getByTestId('player-panel-2')).toHaveAttribute('aria-current', 'true');
      } finally {
        finish();
        await new Promise((resolve) => setTimeout(resolve, 50));
        environment.IS_REACT_ACT_ENVIRONMENT = true;
      }
    }
  );

  async function restoreBlocked(seats: number) {
    const game = setup(seats, true);
    const saved = game.engine().getGameState();
    saved.currentPhase = 'forced_elimination';
    saved.players[0].ringsInHand = 0;
    saved.players[1].eliminatedRings = 15;
    saved.totalRingsEliminated = 15;
    saved.players[1].territorySpaces = 6;
    for (const cell of ['1,0', '1,1', '0,1', '6,7', '6,6', '7,6']) {
      saved.board.collapsedSpaces.set(cell, 2);
    }
    for (const [n, height] of [
      [0, 2],
      [7, 1],
    ]) {
      saved.board.stacks.set(n + ',' + n, {
        position: { x: n, y: n },
        controllingPlayer: 1,
        rings: Array(height).fill(1),
        stackHeight: height,
        capHeight: height,
      });
    }
    await game.restore(false, saved);
    expect(game.engine().getGameState().currentPhase).toBe('forced_elimination');
    expect(
      game
        .engine()
        .getValidMoves(1)
        .map((move) => move.type)
    ).toEqual(['forced_elimination', 'forced_elimination']);
    return game;
  }

  it('highlights both controlled stacks after restoring forced elimination', async () => {
    const game = await restoreBlocked(2);
    expect(game.view().validTargets).toHaveLength(2);
    expect(game.view().validTargets).toEqual(
      expect.arrayContaining([
        { x: 0, y: 0 },
        { x: 7, y: 7 },
      ])
    );
  });

  it.each([
    [2, 0, 2],
    [3, 7, 1],
  ])(
    'resumes forced elimination for %i players at corner %i for %i rings',
    async (seats, n, height) => {
      const game = await restoreBlocked(seats);
      const engine = game.engine();
      const submit = jest.spyOn(engine, 'applyCanonicalMove');
      await act(async () => {
        fireEvent.click(getSquareCell(4, 4));
      });
      expect(submit).not.toHaveBeenCalled();
      await act(async () => {
        fireEvent.click(getSquareCell(n, n));
        fireEvent.click(getSquareCell(n, n));
      });
      expect(submit).toHaveBeenCalledTimes(1);
      const after = engine.getGameState();
      expect(after.moveHistory).toMatchObject([
        { type: 'forced_elimination', player: 1, to: { x: n, y: n } },
      ]);
      expect(after.players[0].eliminatedRings).toBe(height);
      expect(after.board.stacks.has(n + ',' + n)).toBe(false);
      expect(after.board.stacks.get(n === 0 ? '7,7' : '0,0')?.capHeight).toBe(3 - height);
      expect(after.currentPlayer).toBe(2);
      expect(after.currentPhase).toBe('ring_placement');
      expect(game.view().validTargets).not.toContainEqual({ x: n, y: n });
    }
  );

  it('answers a waiting forced elimination prompt without applying a second move', async () => {
    const game = await restoreBlocked(2);
    const engine = game.engine();
    const apply = jest.spyOn(engine, 'applyCanonicalMove');
    const answered = jest.fn();
    const choice = engine.getValidMoves(1).find((move) => move.to.x === 0);
    if (!choice) throw new Error('Expected a forced move at the corner');
    await act(async () => {
      void engine['interactionHandler']
        .requestChoice({
          type: 'ring_elimination',
          id: 'forced',
          gameId: engine.getGameState().id,
          playerNumber: 1,
          prompt: 'Select a stack',
          options: [
            {
              stackPosition: choice.to,
              capHeight: 2,
              totalHeight: 2,
              ringsToEliminate: 2,
              moveId: choice.id,
            },
          ],
        })
        .then(answered);
    });
    await act(async () => {
      fireEvent.click(getSquareCell(0, 0));
      fireEvent.click(getSquareCell(0, 0));
    });
    expect(answered).toHaveBeenCalledTimes(1);
    expect(apply).not.toHaveBeenCalled();
  });

  it('keeps the forced elimination playable after a rejected submission', async () => {
    const game = await restoreBlocked(2);
    const engine = game.engine();
    jest.spyOn(engine, 'applyCanonicalMove').mockRejectedValueOnce(new Error('Rejected'));
    await act(async () => {
      fireEvent.click(getSquareCell(0, 0));
    });
    expect(engine.getGameState().moveHistory).toEqual([]);
    await act(async () => {
      fireEvent.click(getSquareCell(7, 7));
    });
    expect(engine.getGameState().moveHistory).toMatchObject([
      { type: 'forced_elimination', to: { x: 7, y: 7 } },
    ]);
  });

  it('keeps the running clock by the turn for each person sharing the board', async () => {
    const game = setup(2, true);
    const check = (seat: number) => {
      const timer = screen.getByTestId('player-clock-' + seat);
      expect(screen.getAllByRole('timer')).toHaveLength(2);
      expect(screen.getByTestId('player-panel-' + seat)).toContainElement(timer);
      expect(timer).toHaveAttribute('data-turn-clock');
      expect(screen.getByTestId('player-clock-' + (3 - seat))).not.toHaveAttribute(
        'data-turn-clock'
      );
    };
    check(1);
    for (const x of [0, 1]) {
      await act(async () => {
        fireEvent.click(getSquareCell(x, 0));
      });
    }
    expect(game.engine().getGameState().currentPlayer).toBe(2);
    check(2);
    act(() => jest.mocked(clock.useSandboxClock).mock.results.at(-1)?.value.setClockEnabled(false));
    expect(screen.queryByRole('timer')).toBeNull();
  });

  it('resumes the timed local game at departure time on return from Help', async () => {
    jest.useFakeTimers();
    try {
      const game = setup();
      const original = game.engine();
      const balance = () =>
        jest.mocked(clock.useSandboxClock).mock.results.at(-1)?.value.playerTimes[1];
      const full = balance();
      expect(full).toBe(900000);
      act(() => jest.advanceTimersByTime(4321));
      await game.visit('/help');
      act(() => jest.advanceTimersByTime(910000));
      await game.visit('/sandbox');
      expect(game.engine()).toBe(original);
      expect(balance()).toBe(full - 4321);
      act(() => jest.advanceTimersByTime(1000));
      expect(balance()).toBe(full - 5321);
      game.start();
      expect(game.engine()).not.toBe(original);
      expect(balance()).toBe(full);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each(['before', 'during', 'after'])(
    'answers a capture requested %s a visit to Help on the original engine',
    async (when) => {
      const game = setup();
      const engine = game.engine();
      let answered!: ReturnType<typeof game.request>;
      if (when === 'before') answered = game.request();
      await game.visit('/help');
      if (when === 'during') answered = game.request();
      await game.visit('/sandbox');
      expect(game.engine()).toBe(engine);
      if (when === 'after') answered = game.request();
      await act(async () => {
        game.view().onCellClick(cell);
      });
      expect(answered).toHaveBeenCalledTimes(1);
      expect(answered).toHaveBeenCalledWith(
        expect.objectContaining({
          choiceId: 'capture',
          selectedOption: expect.objectContaining({ landingPosition: cell }),
        })
      );
      expect(game.state().sandboxCaptureChoice).toBeNull();
      expect(game.state().sandboxCaptureTargets).toEqual([]);
      expect(game.resolver()).toBeNull();
    }
  );

  it.each(['payment', 'region', 'reward dialog', 'reward panel'])(
    'answers the original %s on return without applying a second move',
    async (kind) => {
      const game = setup();
      const engine = game.engine();
      const apply = jest.spyOn(engine, 'applyCanonicalMove');
      const base = {
        id: 'waiting',
        gameId: engine.getGameState().id,
        playerNumber: 1,
        prompt: 'Select',
      };
      const choice: PlayerChoice =
        kind === 'payment'
          ? {
              ...base,
              type: 'ring_elimination',
              options: [
                {
                  stackPosition: stack,
                  capHeight: 1,
                  totalHeight: 1,
                  ringsToEliminate: 1,
                  moveId: 'pay',
                },
              ],
            }
          : kind === 'region'
            ? {
                ...base,
                type: 'region_order',
                options: [stack, cell].map((pos, i) => ({
                  regionId: String(i),
                  size: 1,
                  representativePosition: pos,
                  spaces: [pos],
                  moveId: 'region-' + i,
                })),
              }
            : {
                ...base,
                type: 'line_reward_option',
                options: [
                  'option_1_collapse_all_and_eliminate',
                  'option_2_min_collapse_no_elimination',
                ],
                ...(kind === 'reward panel'
                  ? {
                      segments: [
                        { positions: [stack], optionId: 'segment-id', isCollapseAll: true },
                      ],
                    }
                  : {}),
              };
      const answered = jest.fn();
      act(() => {
        void engine['interactionHandler'].requestChoice(choice).then(answered);
      });
      await game.visit('/help');
      await game.visit('/sandbox');
      expect(game.state().sandboxPendingChoice).toBe(choice);
      await act(async () => {
        if (kind === 'reward panel')
          fireEvent.click(screen.getByRole('button', { name: 'Take all 1 space for free' }));
        else if (kind === 'reward dialog')
          fireEvent.click(screen.getByRole('button', { name: 'Take all of it for free' }));
        else game.view().onCellClick(stack);
      });
      expect(answered).toHaveBeenCalledTimes(1);
      expect(answered).toHaveBeenCalledWith(
        expect.objectContaining({
          choiceId: choice.id,
          choiceType: choice.type,
          selectedOption: kind === 'reward panel' ? 'segment-id' : choice.options[0],
        })
      );
      expect(apply).not.toHaveBeenCalled();
      expect(game.resolver()).toBeNull();
      expect(game.state().sandboxPendingChoice).toBeNull();
    }
  );

  it('leaves a live five-marker line intact until the player chooses a segment', async () => {
    const game = setup(2, true);
    const opening = game.engine().getGameState();
    for (const x of [0, 1, 3, 4]) {
      opening.board.markers.set(`${x},2`, { position: { x, y: 2 }, player: 1, type: 'regular' });
    }
    await game.restore(false, opening);
    for (const y of [2, 3]) {
      await act(async () => {
        fireEvent.click(getSquareCell(2, y));
      });
    }
    expect(game.state().sandboxPendingChoice?.type).toBe('line_reward_option');
    const reward = game.state().sandboxPendingChoice;
    await act(async () => {
      fireEvent.click(getSquareCell(2, 2));
    });
    expect(game.state().sandboxPendingChoice).toBe(reward);
    expect(
      game
        .engine()
        .getGameState()
        .moveHistory.map((m) => m.type)
    ).toEqual(['place_ring', 'move_stack']);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Take 4 spaces for free (b6–e6)' }));
    });
    const after = game.engine().getGameState();
    expect(after.moveHistory.map((m) => m.type)).toEqual([
      'place_ring',
      'move_stack',
      'choose_line_option',
      'no_territory_action',
    ]);
    expect(after.board.collapsedSpaces.size).toBe(4);
    expect(after.board.markers.has('0,2')).toBe(true);
    expect(after.board.stacks.get('2,3')?.stackHeight).toBe(1);
  });

  it('keeps a live reward in charge, then resumes that restored line from a save with its opening', async () => {
    const game = setup(2, true);
    const opening = game.engine().getGameState();
    for (const x of [0, 1, 3, 4]) {
      opening.board.markers.set(`${x},2`, { position: { x, y: 2 }, player: 1, type: 'regular' });
    }
    await game.restore(false, opening);
    for (const y of [2, 3]) {
      await act(async () => {
        fireEvent.click(getSquareCell(2, y));
      });
    }
    expect(game.state().sandboxPendingChoice?.type).toBe('line_reward_option');
    expect(
      screen.getByRole('button', { name: 'Take all 5 spaces for a ring' })
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Take b6–e6 for free' })).toBeNull();
    const pending = game.engine().getGameState();
    expect(pending.moveHistory.map((m) => m.type)).toEqual(['place_ring', 'move_stack']);
    await game.restore(false, pending, opening);
    expect(game.engine().getSerializedOpening()?.board.markers).toEqual(
      serializeGameState(opening).board.markers
    );
    const beforeReset = screen.queryByRole('button', { name: 'Take b6–e6 for free' });
    expect(beforeReset).toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
    });
    expect(beforeReset).not.toBeInTheDocument();
    const take = screen.getByRole('button', { name: 'Take b6–e6 for free' });
    const apply = jest.spyOn(game.engine(), 'applyCanonicalMove');
    await act(async () => {
      fireEvent.click(take);
      fireEvent.click(take);
    });
    expect(apply).toHaveBeenCalledTimes(1);
    const after = game.engine().getGameState();
    expect(after.moveHistory.map((m) => m.type)).toEqual([
      'place_ring',
      'move_stack',
      'choose_line_option',
      'no_territory_action',
    ]);
    expect(after.board.markers.has('0,2')).toBe(true);
    expect(after.board.collapsedSpaces.size).toBe(4);
  });

  it('lets the player choose which intersecting restored line to take first', async () => {
    const game = setup(2, true);
    const position = game.engine().getGameState();
    position.currentPhase = 'line_processing';
    for (let x = 0; x < 4; x++) {
      for (const pos of [
        { x, y: 2 },
        { x: 1, y: x },
      ]) {
        position.board.markers.set(`${pos.x},${pos.y}`, {
          player: 1,
          position: pos,
          type: 'regular',
        });
      }
    }
    await game.restore(false, position);
    expect(
      game
        .engine()
        .getValidMoves(1)
        .map((m) => m.type)
    ).toEqual(['process_line', 'process_line']);
    expect(screen.getByTestId('turn-guide')).toHaveTextContent('You made more than one line');
    const across = screen.queryByRole('button', { name: 'Take a6–d6 for free' });
    const down = screen.getByRole('button', { name: 'Take b8–b5 for free' });
    expect(across).toBeInTheDocument();
    await act(async () => {
      fireEvent.click(down);
    });
    const after = game.engine().getGameState();
    expect(after.board.collapsedSpaces.get('1,0')).toBe(1);
    expect(after.board.markers.has('0,2')).toBe(true);
    expect(after.moveHistory.filter((m) => m.type === 'process_line')).toHaveLength(1);
    expect(across).not.toBeInTheDocument();
  });

  async function restoredLine(length: number) {
    const game = setup(2, true);
    const position = game.engine().getGameState();
    position.currentPhase = 'line_processing';
    for (let x = 0; x < length; x++) {
      position.board.markers.set(`${x},2`, { position: { x, y: 2 }, player: 1, type: 'regular' });
    }
    position.players[0].ringsInHand -= 2;
    position.board.stacks.set('5,4', {
      position: stack,
      controllingPlayer: 1,
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
    });
    await game.restore(false, position);
    return game;
  }

  it('describes a restored line payment without asking twice or taking the whole cap', async () => {
    const game = await restoredLine(4);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Take a6–d6 for a ring' }));
    });
    fireEvent.keyDown(screen.getByTestId('board-view'), { key: ' ' });
    const saved = game.engine().getGameState();
    expect(saved.currentPhase).toBe('line_processing');
    await game.restore(false, saved);
    expect(game.state().sandboxPendingChoice).toBeNull();
    const paying = getSquareCell(stack.x, stack.y);
    expect(paying).toHaveAccessibleName(/Remove 1 ring from this stack/);
    expect(screen.getByTestId('turn-guide')).toHaveTextContent('Pay for your line');
    await act(async () => {
      fireEvent.click(paying);
    });
    const after = game.engine().getGameState();
    expect(after.board.stacks.get('5,4')?.rings).toEqual([1]);
    expect(after.moveHistory.filter((m) => m.type === 'eliminate_rings_from_stack')).toHaveLength(
      1
    );
  });

  const exposedControls = [
    ['live', 'payment stack'],
    ['restored', 'payment stack'],
    ['live', 'Undo'],
    ['restored', 'Reset'],
  ];
  it.each(exposedControls)(
    'keeps a second tap on a %s line off the newly exposed %s',
    async (kind, target) => {
      const game = setup(2, true);
      const opening = game.engine().getGameState();
      const current = () => game.engine().getGameState();
      for (const x of [0, 1, 3, 4]) addMarker(opening.board, { x, y: 2 }, 1);
      opening.players[0].ringsInHand--;
      addStack(opening.board, stack, 1);
      if (kind === 'restored') {
        opening.currentPhase = 'line_processing';
        addMarker(opening.board, { x: 2, y: 2 }, 1);
        opening.players[0].ringsInHand--;
        addStack(opening.board, { x: 2, y: 3 }, 1);
      }
      await game.restore(false, opening);
      if (kind === 'live') {
        for (const y of [2, 3]) {
          await act(async () => {
            fireEvent.click(getSquareCell(2, y));
          });
        }
      }
      const name = kind === 'live' ? 'Take all 5 spaces for a ring' : 'Take a6–e6 for a ring';
      await tapSameSpot(screen.getByRole('button', { name }), 1000);
      // Finish the animation so the next press reaches the actual payment.
      fireEvent.keyDown(screen.getByTestId('board-view'), { key: ' ' });
      expect(current().board.collapsedSpaces.size).toBe(5);
      expect(game.state().sandboxPendingChoice?.options).toHaveLength(2);
      if (target !== 'payment stack') {
        // Scrolling back to the board can put the toolbar under the same finger.
        const action = screen.getByRole('button', { name: target });
        expect(action).toBeEnabled();
        await tapSameSpot(action, 1080);
        expect(current().board.collapsedSpaces.size).toBe(5);
        expect(game.state().sandboxPendingChoice?.type).toBe('ring_elimination');
        await tapSameSpot(action, 1430);
        expect(current().board.collapsedSpaces.size).toBe(0);
        expect(current().currentPhase).toBe(kind === 'live' ? 'movement' : 'line_processing');
        return;
      }
      await tapSameSpot(getSquareCell(stack.x, stack.y), 1080);
      expect(current().totalRingsEliminated).toBe(0);
      await tapSameSpot(getSquareCell(2, 3), 1430);
      expect(current().totalRingsEliminated).toBe(1);
      expect(current().board.stacks.has('2,3')).toBe(false);
    }
  );

  it('lets the player take the second free segment of a restored line', async () => {
    const game = await restoredLine(5);
    await game.visit('/help');
    await game.visit('/sandbox');
    expect(
      game
        .engine()
        .getValidMoves(1)
        .map((move) => move.type)
    ).toEqual(Array(3).fill('choose_line_option'));
    expect(screen.getByTestId('turn-guide')).toHaveTextContent('extra-long line');
    const take = screen.getByRole('button', { name: 'Take b6–e6 for free' });
    await act(async () => {
      fireEvent.click(take);
    });
    const after = game.engine().getGameState();
    expect(after.moveHistory[0].type).toBe('choose_line_option');
    expect(after.board.markers.has('0,2')).toBe(true);
    expect(after.board.collapsedSpaces.size).toBe(4);
    expect(after.totalRingsEliminated).toBe(0);
  });

  it.each([4, 5])(
    'can take a whole restored line of %i and pay exactly one ring',
    async (length) => {
      const game = await restoredLine(length);
      expect(game.engine().getValidMoves(1)[0].type).toBe(
        length === 4 ? 'process_line' : 'choose_line_option'
      );
      const take = screen.getByRole('button', {
        name: length === 4 ? 'Take a6–d6 for a ring' : 'Take a6–e6 for a ring',
      });
      await act(async () => {
        fireEvent.click(take);
      });
      expect(game.engine().getGameState().board.collapsedSpaces.size).toBe(length);
      expect(take).not.toBeInTheDocument();
      await act(async () => {
        fireEvent.click(getSquareCell(stack.x, stack.y));
      });
      const after = game.engine().getGameState();
      expect(after.board.stacks.get('5,4')?.rings).toEqual([1]);
      expect(after.totalRingsEliminated).toBe(1);
      expect(after.moveHistory.map((m) => m.type)).toContain('eliminate_rings_from_stack');
    }
  );

  const waitForPayment = () =>
    act(async () => {
      await jest.advanceTimersByTimeAsync(1500);
    });

  it('keeps the free alternative and then pays exactly one ring for the chosen line', async () => {
    jest.useFakeTimers();
    const game = await restoredLine(5);
    const original = game.engine().getGameState();
    const takeLine = async () => {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Take a6–e6 for a ring' }));
      });
      // Skip the claim animation, not the payment preview.
      fireEvent.keyDown(screen.getByTestId('board-view'), { key: ' ' });
    };
    await waitForPayment();
    expect(game.engine().getGameState().moveHistory).toHaveLength(0);
    await takeLine();
    expect(game.engine().getGameState().board.stacks.get('5,4')?.rings).toEqual([1, 1]);
    expect(game.state().sandboxPendingChoice?.type).toBe('ring_elimination');
    await waitForPayment();
    const after = game.engine().getGameState();
    expect(after.board.stacks.get('5,4')?.rings).toEqual([1]);
    expect(after.moveHistory[0].type).toBe('choose_line_option');
    const payments = after.moveHistory.filter((m) => m.type === 'eliminate_rings_from_stack');
    expect(payments).toHaveLength(1);
    expect(game.state().sandboxPendingChoice).toBeNull();
    await game.restore(false, original);
    await takeLine();
    await act(async () => {
      fireEvent.click(getSquareCell(stack.x, stack.y));
    });
    await waitForPayment();
    const manual = game.engine().getGameState();
    const notation = (moves: Move[]) =>
      serializeGameNotation({ boardType: 'square8', numPlayers: 2, moves });
    expect(notation(after.moveHistory)).toBe(notation(manual.moveHistory));
    expect(fingerprintGameState(after)).toBe(fingerprintGameState(manual));
  });

  it('records a single blocked cap as a forced elimination, not a line payment', async () => {
    jest.useFakeTimers();
    const game = setup(2, true);
    const state = game.engine().getGameState();
    state.currentPhase = 'forced_elimination';
    state.players[0].ringsInHand = 0;
    addStack(state.board, { x: 0, y: 0 }, 1, 2);
    for (const key of ['0,1', '1,0', '1,1']) state.board.collapsedSpaces.set(key, 2);
    state.players[1].territorySpaces = 3;
    await game.restore(false, state);
    expect(game.engine().getValidMoves(1)).toMatchObject([{ type: 'forced_elimination' }]);
    await waitForPayment();
    const after = game.engine().getGameState();
    expect(after.moveHistory).toMatchObject([{ type: 'forced_elimination', to: { x: 0, y: 0 } }]);
    expect(after.totalRingsEliminated).toBe(2);
  });

  it('restores one payment and records exactly the same cap as a manual press', async () => {
    jest.useFakeTimers();
    const game = setup(2, true);
    const opening = game.engine().getGameState();
    await game.restore();
    const engine = game.engine();
    const record = () => {
      const state = game.engine().getGameState();
      return {
        board: fingerprintGameState(state),
        notation: serializeGameNotation({
          boardType: 'square8',
          numPlayers: 2,
          moves: state.moveHistory,
        }),
      };
    };
    const apply = jest.spyOn(engine, 'applyCanonicalMove');
    await waitForPayment();
    expect(apply).toHaveBeenCalledTimes(1);
    expect(engine.getGameState().totalRingsEliminated).toBe(2);
    const automatic = record();
    await game.restore(true, opening);
    await act(async () => {
      fireEvent.click(getSquareCell(stack.x, stack.y));
    });
    await waitForPayment();
    expect(record()).toEqual(automatic);
  });

  it('does not pay for a lesson', async () => {
    jest.useFakeTimers();
    const game = setup(2, true, 'Choose the stack to pay from.');
    await game.restore();
    const engine = game.engine();
    await waitForPayment();
    expect(engine.getGameState().totalRingsEliminated).toBe(0);
    expect(game.state().sandboxPendingChoice?.type).toBe('ring_elimination');
  });

  it('drops a replaced payment and waits on the new board when two stacks can pay', async () => {
    jest.useFakeTimers();
    const game = setup(2, true);
    const next = game.engine().getGameState();
    await game.restore();
    const old = game.engine();
    next.players[0].ringsInHand--;
    addStack(next.board, { x: 4, y: 5 }, 1);
    await game.restore(true, next);
    expect(game.state().sandboxPendingChoice?.options).toHaveLength(2);
    await waitForPayment();
    expect(old.getGameState().totalRingsEliminated).toBe(0);
    expect(game.engine().getGameState().totalRingsEliminated).toBe(0);
  });

  it('retires the payment prompt once the engine has applied the payment', async () => {
    const game = setup();
    await game.restore();
    const engine = game.engine();
    const payment = engine
      .getValidMoves(1)
      .find((move) => move.type === 'eliminate_rings_from_stack');
    if (!payment) throw new Error('No payment');

    // The engine asks. It applies the answer only after the page has redrawn.
    await act(async () => {
      void engine['interactionHandler'].requestChoice({
        type: 'ring_elimination',
        id: 'payment',
        gameId: engine.getGameState().id,
        playerNumber: 1,
        prompt: 'Select a stack',
        options: [
          {
            stackPosition: stack,
            capHeight: 2,
            totalHeight: 2,
            ringsToEliminate: 2,
            moveId: payment.id,
          },
        ],
      });
    });
    await act(async () => {
      game.view().onCellClick(stack);
    });
    await act(async () => {
      await engine.applyCanonicalMove(payment);
      game.state().setSandboxStateVersion((v) => v + 1);
    });

    expect(engine.getGameState().board.stacks.has('5,4')).toBe(false);
    expect(game.state().sandboxPendingChoice).toBeNull();
  });

  it.each(['ordinary', 'declined', 'cancelled'])(
    'keeps a three-seat board on a %s return',
    async (path) => {
      const game = setup(3);
      const original = game.engine();
      const config = game.state().config;
      const check = jest.mocked(checkOpponents);
      let reply!: (mode: 'service' | null) => void;
      await game.visit('/help');
      if (path !== 'ordinary') {
        check.mockReturnValueOnce(
          new Promise((resolve) => {
            reply = resolve;
          })
        );
        await game.visit('/sandbox?preset=sq8-1h-1ai');
        expect(check).toHaveBeenCalledTimes(1);
        expect(check.mock.calls[0].slice(0, 2)).toEqual(['square8', 2]);
        const whileChecking = game.state().config;
        if (path === 'cancelled') {
          await game.visit('/help');
          expect(check.mock.calls[0][4]?.aborted).toBe(true);
        }
        await act(async () => {
          reply(path === 'cancelled' ? 'service' : null);
        });
        if (path === 'cancelled') await game.visit('/sandbox');
        expect(whileChecking).toEqual(config);
      } else {
        await game.visit('/sandbox');
        expect(check).not.toHaveBeenCalled();
      }
      expect(game.engine()).toBe(original);
      expect(game.state().config).toEqual(config);
      expect(game.state().sandboxMode).toBe('debug');
      await act(async () => {
        await game.actions().rematch();
      });
      expect(game.engine()).not.toBe(original);
      expect(
        game
          .engine()
          .getGameState()
          .players.map((p) => p.type)
      ).toEqual(['human', 'human', 'human']);
    }
  );

  it.each([
    { boardType: 'square8', setupRules: { classic: true }, original: {} },
    { boardType: 'square8', setupRules: { edges: 'sides' }, original: { classic: true } },
    { boardType: 'hex8', setupRules: {}, original: { level: 'expert' } },
  ] as const)(
    'repeats the rules of a $boardType replay fork after setup $setupRules',
    async ({ boardType, setupRules, original }) => {
      const panel = jest.spyOn(sidebar, 'SandboxGameTools').mockReturnValue(null);
      const game = setup();
      act(() => game.state().setConfig((prev) => ({ ...prev, boardType, rules: original })));
      game.start();
      const position = game.engine().getGameState();
      act(() => game.state().setConfig((prev) => ({ ...prev, rules: setupRules })));
      const tools = panel.mock.calls.at(-1)?.[0];
      if (!tools) throw new Error('Missing game tools');
      await act(async () => {
        await tools.onForkFromReplay(position);
      });
      const fork = game.engine();
      expect(fork.getGameState().id).not.toBe(position.id);
      expect(fork.getGameState().boardType).toBe(boardType);
      expect(fork.getGameState().rulesOptions).toEqual(position.rulesOptions);
      expect(game.fromScenario()).toBe(false);
      const result = await game.finishOnTime(fork);
      jest.mocked(checkOpponents).mockClear();
      await act(async () => {
        fireEvent.click(result.getByRole('button', { name: 'Play again' }));
      });
      expect(game.engine()).not.toBe(fork);
      expect(game.engine().getGameState().rulesOptions).toEqual(position.rulesOptions);
      expect(jest.mocked(checkOpponents).mock.calls.map((call) => call[5])).toEqual(['rematch']);
      expect(game.state().config.rules).toEqual(setupRules);
    }
  );

  it.each([
    { source: 'curated', returnToBoard: false },
    { source: 'curated', returnToBoard: true },
    { source: 'vector', returnToBoard: false },
  ] as const)(
    'starts with setup rules after a $source exercise (return: $returnToBoard)',
    async ({ source, returnToBoard }) => {
      const game = setup();
      const state = game.state();
      if (returnToBoard) {
        act(() => state.setConfig({ ...state.config, rules: { level: 'expert' } }));
      }
      const { rulesOptions: _, ...classic } = game.engine().getGameState();
      await game.restore(false, classic, undefined, source);
      const practice = game.engine();
      expect(practice.getGameState().rulesOptions?.scoring).toBeUndefined();
      if (returnToBoard) {
        await game.visit('/help');
        await game.visit('/sandbox');
        expect(game.engine()).toBe(practice);
      }
      const result = await game.finishOnTime(practice);
      await act(async () => {
        fireEvent.click(result.getByRole('button', { name: 'Play again' }));
      });
      const fresh = game.engine().getGameState();
      expect(fresh.rulesOptions).toEqual(
        rulesForNewGame('square8', 2, { level: returnToBoard ? 'expert' : 'simple' })
      );
      expect(fresh.players.map((player) => player.ringsInHand)).toEqual([24, 24]);
      expect(fresh.moveHistory).toHaveLength(0);
    }
  );

  it('admits both built-in catalogs before opponent checks but rejects a damaged copy', async () => {
    const original = globalThis.fetch;
    const catalogs = async () => {
      // Vite copies contract fixtures into the client. The top-level public/
      // folder contains a different, older set of vectors.
      globalThis.fetch = jest.fn(async (url: string) => {
        const file =
          url === '/scenarios/curated.json'
            ? resolve(__dirname, '../../../src/client/public/scenarios/curated.json')
            : resolve(__dirname, '../../fixtures/contract-vectors/v2', basename(url));
        return { ok: true, json: async () => JSON.parse(readFileSync(file, 'utf8')) };
      }) as unknown as typeof fetch;
      try {
        return await Promise.all([loadVectorScenarios(), loadCuratedScenarios()]);
      } finally {
        globalThis.fetch = original;
      }
    };
    const [vectors, curated] = await catalogs();
    expect(vectors).toHaveLength(44);
    expect(curated).toHaveLength(34);

    const game = setup();
    const current = game.engine();
    const select = jest.mocked(picker.ScenarioPickerModal).mock.calls.at(-1)?.[0].onSelectScenario;
    if (!select) throw new Error('No scenario picker');
    // End at the handoff to readiness. No AI or replacement game is needed.
    const check = jest.mocked(checkOpponents).mockClear().mockResolvedValue(null);
    const refused: string[] = [];
    await act(async () => {
      for (const position of [...vectors, ...curated]) {
        check.mockClear();
        await select(position);
        if (check.mock.calls.length !== 1) refused.push(position.id);
      }
    });
    expect(refused).toEqual([]);

    const diagonal = vectors.find((s) => s.id === 'line.diagonal.no_line');
    if (!diagonal) throw new Error('Missing diagonal position');
    const damaged = JSON.parse(JSON.stringify(diagonal));
    delete damaged.state.board.markers['4,4'].type;
    check.mockClear();
    await act(async () => {
      await select(damaged);
    });
    expect(check).not.toHaveBeenCalled();
    expect(game.engine()).toBe(current);
  });

  it.each(['wrong board', 'wrong seats', 'missing state', 'missing origin'])(
    'keeps a pending capture playable after choosing a device save with %s',
    async (damage) => {
      const game = setup(2, true);
      const engine = game.engine();
      const config = game.state().config;
      const answer = game.request();
      const waiting = game.resolver();
      const select = jest
        .mocked(picker.ScenarioPickerModal)
        .mock.calls.at(-1)?.[0].onSelectScenario;
      if (!select) throw new Error('No scenario picker');
      const state = serializeGameState(engine.getGameState());
      if (damage === 'missing origin') {
        state.currentPhase = 'movement';
        state.mustMoveFromStackKey = '7,7';
      }
      const error = jest.spyOn(toast, 'error');
      jest.mocked(checkOpponents).mockClear();
      await act(async () => {
        await select({
          id: 'saved',
          name: 'Device save',
          description: '',
          category: 'custom',
          tags: [],
          boardType: damage === 'wrong board' ? 'hex8' : 'square8',
          playerCount: damage === 'wrong seats' ? 3 : 2,
          source: 'custom',
          createdAt: '2026-01-01T00:00:00Z',
          state: damage === 'missing state' ? JSON.parse('null') : state,
        });
      });
      expect(game.engine() === engine).toBe(true);
      expect(game.state().config).toEqual(config);
      expect(checkOpponents).not.toHaveBeenCalled();
      expect(error).toHaveBeenCalledWith(expect.stringMatching(/position|board|player/i));
      expect(game.resolver()).toBe(waiting);
      await act(async () => {
        game.view().onCellClick(cell);
      });
      expect(answer).toHaveBeenCalledTimes(1);
      await game.restore(false);
      expect(game.fromScenario()).toBe(true);
      expect(game.engine()).not.toBe(engine);
    }
  );

  it.each([1, 2])(
    'moves a stack of %i on the first landing after returning to practice',
    async (count) => {
      const game = setup(2, true);
      const engine = game.engine();
      const openingTargets = game.view().validTargets;
      const press = async (x: number, y: number) => {
        await act(async () => {
          fireEvent.click(getSquareCell(x, y));
        });
      };
      const destination = { x: cell.x, y: cell.y + 3 };
      for (let i = 0; i < count; i++) await press(cell.x, cell.y);
      expect(engine.getGameState().currentPhase).toBe('movement');
      expect(engine.getGameState().board.stacks.get('3,2')?.stackHeight).toBe(count);
      expect(game.view().selectedPosition).toEqual(cell);
      expect(game.view().validTargets).toContainEqual(destination);
      for (let i = 0; i < count; i++) {
        await game.visit('/help');
        await game.visit('/sandbox');
        expect(game.engine()).toBe(engine);
      }
      const resumed = game.view();
      await press(destination.x, destination.y);
      const moved = engine.getGameState();
      expect(moved.moveHistory.slice(0, 2).map((move) => move.type)).toEqual([
        'place_ring',
        'move_stack',
      ]);
      expect(moved.board.stacks.get('3,5')?.rings).toEqual(Array(count).fill(1));
      expect(moved.board.stacks.has('3,2')).toBe(false);
      expect(resumed.selectedPosition).toEqual(cell);
      expect(resumed.validTargets).toContainEqual(destination);

      // The next player keeps their own placement targets after returning.
      expect(moved.currentPlayer).toBe(2);
      expect(moved.currentPhase).toBe('ring_placement');
      const nextTargets = engine
        .getValidMoves(2)
        .filter((move) => move.type === 'place_ring')
        .map((move) => move.to);
      expect(nextTargets.length).toBeGreaterThan(0);
      await game.visit('/help');
      await game.visit('/sandbox');
      expect(game.view().selectedPosition).toBeUndefined();
      expect(game.view().validTargets).toEqual(nextTargets);
      game.changeSetup();
      game.start();
      expect(game.engine()).not.toBe(engine);
      expect(game.engine().getGameState().moveHistory).toHaveLength(0);
      expect(game.view().selectedPosition).toBeUndefined();
      expect(game.view().validTargets).toEqual(openingTargets);
    }
  );

  it('retains the active scenario and its decision if a preset is declined', async () => {
    const game = setup();
    await game.restore(false);
    const chosen = game.request();
    expect(game.fromScenario()).toBe(true);
    const waiting = game.resolver();
    jest.mocked(checkOpponents).mockResolvedValueOnce(null);
    await game.visit('/sandbox?preset=sq8-1h-1ai');
    expect(game.fromScenario()).toBe(true);
    expect(game.resolver()).toBe(waiting);
    await act(async () => {
      game.view().onCellClick(cell);
    });
    expect(chosen).toHaveBeenCalledTimes(1);
  });

  it('applies only the accepted preset when another arrives mid-check', async () => {
    const game = setup();
    await game.restore(false);
    const old = game.engine();
    game.request();
    const check = jest.mocked(checkOpponents);
    check.mockClear();
    let reply!: () => void;
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        reply = () => resolve('service');
      })
    );
    await game.visit('/sandbox?preset=sq8-1h-1ai');
    await game.visit('/sandbox?preset=hex8-2h');
    expect(check).toHaveBeenCalledTimes(1);
    expect(game.engine()).toBe(old);
    expect(game.fromScenario()).toBe(true);
    expect(game.state().sandboxMode).toBe('debug');
    await act(async () => {
      reply();
    });
    expect(game.engine()).not.toBe(old);
    expect(game.state().config.boardType).toBe('square8');
    expect(
      game
        .engine()
        .getGameState()
        .players.map((p) => p.type)
    ).toEqual(['human', 'ai']);
    expect(game.state().config.playerTypes.slice(0, 2)).toEqual(['human', 'ai']);
    expect(game.state().sandboxMode).toBe('debug');
    expect(game.fromScenario()).toBe(false);
    expect(game.state().sandboxPendingChoice).toBeNull();
    expect(game.state().sandboxCaptureChoice).toBeNull();
    expect(game.resolver()).toBeNull();
  });

  it('abandons a pending preset when explicitly returning to setup', async () => {
    const game = setup();
    const prior = game.state().config;
    let reply!: () => void;
    jest.mocked(checkOpponents).mockReturnValueOnce(
      new Promise((resolve) => {
        reply = () => resolve('service');
      })
    );
    await game.visit('/sandbox?preset=sq8-1h-1ai');
    game.changeSetup();
    await act(async () => {
      reply();
    });
    expect(game.state().sandboxEngine).toBeNull();
    expect(game.state().config).toEqual(prior);
  });

  it('guides a second landing attempt with the move marks off', async () => {
    const game = setup(2, true);
    const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
    if (!panel.hasAttribute('open')) {
      fireEvent.click(within(panel).getByText('More'));
      fireEvent(panel, new Event('toggle'));
    }
    const marks = within(panel).getByLabelText('Mark the spaces I can use');
    fireEvent.click(marks);
    const guide = screen.getByTestId('turn-guide');
    expect(guide).toHaveTextContent('Choose where to place your ring');
    const tap = async (x: number) => {
      const button = screen
        .getByTestId('board-view')
        .querySelector(`button[data-x="${x}"][data-y="0"]`);
      if (!button) throw new Error('Missing board cell');
      await act(async () => {
        fireEvent.click(button);
      });
    };
    await tap(0);
    await act(async () => {
      fireEvent.click(within(guide).getByRole('button', { name: '3' }));
    });
    expect(guide).toHaveTextContent('Player 1: move 3 or more spaces');
    expect(guide).toHaveTextContent('straight line');
    fireEvent.click(screen.getByTestId('board-controls-button'));
    expect(screen.getByTestId('board-controls-basic-section')).toHaveTextContent(
      'Move marks are off. Press where you want to land'
    );
    fireEvent.click(screen.getByTestId('board-controls-close-button'));
    await tap(1);
    expect(guide).toHaveTextContent('Player 1: move 3 or more spaces');
    expect(guide).toHaveTextContent('Too close. Try farther along the same line.');
    expect(guide).not.toHaveTextContent('marked space');
    expect(game.engine().getGameState().moveHistory).toHaveLength(1);
    await tap(3);
    expect(game.engine().getGameState().moveHistory[1]).toMatchObject({
      type: 'move_stack',
      to: { x: 3, y: 0 },
    });
    expect(marks).not.toBeChecked();
  });

  it('records the same forced first jump as a manual jump after Undo', async () => {
    const game = setup(2, true);
    const state = game.engine().getGameState();
    const jump = setUpSoleJump(state);
    jest.useFakeTimers();
    await game.restore(false, state);
    expect(game.engine().getValidMoves(1)).toMatchObject([{ type: 'overtaking_capture', ...jump }]);
    await waitForLanding();
    const automatic = game.engine().getGameState();
    const jumps = automatic.moveHistory.filter((m) => m.type === 'overtaking_capture');
    expect(jumps).toMatchObject([jump]);
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }));
    await waitForLanding();
    expect(game.engine().getGameState().moveHistory).toHaveLength(0);
    for (const { x, y } of [jump.from, jump.to]) {
      await act(async () => {
        fireEvent.click(getSquareCell(x, y));
      });
    }
    await waitForLanding();
    const manual = game.engine().getGameState();
    const notation = (moves: Move[]) =>
      serializeGameNotation({ boardType: 'square8', numPlayers: 2, moves });
    expect(notation(automatic.moveHistory)).toBe(notation(manual.moveHistory));
    expect(fingerprintGameState(automatic)).toBe(fingerprintGameState(manual));
  });

  it('keeps the marker cost visible when a move becomes an optional jump and after Undo', async () => {
    const game = setup(2, true);
    jest.useFakeTimers();
    const tap = async (x: number) => {
      await act(async () => {
        fireEvent.click(getSquareCell(x, 0));
      });
    };
    await tap(4);
    await tap(3);
    await tap(0);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: '2', pressed: false }));
    });
    const warning = 'Landing on a marker costs your top ring.';
    const guide = () => screen.getByTestId('turn-guide');
    expect(guide()).toHaveTextContent(warning);
    await tap(2);
    await screen.findByRole('heading', { name: 'You can jump a stack' }, { timeout: 3000 });
    expect(guide()).toHaveTextContent(warning);
    await tap(4);
    expect(game.engine().getGameState().currentPlayer).toBe(1);
    expect(guide()).not.toHaveTextContent(warning);
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }));
    await screen.findByRole('heading', { name: 'You can jump a stack' }, { timeout: 3000 });
    expect(guide()).toHaveTextContent(warning);
  });

  it('starts a forced jump after placing on an occupied stack', async () => {
    const game = setup(2, true);
    const state = game.engine().getGameState();
    const jump = setUpSoleJump(state);
    state.currentPhase = 'ring_placement';
    addStack(state.board, jump.from, 1);
    state.players[0].ringsInHand++;
    jest.useFakeTimers();
    await game.restore(false, state);
    // Select the occupied stack, then place the one permitted ring on it.
    for (let i = 0; i < 2; i++) {
      await act(async () => {
        fireEvent.click(getSquareCell(0, 0));
      });
    }
    expect(game.engine().getGameState().moveHistory).toMatchObject([{ type: 'place_ring' }]);
    await act(() => jest.advanceTimersByTimeAsync(2500));
    expect(game.engine().getGameState().moveHistory[1]).toMatchObject({
      type: 'overtaking_capture',
      ...jump,
    });
  });

  it('waits when the first jump can leave a ring or a marker', async () => {
    const game = setup(2, true);
    const state = game.engine().getGameState();
    setUpSoleJump(state);
    state.rulesOptions = { ...state.rulesOptions, leaveRing: 'either' };
    jest.useFakeTimers();
    await game.restore(false, state);
    expect(
      game
        .engine()
        .getValidMoves(1)
        .map((m) => m.leaves)
    ).toEqual([undefined, 'top']);
    await waitForLanding();
    expect(game.engine().getGameState().moveHistory).toHaveLength(0);
  });

  function midChain(game: ReturnType<typeof setup>) {
    const state = game.engine().getGameState();
    state.currentPhase = 'chain_capture';
    state.chainCapturePosition = { x: 5, y: 0 };
    addStack(state.board, state.chainCapturePosition, 1, 2);
    addStack(state.board, { x: 6, y: 0 }, 2);
    state.players[0].ringsInHand -= 2;
    state.players[1].ringsInHand--;
    return state;
  }

  it('records a sole jump once and lets Undo restore the manual landing', async () => {
    const game = setup(2, true);
    jest.useFakeTimers();
    await game.restore(false, midChain(game));
    const record = () => {
      const state = game.engine().getGameState();
      return {
        notation: serializeGameNotation({
          boardType: 'square8',
          numPlayers: 2,
          moves: state.moveHistory,
        }),
        board: fingerprintGameState(state),
      };
    };
    expect(game.engine().getValidMoves(1)).toMatchObject([{ type: 'continue_capture_segment' }]);
    await waitForLanding();
    const automatic = record();
    const { moveHistory } = game.engine().getGameState();
    expect(moveHistory.filter((m) => m.type === 'continue_capture_segment')).toMatchObject([
      { captureTarget: { x: 6, y: 0 }, to: { x: 7, y: 0 } },
    ]);
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }));
    await waitForLanding();
    expect(game.engine().getGameState().moveHistory).toHaveLength(0);
    await act(async () => {
      fireEvent.click(getSquareCell(7, 0));
    });
    await waitForLanding();
    expect(record()).toEqual(automatic);
  });

  it('stops and highlights the next jump when the chain branches', async () => {
    const game = setup(2, true);
    const state = midChain(game);
    addStack(state.board, { x: 7, y: 1 }, 2);
    state.players[1].ringsInHand--;
    jest.useFakeTimers();
    await game.restore(false, state);
    await waitForLanding();
    // The first jump is animated. The board hides its marks until it lands.
    await act(() => jest.advanceTimersByTimeAsync(1800));
    expect(game.engine().getGameState().moveHistory).toMatchObject([
      { type: 'continue_capture_segment', to: { x: 7, y: 0 } },
    ]);
    expect(game.engine().getValidMoves(1).length).toBeGreaterThan(1);
    expect(getSquareCell(7, 4)).toHaveAttribute(
      'aria-label',
      expect.stringContaining('Capture landing, valid move target')
    );
    await act(async () => {
      fireEvent.click(getSquareCell(7, 4));
    });
    expect(game.engine().getGameState().moveHistory[1]).toMatchObject({
      type: 'continue_capture_segment',
      to: { x: 7, y: 4 },
    });
  });

  it('keeps a mandatory jump manual when the player can choose what to leave', async () => {
    const game = setup(2, true);
    const state = midChain(game);
    state.rulesOptions = { ...state.rulesOptions, leaveRing: 'either' };
    jest.useFakeTimers();
    await game.restore(false, state);
    expect(
      game
        .engine()
        .getValidMoves(1)
        .map((m) => m.leaves)
    ).toEqual([undefined, 'top']);
    await waitForLanding();
    expect(game.engine().getGameState().moveHistory).toHaveLength(0);
  });

  function oneLanding(game: ReturnType<typeof setup>) {
    const position = game.engine().getGameState();
    position.currentPhase = 'movement';
    position.players[0].ringsInHand--;
    addStack(position.board, { x: 0, y: 0 }, 1);
    for (const key of ['0,1', '1,1', '2,0']) position.board.collapsedSpaces.set(key, 2);
    position.players[1].territorySpaces = 3;
    return position;
  }

  async function waitForLanding() {
    await act(async () => {
      await jest.advanceTimersByTimeAsync(500);
    });
  }

  it('leaves a single landing for the learner in a guided exercise', async () => {
    const game = setup(2, true, 'Move the stack.');
    jest.useFakeTimers();
    try {
      await game.restore(false, oneLanding(game));
      expect(game.engine().getValidMoves(1)).toMatchObject([{ type: 'move_stack' }]);
      await waitForLanding();
      expect(game.engine().getGameState().moveHistory).toHaveLength(0);
    } finally {
      jest.useRealTimers();
    }
  });

  it('records the same lone landing as a press and lets Undo hold the position', async () => {
    const game = setup(2, true);
    const record = () => {
      const state = game.engine().getGameState();
      return {
        notation: serializeGameNotation({
          boardType: 'square8',
          numPlayers: 2,
          moves: state.moveHistory,
        }),
        board: fingerprintGameState(state),
      };
    };
    jest.useFakeTimers();
    try {
      await game.restore(false, oneLanding(game));
      expect(game.engine().getValidMoves(1)).toMatchObject([{ type: 'move_stack' }]);
      await waitForLanding();
      expect(
        game
          .engine()
          .getGameState()
          .moveHistory.map((m) => m.type)
      ).toEqual(['move_stack', 'no_line_action', 'no_territory_action']);
      const automatic = record();
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }));
      await waitForLanding();
      expect(game.engine().getGameState().moveHistory).toHaveLength(0);
      for (const x of [0, 1]) {
        await act(async () => {
          fireEvent.click(getSquareCell(x, 0));
        });
      }
      await waitForLanding();
      expect(record()).toEqual(automatic);
    } finally {
      jest.useRealTimers();
    }
  });

  it('drops the placement warning after picking a stack on the next practice turn', async () => {
    const game = setup(2, true);
    const tap = async (x: number, y: number) => {
      await act(async () => {
        fireEvent.click(getSquareCell(x, y));
      });
    };
    await tap(1, 0);
    await tap(1, 2);
    await tap(6, 7);
    await tap(6, 5);
    const history = () => game.engine().getGameState().moveHistory;
    const steps = history().length;
    expect(game.engine().getGameState().currentPlayer).toBe(1);

    // A marker cannot take a new placement but is a legal landing.
    await tap(1, 0);
    expect(screen.getByTestId('invalid-move-reason')).toHaveTextContent('cannot place');
    await tap(1, 2);
    expect(screen.getByTestId('turn-guide')).toHaveTextContent('Now move 1 or more spaces');
    expect(game.engine().getValidLandingPositionsForCurrentPlayer({ x: 1, y: 2 })).toContainEqual({
      x: 1,
      y: 0,
    });
    expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
    expect(getSquareCell(1, 0)).not.toHaveClass('invalid-move-shake');
    expect(history()).toHaveLength(steps);

    await tap(1, 3);
    expect(history().slice(steps, steps + 2)).toMatchObject([
      { type: 'skip_placement' },
      { type: 'move_stack', from: { x: 1, y: 2 }, to: { x: 1, y: 3 } },
    ]);
  });

  it('clears a missed landing only when the placed count actually changes', async () => {
    const game = setup(2, true);
    jest.useFakeTimers();
    try {
      const click = async (target: HTMLElement) => {
        await act(async () => {
          fireEvent.click(target);
        });
      };
      await click(getSquareCell(0, 0));
      const choose = (name: string) =>
        click(
          within(screen.getByRole('group', { name: 'Rings to place' })).getByRole('button', {
            name,
          })
        );
      await choose('3');
      await click(getSquareCell(1, 0));
      const warning = 'Too close. Try farther along the same line.';
      expect(screen.getByTestId('invalid-move-reason')).toHaveTextContent(warning);
      expect(getSquareCell(1, 0)).toHaveClass('invalid-move-shake');
      await choose('3');
      expect(screen.getByTestId('invalid-move-reason')).toHaveTextContent(warning);
      jest.spyOn(game.engine(), 'changePlacementCount').mockResolvedValueOnce(false);
      await choose('1');
      expect(screen.getByTestId('invalid-move-reason')).toHaveTextContent(warning);

      await choose('1');
      expect(game.engine().getGameState().moveHistory).toMatchObject([
        { type: 'place_ring', placementCount: 1 },
      ]);
      expect(screen.queryByTestId('invalid-move-reason')).toBeNull();
      expect(getSquareCell(1, 0)).not.toHaveClass('invalid-move-shake');
      expect(getSquareCell(1, 0)).toHaveClass('valid-move-cell');
      await click(getSquareCell(1, 0));
      expect(game.engine().getGameState().moveHistory[1]).toMatchObject({
        type: 'move_stack',
        to: { x: 1, y: 0 },
      });
    } finally {
      jest.useRealTimers();
    }
  });

  it.each([
    { existing: false, blocked: true, title: 'Player 1: jump over h8 ←' },
    { existing: false, blocked: false, title: 'Player 1: move 1 or more spaces' },
    { existing: true, blocked: true, title: 'Jump over h8 ←' },
    { existing: true, blocked: false, title: 'Now move 1 or more spaces' },
  ])(
    'explains a jump across joined sides (existing stack $existing, other way blocked $blocked)',
    async ({ existing, blocked, title }) => {
      const game = setup(2, true);
      const state = game.engine().getGameState();
      state.rulesOptions = { ...state.rulesOptions, boardEdges: 'joined' };
      state.board.edges = 'joined';
      addStack(state.board, { x: 7, y: 0 }, 2);
      state.players[1].ringsInHand--;
      if (existing) {
        addStack(state.board, { x: 0, y: 0 }, 1);
        state.players[0].ringsInHand--;
      }
      // From a8, left over h8 is a jump. Right reaches the same squares unless b8 is closed.
      const walls = ['7,7', '0,7', '1,7', '7,1', '0,1', '1,1'];
      if (blocked) walls.push('1,0');
      for (const key of walls) state.board.collapsedSpaces.set(key, 2);
      state.players[1].territorySpaces = walls.length;
      await game.restore(false, state);
      await act(async () => {
        fireEvent.click(getSquareCell(0, 0));
      });
      const moves = game.engine().getValidMoves(1);
      if (existing) {
        expect(game.engine().getGameState().currentPhase).toBe('ring_placement');
        expect(moves.some((move) => move.type === 'skip_placement')).toBe(true);
      } else {
        const toG8 = moves.filter(({ to }) => to.x === 6 && to.y === 0);
        expect(toG8).toContainEqual(
          expect.objectContaining({
            type: 'overtaking_capture',
            captureTarget: { x: 7, y: 0 },
            direction: { x: -1, y: 0 },
          })
        );
        expect(toG8.some((move) => move.type === 'move_stack')).toBe(!blocked);
      }
      const guide = screen.getByTestId('turn-guide');
      expect(within(guide).getByRole('heading')).toHaveAccessibleName(title);
      if (existing)
        expect(guide).toHaveTextContent('To add a ring instead, press the stack again.');
      if (!blocked) expect(guide).toHaveTextContent('Jumping over a stack takes its top ring.');
      fireEvent.click(screen.getByTestId('turn-guide-help'));
      const lesson = screen.getByRole('dialog', {
        name: blocked ? 'Jumping a stack' : 'Moving a stack',
      });
      fireEvent.click(within(lesson).getByRole('button', { name: 'Close' }));
      await act(async () => {
        fireEvent.click(getSquareCell(6, 0));
      });
      if (!blocked) {
        const choice = screen.getByRole('dialog', { name: 'Which way?' });
        await act(async () => {
          fireEvent.click(within(choice).getByRole('button', { name: /^Go left, over the edge/ }));
        });
      }
      expect(game.engine().getGameState().moveHistory[0].type).toBe(
        existing ? 'skip_placement' : 'place_ring'
      );
      expect(game.engine().getGameState().moveHistory[1]).toMatchObject({
        type: 'overtaking_capture',
        to: { x: 6, y: 0 },
        direction: { x: -1, y: 0 },
      });
    }
  );

  it('waits for the ring choice even when all three moves land on the same square', async () => {
    const game = setup(2, true);
    const position = game.engine().getGameState();
    position.currentPhase = 'movement';
    position.rulesOptions = { ...position.rulesOptions, leaveRing: 'either' };
    position.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [1, 2],
      controllingPlayer: 1,
      stackHeight: 2,
      capHeight: 1,
    });
    for (const player of position.players) player.ringsInHand--;
    for (const key of ['0,1', '1,1', '3,0']) position.board.collapsedSpaces.set(key, 2);
    position.players[1].territorySpaces = 3;
    jest.useFakeTimers();
    await game.restore(false, position);
    const engine = game.engine();
    const moves = engine.getValidMoves(1);
    expect(moves.map((move) => move.leaves)).toEqual([undefined, 'top', 'bottom']);
    for (const move of moves) {
      expect(move).toMatchObject({ type: 'move_stack', to: { x: 2, y: 0 } });
    }
    await waitForLanding();
    expect(engine.getGameState().moveHistory).toHaveLength(0);
    fireEvent.click(getSquareCell(0, 0));
    for (const end of ['top', 'bottom']) {
      fireEvent.contextMenu(getSquareCell(0, 0));
      expect(screen.getByTestId('turn-guide')).toHaveTextContent(`leaves its ${end} ring`);
      fireEvent.click(screen.getByTestId('turn-guide-help'));
      const lesson = screen.getByRole('dialog', { name: 'Moving a stack' });
      expect(lesson).toHaveTextContent('top or bottom ring instead of a marker');
      expect(lesson).not.toHaveTextContent('You leave a marker behind.');
      fireEvent.click(within(lesson).getByRole('button', { name: 'Close' }));
    }
    await waitForLanding();
    expect(engine.getGameState().moveHistory).toHaveLength(0);
    await act(async () => {
      fireEvent.click(getSquareCell(2, 0));
    });
    const after = engine.getGameState();
    expect(after.moveHistory[0]).toMatchObject({ type: 'move_stack', leaves: 'bottom' });
    expect(after.board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(after.board.stacks.get('2,0')?.rings).toEqual([1]);
  });

  it.each(['two clicks', 'double click', 'count dialog'])(
    'keeps the landing manual while a different ring count is possible after %s',
    async (method) => {
      const game = setup(2, true);
      const position = game.engine().getGameState();
      for (const key of ['0,1', '1,1', '3,0']) position.board.collapsedSpaces.set(key, 2);
      position.players[1].territorySpaces = 3;
      await game.restore(false, position);
      jest.useFakeTimers();
      try {
        if (method === 'double click') {
          await act(async () => {
            fireEvent.doubleClick(getSquareCell(0, 0));
          });
        } else if (method === 'count dialog') {
          fireEvent.contextMenu(getSquareCell(0, 0));
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: 'Place' }));
          });
        } else {
          for (let count = 1; count <= 2; count++) {
            await act(async () => {
              fireEvent.click(getSquareCell(0, 0));
            });
          }
        }
        expect(game.engine().getGameState().moveHistory).toMatchObject([
          { type: 'place_ring', placementCount: 2 },
        ]);
        expect(game.engine().getValidMoves(1)).toMatchObject([{ type: 'move_stack' }]);
        await waitForLanding();
        expect(game.engine().getGameState().moveHistory).toMatchObject([
          { type: 'place_ring', placementCount: 2 },
        ]);
        expect(game.engine().getPlacementChoice()?.counts).toEqual([1, 2]);
        const group = screen.getByRole('group', { name: 'Rings to place' });
        expect(within(group).getByRole('button', { name: '2' })).toHaveAttribute(
          'aria-pressed',
          'true'
        );
        await act(async () => {
          fireEvent.click(within(group).getByRole('button', { name: '1' }));
        });
        expect(game.engine().getGameState().moveHistory).toMatchObject([
          { type: 'place_ring', placementCount: 1 },
        ]);
        expect(game.engine().getGameState().board.stacks.get('0,0')?.rings).toEqual([1]);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('finishes a saved blocked turn with the requested cap and an explicit history', async () => {
    const game = setup(2, true);
    jest.useFakeTimers();
    const state = game.engine().getGameState();
    state.players[0].ringsInHand = 0;
    state.players[1].eliminatedRings = 15;
    state.totalRingsEliminated = 15;
    state.players[1].territorySpaces = 6;
    for (const key of ['1,0', '0,1', '1,1', '6,7', '7,6', '6,6'])
      state.board.collapsedSpaces.set(key, 2);
    for (const [n, height] of [
      [0, 2],
      [7, 1],
    ]) {
      state.board.stacks.set(n + ',' + n, {
        position: { x: n, y: n },
        rings: Array(height).fill(1),
        stackHeight: height,
        controllingPlayer: 1,
        capHeight: height,
      });
    }
    await game.restore(false, state);
    for (const reset of [false, true]) {
      if (reset)
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
        });
      const engine = game.engine();
      const snapshot = () => [
        engine.getGameState().currentPhase,
        game.state().sandboxPendingChoice?.type,
        ...engine.getGameState().moveHistory.map((m) => m.type),
      ];
      expect(engine.getValidMoves(1).map((m) => m.type)).toEqual(['no_placement_action']);
      if (reset) {
        // Commit each step before the next timer can run.
        await waitForLanding();
        await waitForLanding();
      } else {
        await act(async () => {
          fireEvent.click(getSquareCell(0, 0));
        });
      }
      expect(snapshot()).toEqual([
        'territory_processing',
        'region_order',
        'no_placement_action',
        'no_movement_action',
        'no_line_action',
      ]);
      await act(async () => {
        fireEvent.click(screen.getByTestId('sandbox-skip-territory-button'));
      });
      expect(snapshot()).toEqual([
        'forced_elimination',
        'ring_elimination',
        'no_placement_action',
        'no_movement_action',
        'no_line_action',
        'skip_territory_processing',
      ]);
      await act(async () => {
        fireEvent.click(getSquareCell(7, 7));
      });
      expect(snapshot()).toEqual([
        'ring_placement',
        undefined,
        'no_placement_action',
        'no_movement_action',
        'no_line_action',
        'skip_territory_processing',
        'forced_elimination',
      ]);
      expect(engine.getGameState().currentPlayer).toBe(2);
      expect(engine.getGameState().board.stacks.has('7,7')).toBe(false);
    }
  });

  it('keeps a declined preset editable when there was no game', async () => {
    const game = setup();
    act(() => game.actions().resetToSetup());
    jest.mocked(checkOpponents).mockResolvedValueOnce(null);
    await game.visit('/sandbox?preset=sq8-1h-1ai');
    expect(game.state().sandboxEngine).toBeNull();
    expect(game.state().config.playerTypes.slice(0, 2)).toEqual(['human', 'ai']);
    expect(game.state().sandboxMode).toBe('debug');
  });

  it.each([false, true])(
    'pays the loaded board without resolving an old choice (visited Help: %s)',
    async (visitHelp) => {
      const game = setup();
      const old = game.engine();
      const answered = game.request();
      await game.restore();
      if (visitHelp) {
        await game.visit('/help');
        await game.visit('/sandbox');
      }
      expect(game.engine()).not.toBe(old);
      await act(async () => {
        game.view().onCellClick(stack);
      });
      expect(
        game
          .engine()
          .getGameState()
          .moveHistory.map((move) => move.type)
      ).toEqual(['choose_territory_option', 'eliminate_rings_from_stack']);
      expect(game.engine().getGameState().totalRingsEliminated).toBe(2);
      expect(answered).not.toHaveBeenCalled();
      expect(game.state().sandboxPendingChoice).toBeNull();
    }
  );

  it.each([
    { path: 'Change setup', missing: false },
    { path: 'Play again', missing: false },
    { path: 'Change setup', missing: true },
    { path: 'Play again', missing: true },
  ])(
    'starts a playable game with its own history after $path (missing opening: $missing)',
    async ({ path, missing }) => {
      const game = setup(2, true);
      const place = async () => {
        await act(async () => {
          fireEvent.click(getSquareCell(cell.x, cell.y));
        });
        expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
      };
      const move = async () => {
        await act(async () => {
          fireEvent.click(getSquareCell(cell.x + 1, cell.y));
        });
        expect(game.engine().getGameState().moveHistory.length).toBeGreaterThan(0);
      };
      const scrubber = async () => {
        if (!screen.queryByLabelText('Move scrubber')) {
          fireEvent.click(screen.getByText('More'));
          fireEvent(screen.getByTestId('sandbox-advanced-sidebar-panels'), new Event('toggle'));
        }
        return screen.findByLabelText('Move scrubber');
      };

      if (missing) {
        // Restore a position from a custom opening without its starting snapshot.
        const saved = game.engine().getGameState();
        saved.board.stacks.set('0,0', {
          position: { x: 0, y: 0 },
          rings: [2],
          controllingPlayer: 2,
          stackHeight: 1,
          capHeight: 1,
        });
        saved.players[1].ringsInHand--;
        await game.restore(false, saved);
      }
      await place();
      await move();
      if (missing) await game.restore(false, game.engine().getGameState());
      const first = game.engine();
      expect(first.getStateAtMoveIndex(0) === null).toBe(missing);
      const prior = await scrubber();
      fireEvent.change(prior, { target: { value: '0' } });
      expect(game.view().isInReplayMode).toBe(!missing);
      if (missing) expect(prior).toBeDisabled();

      if (path === 'Change setup') {
        game.changeSetup();
        fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
      } else {
        const result = await game.finishOnTime(first);
        const again = result.getByRole('button', { name: 'Play again' });
        await act(async () => {
          fireEvent.click(again);
        });
      }
      await screen.findByTestId('board-view');
      expect(game.engine()).not.toBe(first);
      expect(game.engine().getGameState().moveHistory).toHaveLength(0);
      await place();
      expect(game.view().isInReplayMode).toBe(false);
      await move();
      const current = await scrubber();
      expect(current).toBeEnabled();
      fireEvent.change(current, { target: { value: '0' } });
      expect(game.view().isInReplayMode).toBe(true);
      expect(current).toHaveValue('0');
    }
  );

  it.each([false, true])(
    'requires a deliberate claim inside a saved region before payment (two regions %s)',
    async (two) => {
      const game = setup(2, true);
      const position = game.engine().getGameState();
      position.currentPhase = 'territory_processing';
      // One stack pays here, so this is a game of sudden death.
      delete position.rulesOptions?.territoryClaim;
      position.players[0].ringsInHand -= 2;
      addStack(position.board, stack, 1, 2);
      addMarker(position.board, { x: 6, y: 0 }, 1);
      addMarker(position.board, { x: 6, y: 1 }, 1);
      addMarker(position.board, { x: 7, y: 2 }, 1);
      if (two) {
        addMarker(position.board, { x: 0, y: 6 }, 1);
        addMarker(position.board, { x: 1, y: 7 }, 1);
      }
      addMarker(position.board, { x: 3, y: 4 }, 1);
      position.moveHistory = [
        createTestMove(1, { type: 'move_stack', from: { x: 3, y: 4 }, to: stack }) as Move,
      ];
      await game.restore(false, position);
      const engine = game.engine();
      expect(engine.getGameState().currentPhase).toBe('territory_processing');
      const claims = engine.getValidMoves(1).filter((m) => m.type === 'choose_territory_option');
      expect(claims).toHaveLength(two ? 2 : 1);
      const submit = jest.spyOn(engine, 'applyCanonicalMove');
      // A tap on the stack or an empty square cannot buy the region.
      await act(async () => {
        fireEvent.click(getSquareCell(stack.x, stack.y));
        fireEvent.click(getSquareCell(3, 3));
      });
      expect(submit).not.toHaveBeenCalled();
      expect(engine.getGameState().moveHistory).toHaveLength(1);

      await act(async () => {
        fireEvent.click(getSquareCell(7, 1));
      });
      expect(submit).toHaveBeenCalledTimes(1);
      const after = engine.getGameState();
      expect(after.moveHistory[1]?.type).toBe('choose_territory_option');
      expect(after.board.collapsedSpaces.get('7,0')).toBe(1);
      expect(after.board.collapsedSpaces.get('7,1')).toBe(1);
      expect(after.board.collapsedSpaces.has('0,7')).toBe(false);
      expect(after.board.stacks.get('5,4')?.capHeight).toBe(2);
      expect(engine.getValidMoves(1).map((m) => m.type)).toContain('eliminate_rings_from_stack');
      await act(async () => {
        fireEvent.click(getSquareCell(stack.x, stack.y));
      });
      expect(engine.getGameState().moveHistory[2]?.type).toBe('eliminate_rings_from_stack');
      expect(engine.getGameState().board.stacks.has('5,4')).toBe(false);
    }
  );

  it('waits for the visible region decision on a blocked turn before accepting a claim', async () => {
    const game = setup(2, true);
    jest.useFakeTimers();
    const state = game.engine().getGameState();
    state.players[0].ringsInHand = 0;
    state.players[1].eliminatedRings = 15;
    state.totalRingsEliminated = 15;
    state.players[1].territorySpaces = 6;
    for (const key of ['1,0', '0,1', '1,1', '6,7', '7,6', '6,6'])
      state.board.collapsedSpaces.set(key, 2);
    for (const [n, height] of [
      [0, 2],
      [7, 1],
    ]) {
      state.board.stacks.set(n + ',' + n, {
        position: { x: n, y: n },
        rings: Array(height).fill(1),
        stackHeight: height,
        controllingPlayer: 1,
        capHeight: height,
      });
    }
    await game.restore(false, state);
    const engine = game.engine();
    const submit = jest.spyOn(engine, 'applyCanonicalMove');
    const snapshot = () => [
      engine.getGameState().currentPhase,
      game.state().sandboxPendingChoice?.type,
      ...engine.getGameState().moveHistory.map((m) => m.type),
    ];
    expect(engine.getValidMoves(1).map((m) => m.type)).toEqual(['no_placement_action']);
    await act(async () => {
      fireEvent.click(getSquareCell(0, 0));
      fireEvent.click(getSquareCell(0, 0));
      // The engine is waiting for the human, but the UI still shows the old board.
      expect(typeof game.resolver()).toBe('function');
      const offer = engine.getValidMoves(1).find((m) => m.type === 'choose_territory_option');
      const inside = offer?.disconnectedRegions?.[0]?.spaces[0];
      if (!inside) throw new Error('Expected a legal region on the blocked board');
      fireEvent.click(getSquareCell(inside.x, inside.y));
    });
    expect(submit.mock.calls.map(([move]) => move.type)).toEqual([
      'no_placement_action',
      'no_movement_action',
    ]);
    expect(typeof game.resolver()).toBe('function');
    expect(snapshot()).toEqual([
      'territory_processing',
      'region_order',
      'no_placement_action',
      'no_movement_action',
      'no_line_action',
    ]);
    await act(async () => {
      fireEvent.click(screen.getByTestId('sandbox-skip-territory-button'));
    });
    expect(snapshot()).toEqual([
      'forced_elimination',
      'ring_elimination',
      'no_placement_action',
      'no_movement_action',
      'no_line_action',
      'skip_territory_processing',
    ]);
    await act(async () => {
      fireEvent.click(getSquareCell(7, 7));
    });
    expect(snapshot()).toEqual([
      'ring_placement',
      undefined,
      'no_placement_action',
      'no_movement_action',
      'no_line_action',
      'skip_territory_processing',
      'forced_elimination',
    ]);
    expect(submit).toHaveBeenCalledTimes(2);
    expect(game.resolver()).toBeNull();
    expect(engine.getGameState().currentPlayer).toBe(2);
    expect(engine.getGameState().board.stacks.has('7,7')).toBe(false);
  });

  it('allows a legal opening placement after Change setup during a capture', async () => {
    const game = setup();
    const old = game.request();
    game.changeSetup();
    game.start();
    expect(game.engine().getLegalPlacementCounts(cell)).toContain(1);
    await act(async () => {
      game.view().onCellClick(cell);
    });
    expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
    expect(old).not.toHaveBeenCalled();
  });

  it.each(
    ['change setup', 'return', 'restart', 'rematch', 'flag'].flatMap((path) =>
      [false, true].map((visitHelp) => ({ path, visitHelp }))
    )
  )(
    'retires unanswered choices on $path (visited Help: $visitHelp)',
    async ({ path, visitHelp }) => {
      const game = setup();
      const answered = game.request();
      if (visitHelp) {
        await game.visit('/help');
        await game.visit('/sandbox');
      }
      if (path === 'change setup') game.changeSetup();
      if (path === 'return') act(() => game.actions().resetToSetup());
      if (path === 'restart') game.start();
      if (path === 'rematch')
        await act(async () => {
          await game.actions().rematch();
        });
      if (path === 'flag') game.flag();
      expect(game.state().sandboxCaptureChoice).toBeNull();
      expect(game.state().sandboxCaptureTargets).toEqual([]);
      expect(game.resolver()).toBeNull();
      expect(answered).not.toHaveBeenCalled();
      if (path === 'flag') {
        expect(game.engine().getGameState().gameStatus).toBe('completed');
        return;
      }
      if (!game.state().sandboxEngine) game.start();
      const current = game.request();
      await act(async () => {
        game.view().onCellClick(cell);
      });
      expect(current).toHaveBeenCalledTimes(1);
      expect(answered).not.toHaveBeenCalled();
    }
  );
});
