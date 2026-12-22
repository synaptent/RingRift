import React from 'react';
import { act, render } from '@testing-library/react';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { MemoryRouter, useNavigate, Route, Routes } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as lifecycle from '../../../src/client/hooks/useSandboxGameLifecycle';
import * as interactions from '../../../src/client/hooks/useSandboxInteractions';
import * as clock from '../../../src/client/hooks/useSandboxClock';
import * as board from '../../../src/client/components/sandbox/SandboxBoardSection';
import * as sidebar from '../../../src/client/components/sandbox/SandboxGameSidebar';
import * as picker from '../../../src/client/components/ScenarioPickerModal';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null }),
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
  useSandboxPersistence: () => ({ initialGameStateRef: { current: null }, syncState: {} }),
}));
jest.mock('../../../src/client/sandbox/sandboxRulesUxTelemetry', () => ({
  logSandboxScenarioLoaded: jest.fn(),
  logSandboxScenarioCompleted: jest.fn(),
}));

const stack = { x: 5, y: 4 };
const cell = { x: 3, y: 2 };

function setup(numPlayers = 2) {
  jest.mocked(checkOpponents).mockReset().mockResolvedValue('service');
  const lifetime = jest.spyOn(lifecycle, 'useSandboxGameLifecycle');
  const interact = jest.spyOn(interactions, 'useSandboxInteractions');
  const surface = jest.spyOn(board, 'SandboxBoardSection').mockReturnValue(null);
  const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
  const side = jest.spyOn(sidebar, 'SandboxGameSidebar').mockReturnValue(null);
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

  async function restore(withPayment = true) {
    const position = engine().getGameState();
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
        category: 'custom',
        tags: [],
        boardType: 'square8',
        playerCount: 2,
        createdAt: '2026-01-01T00:00:00Z',
        source: 'custom',
        state: serializeGameState(position),
      });
    });
    if (withPayment) expect(state.sandboxPendingChoice?.type).toBe('ring_elimination');
    else expect(state.sandboxPendingChoice).toBeNull();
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
  const scenario = () => side.mock.calls.at(-1)?.[0].lastLoadedScenario?.id;
  return {
    visit,
    scenario,
    state: () => state,
    actions,
    engine,
    view,
    resolver,
    start,
    request,
    restore,
    flag,
  };
}

describe('sandbox choice lifetime across game boundaries', () => {
  afterEach(() => {
    jest.restoreAllMocks();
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
        await game.visit('/sandbox?preset=learn-basics');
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

  it('retains the active scenario and its decision if a preset is declined', async () => {
    const game = setup();
    await game.restore(false);
    const chosen = game.request();
    expect(game.scenario()).toBe('practice');
    const waiting = game.resolver();
    jest.mocked(checkOpponents).mockResolvedValueOnce(null);
    await game.visit('/sandbox?preset=learn-basics');
    expect(game.scenario()).toBe('practice');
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
    await game.visit('/sandbox?preset=learn-basics');
    await game.visit('/sandbox?preset=hex8-2h');
    expect(check).toHaveBeenCalledTimes(1);
    expect(game.engine()).toBe(old);
    expect(game.scenario()).toBe('practice');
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
    expect(game.state().sandboxMode).toBe('beginner');
    expect(game.scenario()).toBeUndefined();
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
    await game.visit('/sandbox?preset=learn-basics');
    act(() => game.view().onChangeSetup());
    await act(async () => {
      reply();
    });
    expect(game.state().sandboxEngine).toBeNull();
    expect(game.state().config).toEqual(prior);
  });

  it('keeps a declined preset editable when there was no game', async () => {
    const game = setup();
    act(() => game.actions().resetToSetup());
    jest.mocked(checkOpponents).mockResolvedValueOnce(null);
    await game.visit('/sandbox?preset=learn-basics');
    expect(game.state().sandboxEngine).toBeNull();
    expect(game.state().config.playerTypes.slice(0, 2)).toEqual(['human', 'ai']);
    expect(game.state().sandboxMode).toBe('beginner');
  });

  it('pays the loaded board without resolving an old choice', async () => {
    const game = setup();
    const old = game.engine();
    const answered = game.request();
    await game.restore();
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
  });

  it('allows a legal opening placement after Change Setup during a capture', async () => {
    const game = setup();
    const old = game.request();
    act(() => game.view().onChangeSetup());
    game.start();
    expect(game.engine().getLegalPlacementCounts(cell)).toContain(1);
    await act(async () => {
      game.view().onCellClick(cell);
    });
    expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
    expect(old).not.toHaveBeenCalled();
  });

  it.each(['change setup', 'return', 'restart', 'rematch', 'flag'])(
    'retires unanswered choices on %s',
    async (path) => {
      const game = setup();
      const answered = game.request();
      if (path === 'change setup') act(() => game.view().onChangeSetup());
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
