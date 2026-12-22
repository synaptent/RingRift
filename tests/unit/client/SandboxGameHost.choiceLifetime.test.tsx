import React from 'react';
import { act, render } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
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
  checkOpponents: async () => 'service',
}));
jest.mock('../../../src/client/hooks/useSandboxAIServiceStatus', () => ({
  useSandboxAIServiceStatus: () => ({ state: {}, actions: { resetForNewGame: jest.fn() } }),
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

function setup() {
  const lifetime = jest.spyOn(lifecycle, 'useSandboxGameLifecycle');
  const interact = jest.spyOn(interactions, 'useSandboxInteractions');
  const surface = jest.spyOn(board, 'SandboxBoardSection').mockReturnValue(null);
  const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
  jest.spyOn(sidebar, 'SandboxGameSidebar').mockReturnValue(null);
  const readClock = clock.useSandboxClock;
  let flagged = false;
  jest.spyOn(clock, 'useSandboxClock').mockImplementation((...args) => {
    const value = readClock(...args);
    return flagged ? { ...value, flaggedPlayer: 1 } : value;
  });

  let state!: ReturnType<typeof useSandbox>;
  function Host(): React.ReactElement {
    state = useSandbox();
    return <SandboxGameHost />;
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
  act(() =>
    state.setConfig({
      ...state.config,
      boardType: 'square8',
      numPlayers: 2,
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

  async function restore() {
    const position = engine().getGameState();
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
    const select = modal.mock.calls.at(-1)?.[0].onSelectScenario;
    if (!select) throw new Error('No scenario picker');
    await act(async () => {
      await select({
        id: 'payment',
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
    expect(state.sandboxPendingChoice?.type).toBe('ring_elimination');
  }
  function flag() {
    flagged = true;
    act(() => state.setSandboxStateVersion((v) => v + 1));
  }
  return { state: () => state, actions, engine, view, resolver, start, request, restore, flag };
}

describe('sandbox choice lifetime across game boundaries', () => {
  afterEach(() => {
    jest.restoreAllMocks();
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
