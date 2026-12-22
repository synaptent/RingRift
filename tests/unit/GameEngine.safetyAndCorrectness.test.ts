import { GameEngine } from '../../src/server/game/GameEngine';
import type { PlayerInteractionManager } from '../../src/server/game/PlayerInteractionManager';
import * as turnOrchestrator from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Move, Player, TimeControl } from '../../src/shared/types/game';

function makePlayers(): Player[] {
  return [
    {
      id: 'p1',
      username: 'Alice',
      type: 'human',
      playerNumber: 1,
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'Bob',
      type: 'human',
      playerNumber: 2,
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
}

const DEFAULT_TC: TimeControl = {
  type: 'rapid',
  initialTime: 600,
  increment: 5,
};

describe('GameEngine safety, isolation, and correctness regressions', () => {
  it('getGameState deep-clones nested board stacks, markers, territories, and formedLines', () => {
    const engine = new GameEngine('g-clone', 'square8', makePlayers(), DEFAULT_TC);
    const internalState = (
      engine as unknown as { gameState: ReturnType<GameEngine['getGameState']> }
    ).gameState;
    internalState.board.stacks.set('2,2', {
      position: { x: 2, y: 2 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    internalState.board.markers.set('3,3', {
      player: 1,
      position: { x: 3, y: 3 },
      type: 'regular',
    });
    internalState.board.territories.set('t1', {
      spaces: [{ x: 0, y: 0 }],
      controllingPlayer: 1,
      isDisconnected: true,
    });
    internalState.board.formedLines.push({
      positions: [
        { x: 0, y: 0 },
        { x: 1, y: 0 },
      ],
      player: 1,
      length: 2,
      direction: { x: 1, y: 0 },
    });

    const snapshot = engine.getGameState();
    const snapStack = snapshot.board.stacks.get('2,2');
    const snapMarker = snapshot.board.markers.get('3,3');
    const snapTerritory = snapshot.board.territories.get('t1');
    expect(snapStack).toBeDefined();
    expect(snapMarker).toBeDefined();
    expect(snapTerritory).toBeDefined();
    if (snapStack) {
      snapStack.rings.push(99);
      snapStack.position.x = 99;
    }
    if (snapMarker) {
      snapMarker.position.y = 99;
    }
    if (snapTerritory) {
      snapTerritory.spaces.push({ x: 7, y: 7 });
    }
    snapshot.board.formedLines[0].positions.push({ x: 2, y: 0 });

    const fresh = engine.getGameState();
    expect(fresh.board.stacks.get('2,2')?.rings).toEqual([1, 1]);
    expect(fresh.board.stacks.get('2,2')?.position).toEqual({ x: 2, y: 2 });
    expect(fresh.board.markers.get('3,3')?.position).toEqual({ x: 3, y: 3 });
    expect(fresh.board.territories.get('t1')?.spaces).toEqual([{ x: 0, y: 0 }]);
    expect(fresh.board.formedLines[0].positions).toHaveLength(2);
    engine.stopClocks();
  });

  it('startGame refuses to resurrect completed, abandoned, active, or empty-player games', () => {
    const engine = new GameEngine('g-start', 'square8', makePlayers(), DEFAULT_TC);
    expect(engine.startGame()).toBe(true);
    // Already active: second startGame must return false
    expect(engine.startGame()).toBe(false);

    // Completed game must NOT be resurrected back to active
    const resign = engine.resignPlayer(1);
    expect(resign.success).toBe(true);
    expect(engine.getGameState().gameStatus).toBe('completed');
    expect(engine.startGame()).toBe(false);
    expect(engine.getGameState().gameStatus).toBe('completed');

    // Empty-player engine must not start
    const emptyEngine = new GameEngine('g-empty', 'square8', [], DEFAULT_TC);
    expect(emptyEngine.startGame()).toBe(false);
    engine.stopClocks();
    emptyEngine.stopClocks();
  });

  it('restorePlayerClocks is atomic and does not partially mutate clocks on invalid later entry', () => {
    const engine = new GameEngine('g-clocks', 'square8', makePlayers(), DEFAULT_TC);
    expect(() =>
      engine.restorePlayerClocks([
        { id: 'p1', playerNumber: 1, type: 'human', timeRemaining: 123_456 },
        { id: 'p2', playerNumber: 2, type: 'human', timeRemaining: -5 },
      ])
    ).toThrow('Invalid saved player clock');

    const state = engine.getGameState();
    expect(state.players[0].timeRemaining).toBe(600_000);
    expect(state.players[1].timeRemaining).toBe(600_000);
    engine.stopClocks();
  });

  it('getValidMoves guards against infinite recursion when ACTIVE_NO_MOVES cannot be resolved', () => {
    const engine = new GameEngine('g-nomoves', 'square8', makePlayers(), DEFAULT_TC);
    engine.startGame();
    const internal = engine as unknown as {
      gameState: ReturnType<GameEngine['getGameState']>;
      resolveBlockedStateForCurrentPlayerForTesting: () => void;
    };
    internal.gameState.currentPhase = 'movement';
    const sharedSpy = jest.spyOn(turnOrchestrator, 'getValidMoves').mockReturnValue([]);
    // Simulate a resolver that returns without leaving active state
    const resolveSpy = jest
      .spyOn(internal, 'resolveBlockedStateForCurrentPlayerForTesting')
      .mockImplementation(() => {
        // intentionally no-op to simulate unresolvable blocked state
      });

    try {
      expect(() => engine.getValidMoves(1)).not.toThrow();
      expect(engine.getValidMoves(1)).toEqual([]);
      expect(resolveSpy).toHaveBeenCalledTimes(2);
    } finally {
      sharedSpy.mockRestore();
      resolveSpy.mockRestore();
      engine.stopClocks();
    }
  });

  it('resolveBlockedStateForCurrentPlayerForTesting handles out-of-range currentPlayer safely', () => {
    const engine = new GameEngine('g-badidx', 'square8', makePlayers(), DEFAULT_TC);
    engine.startGame();
    const internal = engine as unknown as {
      gameState: ReturnType<GameEngine['getGameState']>;
    };
    internal.gameState.players[0].ringsInHand = 0;
    internal.gameState.players[1].ringsInHand = 0;
    // Put a stack owned by player 99 so stacks.size > 0 and nobody has legal moves
    internal.gameState.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [99],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 99,
    });
    internal.gameState.currentPlayer = 99;

    expect(() => engine.resolveBlockedStateForCurrentPlayerForTesting()).not.toThrow();
    engine.stopClocks();
  });

  it('stepAutomaticPhasesForTesting does not hang infinitely if advanceGame makes no progress', async () => {
    const engine = new GameEngine('g-auto', 'square8', makePlayers(), DEFAULT_TC);
    engine.startGame();
    const internal = engine as unknown as {
      gameState: ReturnType<GameEngine['getGameState']>;
      advanceGame: () => void;
    };
    internal.gameState.currentPhase = 'line_processing';
    jest.spyOn(engine, 'getValidMoves').mockReturnValue([]);
    const advanceSpy = jest.spyOn(internal, 'advanceGame').mockImplementation(() => {
      // Simulate stalled advanceGame that fails to change phase
    });

    await engine.stepAutomaticPhasesForTesting();
    expect(advanceSpy.mock.calls.length).toBeLessThanOrEqual(64);
    engine.stopClocks();
  });

  it('decisionHandler matches region_order by representativePosition and regionId=skip without undefined moveId false-match', async () => {
    const requestChoice = jest.fn();
    const fakeInteraction = { requestChoice } as unknown as PlayerInteractionManager;
    const engine = new GameEngine(
      'g-region',
      'square8',
      makePlayers(),
      DEFAULT_TC,
      true,
      fakeInteraction
    );
    const adapter = (
      engine as unknown as {
        createAdapterForCurrentGame: () => {
          deps: {
            decisionHandler: {
              requestDecision: (decision: {
                type: string;
                player: number;
                options: Move[];
              }) => Promise<Move>;
            };
          };
        };
      }
    ).createAdapterForCurrentGame();
    // Access decisionHandler via adapter internal deps field
    const handler = adapter.deps.decisionHandler;

    const regionMoveA = {
      id: '',
      type: 'choose_territory_option',
      player: 1,
      to: { x: 0, y: 0 },
      disconnectedRegions: [
        { spaces: [{ x: 0, y: 0 }], controllingPlayer: 1, isDisconnected: true },
      ],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;
    const regionMoveB = {
      id: '',
      type: 'choose_territory_option',
      player: 1,
      to: { x: 4, y: 4 },
      disconnectedRegions: [
        { spaces: [{ x: 4, y: 4 }], controllingPlayer: 1, isDisconnected: true },
      ],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;
    const skipMove = {
      id: '',
      type: 'skip_territory_processing',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    // Case 1: Player chooses region B by representativePosition with moveId omitted -> must pick regionMoveB, NOT skipMove!
    requestChoice.mockResolvedValueOnce({
      selectedOption: {
        regionId: 'region-1',
        size: 1,
        representativePosition: { x: 4, y: 4 },
        moveId: '',
      },
    });
    const chosen1 = await handler.requestDecision({
      type: 'region_order',
      player: 1,
      options: [regionMoveA, regionMoveB, skipMove],
    });
    expect(chosen1).toBe(regionMoveB);

    // Case 2: Player chooses skip via regionId='skip' with empty moveId -> must pick skipMove, NOT regionMoveA at (0,0)!
    requestChoice.mockResolvedValueOnce({
      selectedOption: {
        regionId: 'skip',
        size: 0,
        representativePosition: { x: 0, y: 0 },
        moveId: '',
      },
    });
    const chosen2 = await handler.requestDecision({
      type: 'region_order',
      player: 1,
      options: [regionMoveA, regionMoveB, skipMove],
    });
    expect(chosen2).toBe(skipMove);

    // Case 3: ring_elimination with empty moveIds must match by stackPosition, NOT blindly pick first option!
    const elimA = {
      id: '',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: 1, y: 1 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;
    const elimB = {
      id: '',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: 5, y: 5 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;
    requestChoice.mockResolvedValueOnce({
      selectedOption: {
        stackPosition: { x: 5, y: 5 },
        capHeight: 1,
        totalHeight: 1,
        ringsToEliminate: 1,
        moveId: '',
      },
    });
    const chosen3 = await handler.requestDecision({
      type: 'elimination_target',
      player: 1,
      options: [elimA, elimB],
    });
    expect(chosen3).toBe(elimB);
    engine.stopClocks();
  });

  it('processMoveViaAdapter stops all clocks on victory and skips clock mutation while recovering', async () => {
    const engine = new GameEngine('g-vic', 'square8', makePlayers(), DEFAULT_TC);
    engine.startGame();
    const internal = engine as unknown as {
      recovering: boolean;
      clockManager: { stopAllTimers: () => void; stopTimerAndGetElapsed: (p: number) => number };
      createAdapterForCurrentGame: (cb?: (m: Move) => void) => {
        processMove: (m: Move) => Promise<{
          success: boolean;
          victoryResult?: { winner: number; reason: string; finalScore: unknown };
        }>;
      };
      processMoveViaAdapter: (m: Omit<Move, 'id' | 'timestamp' | 'moveNumber'>) => Promise<{
        success: boolean;
      }>;
    };

    const stopAllSpy = jest.spyOn(internal.clockManager, 'stopAllTimers');
    const stopElapsedSpy = jest
      .spyOn(internal.clockManager, 'stopTimerAndGetElapsed')
      .mockReturnValue(5_000);
    jest.spyOn(internal, 'createAdapterForCurrentGame').mockReturnValue({
      processMove: async () => ({
        success: true,
        victoryResult: {
          winner: 1,
          reason: 'ring_elimination',
          finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
        },
      }),
    });

    // While recovering, clocks must NOT be touched or credited increment
    internal.recovering = true;
    await internal.processMoveViaAdapter({
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      thinkTime: 0,
    });
    expect(stopElapsedSpy).not.toHaveBeenCalled();

    // During live play, victory must stop ALL clocks
    internal.recovering = false;
    await internal.processMoveViaAdapter({
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      thinkTime: 0,
    });
    expect(stopAllSpy).toHaveBeenCalled();
    engine.stopClocks();
  });
});
