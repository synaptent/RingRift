/**
 * RulesFacadeAndTurnEngine.safety.test.ts
 *
 * Regression tests for:
 * - RulesBackendFacade: single-execution in python mode when py.nextState is returned,
 *   isolating TS engine errors from Python fallback diagnostics, lightweight parity
 *   comparison without full py.nextState, and NaN py.sInvariant guard.
 * - TurnEngineAdapter: monotonic moveNumber across sequential auto-resolved no_*_action
 *   decisions, 3D hex coordinates for synthesized no_*_action moves, and avoiding
 *   emitting game:ended with undefined result.
 * - TurnEngine: skipping LPS tracking/victory overwrite after game has ended,
 *   empty players array guard in getNextPlayerNumber, and 2D/3D hex key parity in
 *   updatePerTurnStateAfterMove.
 */

import { RulesBackendFacade } from '../../src/server/game/RulesBackendFacade';
import { TurnEngineAdapter } from '../../src/server/game/turn/TurnEngineAdapter';
import {
  advanceGameForCurrentPlayer,
  updatePerTurnStateAfterMove,
  type PerTurnState,
  type TurnEngineDeps,
  type TurnEngineHooks,
} from '../../src/server/game/turn/TurnEngine';
import { computeProgressSnapshot, hashGameState } from '../../src/shared/engine';
import * as turnOrchestrator from '../../src/shared/engine/orchestration/turnOrchestrator';
import * as envFlags from '../../src/shared/utils/envFlags';
import * as parity from '../../src/server/utils/rulesParityMetrics';
import type { LpsTrackingState } from '../../src/shared/engine/lpsTracking';
import type { ProcessTurnResult } from '../../src/shared/engine/orchestration/types';
import type { GameState, Move } from '../../src/shared/types/game';
import { createTestGameState } from '../utils/fixtures';

describe('RulesBackendFacade safety regressions', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('calls engine.makeMove only ONCE in python mode when py.nextState is provided', async () => {
    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const mismatchSpy = jest
      .spyOn(parity, 'recordRulesParityMismatch')
      .mockImplementation(() => {});
    jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    const afterState = createTestGameState();
    let callCount = 0;

    const engine = {
      getGameState: jest.fn(() => beforeState),
      runningHumanClock: jest.fn(),
      makeMove: jest.fn(async () => {
        callCount += 1;
        // Real stateful GameEngine rejects the duplicate second call of the same move.
        if (callCount > 1) {
          return { success: false, error: 'Duplicate move applied twice', gameState: afterState };
        }
        return { success: true, gameState: afterState };
      }),
      makeMoveById: jest.fn(),
      getValidMoves: jest.fn(),
    };

    const pythonClient = {
      evaluateMove: jest.fn(async () => ({
        valid: true,
        nextState: afterState,
        stateHash: hashGameState(afterState),
        sInvariant: computeProgressSnapshot(afterState).S,
        gameStatus: afterState.gameStatus,
      })),
    };

    const facade = new RulesBackendFacade(engine, pythonClient);
    const result = await facade.applyMove({
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      thinkTime: 0,
    });

    expect(engine.makeMove).toHaveBeenCalledTimes(1);
    expect(result.success).toBe(true);
    expect(mismatchSpy).not.toHaveBeenCalled();
  });

  it('does not misclassify TS engine throws as Python failures or re-execute makeMove/makeMoveById', async () => {
    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const logSpy = jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    const candidateMove: Move = {
      id: 'm1',
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };

    const engine = {
      getGameState: jest.fn(() => beforeState),
      runningHumanClock: jest.fn(),
      makeMove: jest.fn(async () => {
        throw new Error('TS internal state error');
      }),
      makeMoveById: jest.fn(async () => {
        throw new Error('TS makeMoveById crash');
      }),
      getValidMoves: jest.fn(() => [candidateMove]),
    };

    const pythonClient = {
      evaluateMove: jest.fn(async () => ({
        valid: true,
        nextState: undefined,
      })),
    };

    const facade = new RulesBackendFacade(engine, pythonClient);

    await expect(
      facade.applyMove({
        type: 'place_ring',
        player: 1,
        to: { x: 0, y: 0 },
        thinkTime: 0,
      })
    ).rejects.toThrow('TS internal state error');

    await expect(facade.applyMoveById(1, 'm1')).rejects.toThrow('TS makeMoveById crash');

    expect(engine.makeMove).toHaveBeenCalledTimes(1);
    expect(engine.makeMoveById).toHaveBeenCalledTimes(1);
    expect(facade.getDiagnostics()).toEqual({
      pythonEvalFailures: 0,
      pythonBackendFallbacks: 0,
    });
    expect(logSpy).not.toHaveBeenCalled();
  });

  it('compares stateHash/gameStatus when py.nextState is omitted and ignores NaN py.sInvariant', async () => {
    jest.spyOn(envFlags, 'getRulesMode').mockReturnValue('python');
    const metricsSpy = jest.spyOn(parity, 'recordRulesParityMismatch').mockImplementation(() => {});
    jest.spyOn(parity, 'logRulesMismatch').mockImplementation(() => {});

    const beforeState = createTestGameState();
    const afterState = createTestGameState();

    const engine = {
      getGameState: jest.fn(() => beforeState),
      runningHumanClock: jest.fn(),
      makeMove: jest.fn(async () => ({ success: true, gameState: afterState })),
      makeMoveById: jest.fn(),
      getValidMoves: jest.fn(),
    };

    const pythonClient = {
      evaluateMove: jest.fn(async () => ({
        valid: true,
        nextState: undefined,
        stateHash: 'diverged-hash',
        sInvariant: Number.NaN,
        gameStatus: afterState.gameStatus,
      })),
    };

    const facade = new RulesBackendFacade(engine, pythonClient);
    await facade.applyMove({
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      thinkTime: 0,
    });

    expect(metricsSpy).toHaveBeenCalledWith({
      mismatchType: 'hash',
      suite: 'runtime_python_mode',
    });
    expect(metricsSpy).not.toHaveBeenCalledWith(
      expect.objectContaining({ mismatchType: 's_invariant' })
    );
  });
});

describe('TurnEngineAdapter safety regressions', () => {
  function completedTurn(nextState: GameState, processedMove: Move): ProcessTurnResult {
    return {
      nextState,
      status: 'complete',
      pendingDecision: undefined,
      victoryResult: undefined,
      metadata: {
        processedMove,
        durationMs: 1,
        phasesTraversed: [],
        linesDetected: 0,
        regionsProcessed: 0,
        sInvariantBefore: 0,
        sInvariantAfter: 0,
      },
    };
  }

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('assigns strictly increasing moveNumbers and 3D hex coordinates for sequential auto no_*_action decisions', async () => {
    const baseState = createTestGameState({
      boardType: 'hex8',
      board: {
        ...createTestGameState().board,
        type: 'hex8',
      },
      moveHistory: [],
    });

    const resolvedMoves: Move[] = [];
    jest
      .spyOn(turnOrchestrator, 'processTurnAsync')
      .mockImplementation(async (state, _move, delegates) => {
        const m1 = await delegates.resolveDecision({
          type: 'no_line_action_required',
          player: 1,
          options: [],
          context: { description: 'no line' },
        });
        const m2 = await delegates.resolveDecision({
          type: 'no_territory_action_required',
          player: 1,
          options: [],
          context: { description: 'no territory' },
        });
        resolvedMoves.push(m1, m2);
        return completedTurn(state, _move);
      });

    const adapter = new TurnEngineAdapter({
      stateAccessor: {
        getGameState: () => baseState,
        updateGameState: () => {},
        getPlayerInfo: () => ({ type: 'human' }),
      },
      decisionHandler: {
        requestDecision: async () => {
          throw new Error('should not be called');
        },
      },
    });

    await adapter.processMove({
      id: 'm1',
      type: 'move_stack',
      player: 1,
      from: { x: 0, y: 0, z: 0 },
      to: { x: 1, y: -1, z: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    });

    expect(resolvedMoves).toHaveLength(2);
    expect(resolvedMoves[0].moveNumber).toBe(2);
    expect(resolvedMoves[1].moveNumber).toBe(3);
    expect(resolvedMoves[0].id).not.toBe(resolvedMoves[1].id);
    expect(resolvedMoves[0].to).toEqual({ x: 0, y: 0, z: 0 });
    expect(resolvedMoves[1].to).toEqual({ x: 0, y: 0, z: 0 });
  });

  it('does not emit game:ended with undefined result when victoryResult has no winner', async () => {
    const baseState = createTestGameState();
    const emitted: Array<{ event: string; payload: unknown }> = [];

    jest
      .spyOn(turnOrchestrator, 'processTurnAsync')
      .mockImplementationOnce(async (state, move) => ({
        ...completedTurn(state, move),
        victoryResult: {
          isGameOver: true,
          winner: undefined,
          reason: 'stalemate_resolution',
          scores: [],
          tieBreaker: undefined,
        },
      }));

    const adapter = new TurnEngineAdapter({
      stateAccessor: {
        getGameState: () => baseState,
        updateGameState: () => {},
        getPlayerInfo: () => ({ type: 'human' }),
      },
      decisionHandler: {
        requestDecision: async () => {
          throw new Error('unused');
        },
      },
      eventEmitter: {
        emit: (event, payload) => emitted.push({ event, payload }),
      },
    });

    await adapter.processMove({
      id: 'm1',
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    });

    expect(emitted.find((e) => e.event === 'game:ended')).toBeUndefined();
  });
});

describe('TurnEngine safety regressions', () => {
  it('matches 2D and 3D hex coordinates in updatePerTurnStateAfterMove for mustMoveFromStackKey', () => {
    const afterPlace: PerTurnState = updatePerTurnStateAfterMove(
      { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined },
      {
        id: 'p1',
        type: 'place_ring',
        player: 1,
        to: { x: 1, y: -1, z: 0 },
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      }
    );
    expect(afterPlace.mustMoveFromStackKey).toBe('1,-1,0');

    // Subsequent move omits derived z coordinate; must still match '1,-1,0' and update landing.
    const afterMove = updatePerTurnStateAfterMove(afterPlace, {
      id: 'm1',
      type: 'move_stack',
      player: 1,
      from: { x: 1, y: -1 },
      to: { x: 2, y: -1, z: -1 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 2,
    });
    expect(afterMove.mustMoveFromStackKey).toBe('2,-1,-1');
  });

  it('does not update LPS tracking or overwrite victory when game is already completed', () => {
    const completedState: GameState = {
      ...createTestGameState(),
      gameStatus: 'completed',
      winner: 1,
    };

    const lpsState: LpsTrackingState = {
      counts: new Map(),
      roundIndex: 5,
      currentRoundActorMask: new Map(),
      currentRoundFirstPlayer: 1,
      exclusivePlayerForCompletedRound: 2,
      consecutiveExclusiveRounds: 3,
      consecutiveExclusivePlayer: 2,
    };

    const setLpsState = jest.fn();
    const endGame = jest.fn();

    const deps = {
      boardManager: { getPlayerStacks: jest.fn(() => []) },
      ruleEngine: { checkGameEnd: jest.fn(() => ({ isGameOver: false })) },
    } as unknown as TurnEngineDeps;

    const hooks: TurnEngineHooks = {
      eliminatePlayerRingOrCap: jest.fn(),
      endGame,
      getLpsState: () => lpsState,
      setLpsState,
      hasAnyRealActionForPlayer: (pn) => pn === 2,
      hasMaterialForPlayer: () => true,
    };

    advanceGameForCurrentPlayer(
      completedState,
      { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined },
      deps,
      hooks
    );

    expect(setLpsState).not.toHaveBeenCalled();
    expect(endGame).not.toHaveBeenCalled();
  });
});
