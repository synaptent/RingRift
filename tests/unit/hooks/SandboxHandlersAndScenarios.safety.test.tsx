/**
 * Safety & correctness regression tests for useSandboxMoveHandlers and useSandboxScenarios.
 */

import { renderHook, act } from '@testing-library/react';
import { useSandboxMoveHandlers } from '../../../src/client/hooks/useSandboxMoveHandlers';
import {
  useSandboxScenarios,
  extractChainCapturePath,
} from '../../../src/client/hooks/useSandboxScenarios';
import { createTestGameState } from '../../utils/fixtures';
import type { GameState, Move } from '../../../src/shared/types/game';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

jest.mock('react-hot-toast', () => ({
  toast: {
    error: jest.fn(),
    success: jest.fn(),
  },
}));

describe('useSandboxMoveHandlers safety & gameplay invariants', () => {
  it('bumps turn, increments state version, and triggers sandbox AI after a direct capture landing in handleFirstClick', async () => {
    const captureMove: Move = {
      id: 'cap-1',
      type: 'overtaking_capture',
      player: 1,
      from: { x: 1, y: 1 },
      captureTarget: { x: 2, y: 1 },
      to: { x: 3, y: 1 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    };

    const beforeState: GameState = {
      ...createTestGameState({ currentPlayer: 1 }),
      currentPhase: 'capture',
      gameStatus: 'active',
    };
    const afterState: GameState = {
      ...createTestGameState({ currentPlayer: 2 }),
      currentPhase: 'ring_placement',
      gameStatus: 'active',
    };

    let moved = false;
    const mockEngine = {
      getGameState: jest.fn(() => (moved ? afterState : beforeState)),
      getValidMoves: jest.fn(() => [captureMove]),
      handleHumanCellClick: jest.fn(async () => {
        moved = true;
      }),
      getChainCaptureContextForCurrentPlayer: jest.fn(() => null),
    } as unknown as ClientSandboxEngine;

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();
    const setSandboxStateVersion = jest.fn();
    const maybeRunSandboxAiIfNeeded = jest.fn();

    const { result } = renderHook(() =>
      useSandboxMoveHandlers({
        sandboxEngine: mockEngine,
        selected: undefined,
        setSelected,
        validTargets: [],
        setValidTargets,
        bumpSandboxTurn,
        setSandboxStateVersion,
        maybeRunSandboxAiIfNeeded,
        requestRecoveryChoice: jest.fn(),
        analyzeInvalidMove: jest.fn(() => 'unknown'),
        triggerInvalidMove: jest.fn(),
      })
    );

    const logSpy = jest.spyOn(console, 'log').mockImplementation(() => {});
    try {
      await act(async () => {
        result.current.handleFirstClick({ x: 3, y: 1 });
        await Promise.resolve();
        await Promise.resolve();
      });
    } finally {
      logSpy.mockRestore();
    }

    expect(mockEngine.handleHumanCellClick).toHaveBeenCalledWith({ x: 3, y: 1 });
    expect(bumpSandboxTurn).toHaveBeenCalledTimes(1);
    expect(setSandboxStateVersion).toHaveBeenCalledTimes(1);
    expect(maybeRunSandboxAiIfNeeded).toHaveBeenCalledTimes(1);
  });

  it('uses moveHistory length for skip_placement moveNumber when loaded scenario history array is empty', async () => {
    const loadedState: GameState = {
      ...createTestGameState({ currentPlayer: 1 }),
      currentPhase: 'ring_placement',
      gameStatus: 'active',
      history: [],
      moveHistory: Array.from({ length: 10 }, (_, idx) => ({
        id: `m-${idx}`,
        type: 'place_ring',
        player: (idx % 2) + 1,
        to: { x: 0, y: 0 },
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: idx + 1,
      })) as Move[],
    };
    loadedState.board.stacks.set('1,1', {
      position: { x: 1, y: 1 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });

    const applyCanonicalMove = jest.fn(async () => undefined);
    const mockEngine = {
      getGameState: jest.fn(() => loadedState),
      getValidLandingPositionsForCurrentPlayer: jest.fn(() => [{ x: 1, y: 2 }]),
      getValidMoves: jest.fn(() => []),
      applyCanonicalMove,
    } as unknown as ClientSandboxEngine;

    const { result } = renderHook(() =>
      useSandboxMoveHandlers({
        sandboxEngine: mockEngine,
        selected: { x: 1, y: 1 },
        setSelected: jest.fn(),
        validTargets: [{ x: 1, y: 2 }],
        setValidTargets: jest.fn(),
        bumpSandboxTurn: jest.fn(),
        setSandboxStateVersion: jest.fn(),
        maybeRunSandboxAiIfNeeded: jest.fn(),
        requestRecoveryChoice: jest.fn(),
        analyzeInvalidMove: jest.fn(() => 'unknown'),
        triggerInvalidMove: jest.fn(),
      })
    );

    await act(async () => {
      result.current.handleRingPlacementClick({ x: 1, y: 2 });
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(applyCanonicalMove).toHaveBeenCalled();
    const skipMoveArg = applyCanonicalMove.mock.calls[0][0] as Move;
    expect(skipMoveArg.type).toBe('skip_placement');
    expect(skipMoveArg.moveNumber).toBe(11);
  });
});

describe('useSandboxScenarios safety & state-reset invariants', () => {
  it('clears replayAnimation and history-viewing state when forking from replay or clearing scenario context', () => {
    const fakeEngine = {} as ClientSandboxEngine;
    const { result } = renderHook(() =>
      useSandboxScenarios({
        initSandboxWithScenario: jest.fn(() => fakeEngine),
      })
    );

    act(() => {
      result.current.setIsInReplayMode(true);
      result.current.setReplayAnimation({
        type: 'move',
        player: 1,
        from: { x: 0, y: 0 },
        to: { x: 1, y: 0 },
        id: 'anim-1',
      } as never);
      result.current.setIsViewingHistory(true);
      result.current.setHistoryViewIndex(4);
      result.current.setHasHistorySnapshots(false);
    });

    act(() => {
      result.current.handleForkFromReplay(createTestGameState({ currentPlayer: 1 }), 4);
    });

    expect(result.current.isInReplayMode).toBe(false);
    expect(result.current.replayAnimation).toBeNull();
    expect(result.current.isViewingHistory).toBe(false);
    expect(result.current.historyViewIndex).toBe(0);
    expect(result.current.hasHistorySnapshots).toBe(true);
  });

  it('clears replayAnimation when loading a new scenario or clearing scenario context', () => {
    const fakeEngine = {} as ClientSandboxEngine;
    const { result } = renderHook(() =>
      useSandboxScenarios({
        initSandboxWithScenario: jest.fn(() => fakeEngine),
      })
    );

    act(() => {
      result.current.setReplayAnimation({ id: 'stale-anim' } as never);
    });
    act(() => {
      result.current.handleLoadScenario({ id: 'sc-1', name: 'Scenario 1' });
    });
    expect(result.current.replayAnimation).toBeNull();

    act(() => {
      result.current.setReplayAnimation({ id: 'stale-anim-2' } as never);
    });
    act(() => {
      result.current.clearScenarioContext();
    });
    expect(result.current.replayAnimation).toBeNull();
  });

  it('stops extractChainCapturePath at the initial overtaking_capture of the current chain instead of merging prior chains', () => {
    const gs: GameState = {
      ...createTestGameState({ currentPlayer: 1 }),
      currentPhase: 'chain_capture',
      moveHistory: [
        // Previous turn's separate overtaking capture by player 1
        {
          id: 'prev-cap',
          type: 'overtaking_capture',
          player: 1,
          from: { x: 0, y: 0 },
          to: { x: 2, y: 0 },
          timestamp: new Date(0),
          thinkTime: 0,
          moveNumber: 1,
        } as Move,
        // Current turn's chain capture start + continuation
        {
          id: 'cur-cap-1',
          type: 'overtaking_capture',
          player: 1,
          from: { x: 4, y: 4 },
          to: { x: 6, y: 4 },
          timestamp: new Date(0),
          thinkTime: 0,
          moveNumber: 2,
        } as Move,
        {
          id: 'cur-cap-2',
          type: 'continue_capture_segment',
          player: 1,
          from: { x: 6, y: 4 },
          to: { x: 6, y: 6 },
          timestamp: new Date(0),
          thinkTime: 0,
          moveNumber: 3,
        } as Move,
      ],
    };

    const path = extractChainCapturePath(gs);
    expect(path).toEqual([
      { x: 4, y: 4 },
      { x: 6, y: 4 },
      { x: 6, y: 6 },
    ]);
  });
});
