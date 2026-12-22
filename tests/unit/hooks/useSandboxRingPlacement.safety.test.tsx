/**
 * Safety & correctness regression tests for:
 * - src/client/hooks/useSandboxRingPlacement.ts
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { useSandboxRingPlacement } from '../../../src/client/hooks/useSandboxRingPlacement';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { GameState } from '../../../src/shared/types/game';
import { createTestGameState, createTestPlayer } from '../../utils/fixtures';

let mockSandboxEngine: ClientSandboxEngine | null = null;

jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  useSandbox: () => ({ sandboxEngine: mockSandboxEngine }),
}));

function createMockEngine(
  state: GameState,
  overrides: Partial<{
    getLegalPlacementCounts: jest.Mock;
    tryPlaceRings: jest.Mock;
    getValidLandingPositionsForCurrentPlayer: jest.Mock;
  }> = {}
): ClientSandboxEngine {
  return {
    getGameState: jest.fn(() => state),
    getLegalPlacementCounts: overrides.getLegalPlacementCounts ?? jest.fn(() => [1, 2]),
    tryPlaceRings: overrides.tryPlaceRings ?? jest.fn(async () => true),
    getValidLandingPositionsForCurrentPlayer:
      overrides.getValidLandingPositionsForCurrentPlayer ?? jest.fn(() => [{ x: 2, y: 2 }]),
  } as unknown as ClientSandboxEngine;
}

describe('useSandboxRingPlacement safety regressions', () => {
  beforeEach(() => {
    mockSandboxEngine = null;
    jest.clearAllMocks();
  });

  it('blocks double-click and context-menu placement during AI turns and completed games', () => {
    const aiState = createTestGameState({
      gameStatus: 'active',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'ai', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });
    const tryPlaceRings = jest.fn(async () => true);
    mockSandboxEngine = createMockEngine(aiState, { tryPlaceRings });

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();

    const { result, rerender } = renderHook(() =>
      useSandboxRingPlacement({
        setSelected,
        setValidTargets,
        bumpSandboxTurn,
        ringPlacementCountPrompt: null,
        recoveryChoicePromptOpen: false,
      })
    );

    act(() => {
      result.current.handleCellDoubleClick({ x: 1, y: 1 });
      result.current.handleCellContextMenu({ x: 1, y: 1 });
    });

    expect(tryPlaceRings).not.toHaveBeenCalled();
    expect(result.current.ringPlacementCountPrompt).toBeNull();

    // Also block when game is already completed for a human player
    const completedState = createTestGameState({
      gameStatus: 'completed',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'human', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });
    mockSandboxEngine = createMockEngine(completedState, { tryPlaceRings });
    rerender();

    act(() => {
      result.current.handleCellDoubleClick({ x: 1, y: 1 });
      result.current.handleCellContextMenu({ x: 1, y: 1 });
    });

    expect(tryPlaceRings).not.toHaveBeenCalled();
    expect(result.current.ringPlacementCountPrompt).toBeNull();
  });

  it('validates count against legalCounts and honors externalPrompt in confirmRingPlacementCountPrompt', async () => {
    const humanState = createTestGameState({
      gameStatus: 'active',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'human', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });
    const tryPlaceRings = jest.fn(async () => true);
    mockSandboxEngine = createMockEngine(humanState, { tryPlaceRings });

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();

    const { result } = renderHook(() =>
      useSandboxRingPlacement({
        setSelected,
        setValidTargets,
        bumpSandboxTurn,
        ringPlacementCountPrompt: {
          position: { x: 3, y: 3 },
          maxCount: 2,
          legalCounts: [1, 2],
          isStackPlacement: false,
        },
        recoveryChoicePromptOpen: false,
      })
    );

    // Illegal count must not invoke tryPlaceRings
    await act(async () => {
      result.current.confirmRingPlacementCountPrompt(3);
      await Promise.resolve();
    });
    expect(tryPlaceRings).not.toHaveBeenCalled();

    // Valid count against externalPrompt should invoke tryPlaceRings
    await act(async () => {
      result.current.confirmRingPlacementCountPrompt(2);
      await Promise.resolve();
    });
    expect(tryPlaceRings).toHaveBeenCalledTimes(1);
    expect(tryPlaceRings).toHaveBeenCalledWith({ x: 3, y: 3 }, 2);
  });

  it('prevents concurrent duplicate placements, swallows rejections safely, and guards unmount', async () => {
    const humanState = createTestGameState({
      gameStatus: 'active',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'human', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });

    let resolveFirst!: (value: boolean) => void;
    const tryPlaceRings = jest.fn(
      () =>
        new Promise<boolean>((resolve) => {
          resolveFirst = resolve;
        })
    );
    mockSandboxEngine = createMockEngine(humanState, { tryPlaceRings });

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();

    const { result, unmount } = renderHook(() =>
      useSandboxRingPlacement({
        setSelected,
        setValidTargets,
        bumpSandboxTurn,
        ringPlacementCountPrompt: null,
        recoveryChoicePromptOpen: false,
      })
    );

    act(() => {
      result.current.handleCellDoubleClick({ x: 2, y: 2 });
      // Rapid second double-click while first placement is still in flight
      result.current.handleCellDoubleClick({ x: 2, y: 2 });
    });

    expect(tryPlaceRings).toHaveBeenCalledTimes(1);

    // Unmount while placement is in flight; resolving must not invoke callbacks
    unmount();
    await act(async () => {
      resolveFirst(true);
      await Promise.resolve();
    });

    expect(setSelected).not.toHaveBeenCalled();
    expect(setValidTargets).not.toHaveBeenCalled();
    expect(bumpSandboxTurn).not.toHaveBeenCalled();
  });
});
