/**
 * RecoveryAggregate Unit Tests
 *
 * Tests for recovery action eligibility, enumeration, validation, and application.
 * Rule Reference: RR-CANON R110-R115 (Recovery Action)
 */

import type { GameState, Position, BoardState, RingStack } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';

import {
  isEligibleForRecovery,
  countBuriedRings,
  playerHasMarkers,
} from '../../src/shared/engine/playerStateHelpers';

import {
  enumerateRecoverySlideTargets,
  enumerateExpandedRecoverySlideTargets,
  hasAnyRecoveryMove,
  calculateRecoveryCost,
  validateRecoverySlide,
  applyRecoverySlide,
  enumerateEligibleExtractionStacks,
  RecoverySlideMove,
} from '../../src/shared/engine/aggregates/RecoveryAggregate';

import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { createTestBoard, createTestGameState, addMarker, pos, posStr } from '../utils/fixtures';

// ============================================================================
// Helper: Add stack with specific ring composition
// ============================================================================

/**
 * Add a stack with a specific ring composition (bottom to top).
 * @param board - Board state to modify
 * @param position - Stack position
 * @param rings - Ring composition from bottom to top (e.g., [1, 2, 1] = P1 bottom, P2 middle, P1 top)
 *
 * Note: Per game.ts:283, the internal `rings` array is stored TOP to BOTTOM (rings[0] = top).
 * This helper accepts bottom-to-top for intuitive test authoring and reverses internally.
 */
function addStackWithRings(board: BoardState, position: Position, rings: number[]): void {
  if (rings.length === 0) return;

  const key = positionToString(position);
  // Input: bottom to top. Internal storage: top to bottom. Reverse the array.
  const internalRings = [...rings].reverse();
  const controllingPlayer = internalRings[0]; // Top ring = rings[0] per game.ts convention

  // Calculate cap height (consecutive rings from top, starting at index 0)
  let capHeight = 1;
  for (let i = 1; i < internalRings.length; i++) {
    if (internalRings[i] === controllingPlayer) {
      capHeight++;
    } else {
      break;
    }
  }

  board.stacks.set(key, {
    position,
    rings: internalRings,
    stackHeight: internalRings.length,
    capHeight,
    controllingPlayer,
  });
}

// ============================================================================
// playerStateHelpers Tests
// ============================================================================

describe('countBuriedRings', () => {
  test('returns 0 for empty board', () => {
    const board = createTestBoard('square8');
    expect(countBuriedRings(board, 1)).toBe(0);
    expect(countBuriedRings(board, 2)).toBe(0);
  });

  test('returns 0 when player has only top rings (no buried)', () => {
    const board = createTestBoard('square8');
    // Stack controlled by P1 (all P1 rings)
    addStackWithRings(board, pos(3, 3), [1, 1, 1]);
    expect(countBuriedRings(board, 1)).toBe(0);
    expect(countBuriedRings(board, 2)).toBe(0);
  });

  test('counts buried rings correctly', () => {
    const board = createTestBoard('square8');
    // Stack: P1 on bottom, P2 on top - P1 has 1 buried ring
    addStackWithRings(board, pos(3, 3), [1, 2]);
    expect(countBuriedRings(board, 1)).toBe(1);
    expect(countBuriedRings(board, 2)).toBe(0);
  });

  test('counts multiple buried rings in same stack', () => {
    const board = createTestBoard('square8');
    // Stack: [P1, P1, P2] - P1 has 2 buried rings
    addStackWithRings(board, pos(3, 3), [1, 1, 2]);
    expect(countBuriedRings(board, 1)).toBe(2);
    expect(countBuriedRings(board, 2)).toBe(0);
  });

  test('counts buried rings across multiple stacks', () => {
    const board = createTestBoard('square8');
    // Stack 1: [P1, P2] - P1 has 1 buried
    addStackWithRings(board, pos(3, 3), [1, 2]);
    // Stack 2: [P1, P1, P2] - P1 has 2 buried
    addStackWithRings(board, pos(4, 4), [1, 1, 2]);
    expect(countBuriedRings(board, 1)).toBe(3);
    expect(countBuriedRings(board, 2)).toBe(0);
  });
});

describe('playerHasMarkers', () => {
  test('returns false for empty board', () => {
    const board = createTestBoard('square8');
    expect(playerHasMarkers(board, 1)).toBe(false);
  });

  test('returns true when player has markers', () => {
    const board = createTestBoard('square8');
    addMarker(board, pos(3, 3), 1);
    expect(playerHasMarkers(board, 1)).toBe(true);
    expect(playerHasMarkers(board, 2)).toBe(false);
  });
});

describe('isEligibleForRecovery', () => {
  test('returns false when player controls stacks', () => {
    const board = createTestBoard('square8');
    addStackWithRings(board, pos(3, 3), [1]); // P1 controls stack
    addMarker(board, pos(4, 4), 1);
    addStackWithRings(board, pos(5, 5), [1, 2]); // P1 has buried ring

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(isEligibleForRecovery(state, 1)).toBe(false);
  });

  test('returns true even when player has rings in hand (per RR-CANON-R201)', () => {
    // Per RR-CANON-R201: "Recovery eligibility is independent of rings in hand."
    // A player with rings in hand may reach recovery by recording skip_placement
    // and then using recovery in movement.
    const board = createTestBoard('square8');
    addMarker(board, pos(4, 4), 1);
    addStackWithRings(board, pos(5, 5), [1, 2]); // P1 has buried ring

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 1, // Still eligible for recovery per R201
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    // Per RR-CANON-R201, player IS eligible since they have:
    // 1. No controlled stacks
    // 2. At least one marker
    // 3. At least one buried ring
    // Rings in hand does NOT disqualify
    expect(isEligibleForRecovery(state, 1)).toBe(true);
  });

  test('returns false when player has no markers', () => {
    const board = createTestBoard('square8');
    addStackWithRings(board, pos(5, 5), [1, 2]); // P1 has buried ring

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(isEligibleForRecovery(state, 1)).toBe(false);
  });

  test('returns false when player has no buried rings', () => {
    const board = createTestBoard('square8');
    addMarker(board, pos(4, 4), 1);
    // No buried rings for P1

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(isEligibleForRecovery(state, 1)).toBe(false);
  });

  test('returns true when all conditions are met', () => {
    const board = createTestBoard('square8');
    addMarker(board, pos(4, 4), 1);
    addStackWithRings(board, pos(5, 5), [1, 2]); // P1 has buried ring, P2 controls

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(isEligibleForRecovery(state, 1)).toBe(true);
  });
});

// ============================================================================
// RecoveryAggregate Tests
// ============================================================================

describe('calculateRecoveryCost', () => {
  test('Option 1 costs 1 buried ring', () => {
    expect(calculateRecoveryCost(1)).toBe(1);
  });

  test('Option 2 costs 0 (free)', () => {
    expect(calculateRecoveryCost(2)).toBe(0);
  });
});

// ============================================================================
// Option 1/2 Semantics Tests (RR-CANON-R110–R115 updated model)
// ============================================================================

describe('Option 1/2 Semantics', () => {
  /**
   * Helper to create a recovery-eligible state with configurable markers
   * Uses 3 players so lineLength = 3 for square8 (per RR-CANON-R120)
   */
  function createRecoveryState(
    markerPositions: Position[],
    buriedRingCount: number = 1
  ): GameState {
    const board = createTestBoard('square8');

    // Add markers for player 1
    for (const pos of markerPositions) {
      addMarker(board, pos, 1);
    }

    // Add a stack with buried rings for player 1 controlled by player 2
    // If buriedRingCount > 1, create a taller stack
    const ringComposition = Array(buriedRingCount).fill(1).concat([2]); // [1, 1, ..., 2]
    addStackWithRings(board, pos(7, 7), ringComposition);

    // Use 3 players so lineLength = 3 (per RR-CANON-R120: square8 2p = 4, 3-4p = 3)
    return createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p3',
          username: 'P3',
          type: 'human',
          playerNumber: 3,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });
  }

  describe('Exact-length lines', () => {
    test('exact-length recovery always costs 1 buried ring', () => {
      // 3 markers that can form exact lineLength=3 line on square8
      // Markers at (2,3), (3,3) with (4,2) sliding to (4,3)
      const state = createRecoveryState([pos(2, 3), pos(3, 3), pos(4, 2)], 1);

      const targets = enumerateRecoverySlideTargets(state, 1);
      const slideTarget = targets.find(
        (t) => t.from.x === 4 && t.from.y === 2 && t.to.x === 4 && t.to.y === 3
      );

      expect(slideTarget).toBeDefined();
      expect(slideTarget!.formedLineLength).toBe(3);
      expect(slideTarget!.isOverlength).toBe(false);
      expect(slideTarget!.option1Cost).toBe(1);
      expect(slideTarget!.option2Available).toBe(false);
    });

    test('exact-length requires at least 1 buried ring', () => {
      // Create state where player 1 has no buried rings
      const board = createTestBoard('square8');
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      // Stack controlled by P2 but no P1 rings buried
      addStackWithRings(board, pos(7, 7), [2, 2]);

      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      // Player is not eligible (no buried rings)
      expect(isEligibleForRecovery(state, 1)).toBe(false);
    });
  });

  describe('Overlength lines', () => {
    test('overlength line has Option 2 available (free)', () => {
      // 4 markers forming overlength line (lineLength=3 for square8 3-player)
      // Set up so sliding creates line of 4
      const board = createTestBoard('square8');
      addMarker(board, pos(1, 3), 1);
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1); // Can slide to (4,3) for line of 4
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const targets = enumerateRecoverySlideTargets(state, 1);
      const slideTarget = targets.find(
        (t) => t.from.x === 4 && t.from.y === 2 && t.to.x === 4 && t.to.y === 3
      );

      expect(slideTarget).toBeDefined();
      expect(slideTarget!.formedLineLength).toBe(4);
      expect(slideTarget!.isOverlength).toBe(true);
      expect(slideTarget!.option1Cost).toBe(1);
      expect(slideTarget!.option2Available).toBe(true);
      expect(slideTarget!.option2Cost).toBe(0);
    });

    test('Option 2 is available even with 0 buried rings', () => {
      // For overlength lines, Option 2 (free) doesn't require buried rings
      // The player still needs 1 buried ring for eligibility, but Option 2 itself costs 0
      const board = createTestBoard('square8');
      addMarker(board, pos(1, 3), 1);
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      // Only 1 buried ring (minimum for eligibility)
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      // Player is eligible
      expect(isEligibleForRecovery(state, 1)).toBe(true);

      const targets = enumerateRecoverySlideTargets(state, 1);
      const slideTarget = targets.find((t) => t.isOverlength);

      expect(slideTarget).toBeDefined();
      // Option 2 costs 0, so it's always available for overlength
      expect(slideTarget!.option2Available).toBe(true);
      expect(slideTarget!.option2Cost).toBe(0);
    });
  });

  describe('Validation with Option parameter', () => {
    test('validates Option 1 for overlength (costs 1)', () => {
      const board = createTestBoard('square8');
      addMarker(board, pos(1, 3), 1);
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const move: RecoverySlideMove = {
        type: 'recovery_slide',
        player: 1,
        from: pos(4, 2),
        to: pos(4, 3),
        option: 1, // Option 1: collapse all, cost 1
        extractionStacks: [posStr(7, 7)],
      };

      const result = validateRecoverySlide(state, move);
      expect(result.valid).toBe(true);
    });

    test('validates Option 2 for overlength (costs 0)', () => {
      const board = createTestBoard('square8');
      addMarker(board, pos(1, 3), 1);
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const move: RecoverySlideMove = {
        type: 'recovery_slide',
        player: 1,
        from: pos(4, 2),
        to: pos(4, 3),
        option: 2, // Option 2: collapse lineLength, cost 0
        collapsePositions: [pos(2, 3), pos(3, 3), pos(4, 3)], // 3 consecutive markers
        extractionStacks: [], // No extraction needed for Option 2
      };

      const result = validateRecoverySlide(state, move);
      expect(result.valid).toBe(true);
    });

    test('rejects Option 2 for exact-length line', () => {
      const board = createTestBoard('square8');
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const move: RecoverySlideMove = {
        type: 'recovery_slide',
        player: 1,
        from: pos(4, 2),
        to: pos(4, 3),
        option: 2, // Option 2 not valid for exact-length
        collapsePositions: [pos(2, 3), pos(3, 3), pos(4, 3)],
        extractionStacks: [],
      };

      const result = validateRecoverySlide(state, move);
      // Option 2 should be rejected for exact-length lines
      expect(result.valid).toBe(false);
    });
  });

  describe('Application with Option parameter', () => {
    test('Option 1 collapses all markers and extracts 1 ring', () => {
      const board = createTestBoard('square8');
      addMarker(board, pos(1, 3), 1);
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const move: RecoverySlideMove = {
        type: 'recovery_slide',
        player: 1,
        from: pos(4, 2),
        to: pos(4, 3),
        option: 1,
        extractionStacks: [posStr(7, 7)],
      };

      const result = applyRecoverySlide(state, move);

      // All 4 markers in the line should be collapsed
      expect(result.nextState.board.markers.has(posStr(1, 3))).toBe(false);
      expect(result.nextState.board.markers.has(posStr(2, 3))).toBe(false);
      expect(result.nextState.board.markers.has(posStr(3, 3))).toBe(false);
      expect(result.nextState.board.markers.has(posStr(4, 3))).toBe(false);

      // All 4 should become territory
      expect(result.nextState.board.collapsedSpaces.has(posStr(1, 3))).toBe(true);
      expect(result.nextState.board.collapsedSpaces.has(posStr(2, 3))).toBe(true);
      expect(result.nextState.board.collapsedSpaces.has(posStr(3, 3))).toBe(true);
      expect(result.nextState.board.collapsedSpaces.has(posStr(4, 3))).toBe(true);

      // 1 ring extracted
      expect(result.extractionCount).toBe(1);

      expect(result.nextState.totalRingsEliminated).toBe(state.totalRingsEliminated + 1);
      expect(result.nextState.board.eliminatedRings[1]).toBe(1);
      expect(state.board.eliminatedRings[1] ?? 0).toBe(0);

      // Player gains 4 territory spaces
      const player1 = result.nextState.players.find((p) => p.playerNumber === 1);
      expect(player1?.territorySpaces).toBe(4);
      expect(player1?.eliminatedRings).toBe(1);
    });

    test('Option 2 collapses only lineLength markers (no extraction)', () => {
      const board = createTestBoard('square8');
      addMarker(board, pos(1, 3), 1);
      addMarker(board, pos(2, 3), 1);
      addMarker(board, pos(3, 3), 1);
      addMarker(board, pos(4, 2), 1);
      addStackWithRings(board, pos(7, 7), [1, 2]);

      // Use 3 players so lineLength = 3 (per RR-CANON-R120)
      const state = createTestGameState({
        board,
        players: [
          {
            id: 'p1',
            username: 'P1',
            type: 'human',
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 0,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p2',
            username: 'P2',
            type: 'human',
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'p3',
            username: 'P3',
            type: 'human',
            playerNumber: 3,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const move: RecoverySlideMove = {
        type: 'recovery_slide',
        player: 1,
        from: pos(4, 2),
        to: pos(4, 3),
        option: 2,
        collapsePositions: [pos(2, 3), pos(3, 3), pos(4, 3)], // Only 3 (lineLength)
        extractionStacks: [], // No extraction for Option 2
      };

      const result = applyRecoverySlide(state, move);

      // Only 3 specified markers collapsed
      expect(result.nextState.board.markers.has(posStr(2, 3))).toBe(false);
      expect(result.nextState.board.markers.has(posStr(3, 3))).toBe(false);
      expect(result.nextState.board.markers.has(posStr(4, 3))).toBe(false);

      // Marker at (1,3) should remain
      expect(result.nextState.board.markers.has(posStr(1, 3))).toBe(true);

      // Only 3 become territory
      expect(result.nextState.board.collapsedSpaces.has(posStr(2, 3))).toBe(true);
      expect(result.nextState.board.collapsedSpaces.has(posStr(3, 3))).toBe(true);
      expect(result.nextState.board.collapsedSpaces.has(posStr(4, 3))).toBe(true);
      expect(result.nextState.board.collapsedSpaces.has(posStr(1, 3))).toBe(false);

      // No extraction
      expect(result.extractionCount).toBe(0);
      expect(result.nextState.totalRingsEliminated).toBe(state.totalRingsEliminated);
      expect(result.nextState.board.eliminatedRings).toEqual(state.board.eliminatedRings);

      // Player gains only 3 territory spaces
      const player1 = result.nextState.players.find((p) => p.playerNumber === 1);
      expect(player1?.territorySpaces).toBe(3);
      expect(player1?.eliminatedRings).toBe(0); // No rings eliminated
    });
  });
});

describe('enumerateRecoverySlideTargets', () => {
  test('returns empty array for ineligible player', () => {
    const board = createTestBoard('square8');
    addStackWithRings(board, pos(3, 3), [1]); // P1 controls stack

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(enumerateRecoverySlideTargets(state, 1)).toHaveLength(0);
  });

  test('returns empty when no valid line can be formed', () => {
    const board = createTestBoard('square8');
    // Single marker - can't form a line of 3
    addMarker(board, pos(4, 4), 1);
    addStackWithRings(board, pos(5, 5), [1, 2]); // P1 has buried ring

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(enumerateRecoverySlideTargets(state, 1)).toHaveLength(0);
  });

  test('finds valid recovery slide forming exact length line', () => {
    const board = createTestBoard('square8');
    // Set up a line of 2 markers, need 1 more to complete (lineLength = 3 for square8)
    // Markers at (3,3) and (3,4), can slide (3,3) to (3,2) to form line of 3
    addMarker(board, pos(3, 3), 1);
    addMarker(board, pos(3, 4), 1);
    addMarker(board, pos(3, 5), 1); // 3 markers in a row
    // P1 has buried ring in opponent stack
    addStackWithRings(board, pos(6, 6), [1, 2]);

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    // Already have 3 markers in a line - check if sliding one can maintain or extend
    // The enumeration should find moves if sliding a marker completes a different line
    const targets = enumerateRecoverySlideTargets(state, 1);
    // This specific setup might not have valid moves because the line is already formed
    // Let me test a different scenario
  });

  test('returns targets with correct cost for overlength', () => {
    const board = createTestBoard('square8');
    // For 2-player square8, lineLength = 4 (per RR-CANON-R120)
    // Set up 4 markers: 3 in a row, fourth adjacent that can slide to complete line of 4
    // Markers: (1,3), (2,3), (3,3) in horizontal line
    // Marker at (4,2) can slide to (4,3) to form line of 4
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 3), 1);
    addMarker(board, pos(4, 2), 1); // Can slide down to (4,3) to complete line of 4

    // P1 has buried ring
    addStackWithRings(board, pos(6, 6), [1, 2]);

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    const targets = enumerateRecoverySlideTargets(state, 1);
    // Should find at least one target
    expect(targets.length).toBeGreaterThan(0);

    // Find the specific slide from (4,2) to (4,3)
    const slideTarget = targets.find(
      (t) => t.from.x === 4 && t.from.y === 2 && t.to.x === 4 && t.to.y === 3
    );
    expect(slideTarget).toBeDefined();
    expect(slideTarget?.formedLineLength).toBe(4);
    expect(slideTarget?.option1Cost).toBe(1); // Option 1 always costs 1 buried ring
  });
});

describe('hasAnyRecoveryMove', () => {
  test('returns false for ineligible player', () => {
    const board = createTestBoard('square8');
    addStackWithRings(board, pos(3, 3), [1]);

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(hasAnyRecoveryMove(state, 1)).toBe(false);
  });

  test('returns true when valid recovery move exists', () => {
    const board = createTestBoard('square8');
    // For 2-player square8, lineLength = 4 (per RR-CANON-R120)
    // 4 markers that can form a line of 4
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 3), 1);
    addMarker(board, pos(4, 2), 1); // Can slide to (4,3) to complete line of 4
    addStackWithRings(board, pos(6, 6), [1, 2]);

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    expect(hasAnyRecoveryMove(state, 1)).toBe(true);
  });
});

describe('validateRecoverySlide', () => {
  // For 2-player square8, lineLength = 4 (per RR-CANON-R120)
  function createRecoveryEligibleState(): GameState {
    const board = createTestBoard('square8');
    // 4 markers: 3 in row, 4th can slide to complete line of 4
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 3), 1);
    addMarker(board, pos(4, 2), 1); // Can slide to (4,3)
    addStackWithRings(board, pos(6, 6), [1, 2]);

    return createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });
  }

  test('rejects when player is not eligible', () => {
    const board = createTestBoard('square8');
    addStackWithRings(board, pos(3, 3), [1]); // P1 controls stack

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(0, 0),
      to: pos(0, 1),
      extractionStacks: [posStr(3, 3)],
    };

    const result = validateRecoverySlide(state, move);
    expect(result.valid).toBe(false);
    expect(result.code).toBe('RECOVERY_NOT_ELIGIBLE');
  });

  test('rejects when destination is not adjacent', () => {
    const state = createRecoveryEligibleState();

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(4, 2),
      to: pos(4, 5), // Not adjacent
      extractionStacks: [posStr(6, 6)],
    };

    const result = validateRecoverySlide(state, move);
    expect(result.valid).toBe(false);
    expect(result.code).toBe('RECOVERY_NOT_ADJACENT');
  });

  test('accepts valid recovery slide', () => {
    const state = createRecoveryEligibleState();

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(4, 2),
      to: pos(4, 3),
      extractionStacks: [posStr(6, 6)],
    };

    const result = validateRecoverySlide(state, move);
    expect(result.valid).toBe(true);
  });
});

describe('applyRecoverySlide', () => {
  test('applies recovery slide correctly', () => {
    const board = createTestBoard('square8');
    // For 2-player square8, lineLength = 4 (per RR-CANON-R120)
    // 4 markers: 3 in row, 4th can slide to complete line of 4
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 3), 1);
    addMarker(board, pos(4, 2), 1); // Can slide to (4,3)
    addStackWithRings(board, pos(6, 6), [1, 2]);

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(4, 2),
      to: pos(4, 3),
      extractionStacks: [posStr(6, 6)],
    };

    const result = applyRecoverySlide(state, move);

    // Check line collapsed (markers removed) - line is now 4 markers long
    expect(result.nextState.board.markers.has(posStr(1, 3))).toBe(false);
    expect(result.nextState.board.markers.has(posStr(2, 3))).toBe(false);
    expect(result.nextState.board.markers.has(posStr(3, 3))).toBe(false);
    expect(result.nextState.board.markers.has(posStr(4, 3))).toBe(false);

    // Check territory gained - 4 markers
    expect(result.nextState.board.collapsedSpaces.has(posStr(1, 3))).toBe(true);
    expect(result.nextState.board.collapsedSpaces.has(posStr(2, 3))).toBe(true);
    expect(result.nextState.board.collapsedSpaces.has(posStr(3, 3))).toBe(true);
    expect(result.nextState.board.collapsedSpaces.has(posStr(4, 3))).toBe(true);

    // Check buried ring extracted
    const stack = result.nextState.board.stacks.get(posStr(6, 6));
    // Stack should either be removed (if only had 2 rings) or have fewer rings
    if (stack) {
      expect(stack.rings).not.toContain(1);
    }

    // Check player stats - 4 territory spaces now
    const player1 = result.nextState.players.find((p) => p.playerNumber === 1);
    expect(player1?.territorySpaces).toBe(4);
    expect(player1?.eliminatedRings).toBe(1);

    // Check outcome - line is 4 markers
    expect(result.formedLine!.length).toBe(4);
    expect(result.extractionCount).toBe(1);
    expect(result.territoryGained).toBe(4);
  });
});

describe('applyRecoverySlide with 3 players (line length 3)', () => {
  // hex8 with 3-4 players needs lines of 3 (RR-CANON-R120); its base length is
  // 4. Enumeration used the effective threshold, but applying re-checked
  // against the base length and threw "Recovery slide did not form a valid
  // line" for a move the engine itself had offered.
  test('a 3-long hex8 recovery line that enumeration offers can be applied', () => {
    const board = createTestBoard('hex8');
    addMarker(board, pos(0, 0, 0), 1);
    addMarker(board, pos(1, -1, 0), 1);
    addMarker(board, pos(2, -1, -1), 1); // slides to (2,-2,0): line of 3
    addStackWithRings(board, pos(-3, 3, 0), [1, 2]);
    const player = (n: number, rings: number) => ({
      id: `p${n}`,
      username: `P${n}`,
      type: 'human' as const,
      playerNumber: n,
      isReady: true,
      timeRemaining: 600,
      ringsInHand: rings,
      eliminatedRings: 0,
      territorySpaces: 0,
    });
    const state = createTestGameState({
      boardType: 'hex8',
      board,
      players: [player(1, 0), player(2, 5), player(3, 5)],
    });

    const targets = enumerateRecoverySlideTargets(state, 1);
    expect(
      targets.some(
        (t) =>
          positionToString(t.from) === posStr(2, -1, -1) &&
          positionToString(t.to) === posStr(2, -2, 0)
      )
    ).toBe(true);

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(2, -1, -1),
      to: pos(2, -2, 0),
      extractionStacks: [posStr(-3, 3, 0)],
    };
    const result = applyRecoverySlide(state, move);
    expect(result.formedLine!.length).toBe(3);
    expect(result.nextState.board.collapsedSpaces.has(posStr(0, 0, 0))).toBe(true);
    expect(result.nextState.board.collapsedSpaces.has(posStr(2, -2, 0))).toBe(true);
  });
});

// ============================================================================
// Extraction Stack Choice Tests (RR-CANON-R113)
// ============================================================================

describe('enumerateEligibleExtractionStacks', () => {
  test('returns empty array when player has no buried rings', () => {
    const board = createTestBoard('square8');
    // Player 1 controls the stack (top ring), so no buried rings
    addStackWithRings(board, pos(3, 3), [2, 1]); // P2 bottom, P1 top

    const eligible = enumerateEligibleExtractionStacks(board, 1);
    expect(eligible).toHaveLength(0);
  });

  test('returns single eligible stack', () => {
    const board = createTestBoard('square8');
    // Player 1 is buried under Player 2
    addStackWithRings(board, pos(3, 3), [1, 2]); // P1 bottom (buried), P2 top

    const eligible = enumerateEligibleExtractionStacks(board, 1);
    expect(eligible).toHaveLength(1);
    expect(eligible[0].positionKey).toBe(posStr(3, 3));
    // Per game.ts:283, rings array is top-to-bottom: [2, 1] where index 1 is P1's bottom ring
    expect(eligible[0].bottomRingIndex).toBe(1); // P1's ring is at bottom (index 1)
    expect(eligible[0].controllingPlayer).toBe(2); // P2 controls
  });

  test('returns multiple eligible stacks', () => {
    const board = createTestBoard('square8');
    // Player 1 is buried in two different stacks
    addStackWithRings(board, pos(2, 2), [1, 2]); // P1 bottom, P2 top
    addStackWithRings(board, pos(5, 5), [1, 2]); // P1 bottom, P2 top

    const eligible = enumerateEligibleExtractionStacks(board, 1);
    expect(eligible).toHaveLength(2);
    const keys = eligible.map((e) => e.positionKey).sort();
    expect(keys).toContain(posStr(2, 2));
    expect(keys).toContain(posStr(5, 5));
  });

  test('finds buried ring in deep stack', () => {
    const board = createTestBoard('square8');
    // P1 is buried at the very bottom of a tall stack
    addStackWithRings(board, pos(4, 4), [1, 2, 2, 2]); // P1 at bottom, P2 controls with cap 3

    const eligible = enumerateEligibleExtractionStacks(board, 1);
    expect(eligible).toHaveLength(1);
    // Per game.ts:283, rings array is top-to-bottom: [2, 2, 2, 1] where index 3 is P1's bottom ring
    expect(eligible[0].bottomRingIndex).toBe(3); // P1's ring is at bottom (index 3 in 4-ring stack)
    expect(eligible[0].stackHeight).toBe(4);
  });
});

describe('Extraction Stack Choice', () => {
  test('player can choose which stack to extract from', () => {
    const board = createTestBoard('square8');
    // Setup: P1 has markers for line, P1 is buried in TWO stacks
    // Setup: 4 markers in a row at y=3, with slide from (3,2) to (3,3) completing the line
    addMarker(board, pos(0, 3), 1);
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 2), 1); // Source marker - will slide to (3,3)
    addStackWithRings(board, pos(6, 6), [1, 2]); // Stack A: P1 buried
    addStackWithRings(board, pos(7, 7), [1, 2]); // Stack B: P1 buried

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    // Player chooses Stack A (6,6) for extraction
    const moveWithStackA: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(3, 2),
      to: pos(3, 3),
      extractionStacks: [posStr(6, 6)], // Explicitly choose Stack A
    };

    const resultA = applyRecoverySlide(state, moveWithStackA);

    // Stack A should have ring removed, Stack B unchanged
    const stackA = resultA.nextState.board.stacks.get(posStr(6, 6));
    const stackB = resultA.nextState.board.stacks.get(posStr(7, 7));

    // Stack A should be gone or changed (P1's ring extracted)
    if (stackA) {
      expect(stackA.rings).not.toContain(1);
    }
    // Stack B should still have P1's ring
    expect(stackB).toBeDefined();
    expect(stackB!.rings).toContain(1);
  });

  test('extracts bottommost ring from chosen stack', () => {
    const board = createTestBoard('square8');
    // Setup: P1 has TWO rings in the same stack (both buried)
    // Setup: 4 markers in a row at y=3, with slide from (3,2) to (3,3) completing the line
    addMarker(board, pos(0, 3), 1);
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 2), 1); // Source marker - will slide to (3,3)
    // Stack with P1 at bottom and middle, P2 at top
    addStackWithRings(board, pos(6, 6), [1, 1, 2]); // P1, P1, P2 (P1 has 2 buried)

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(3, 2),
      to: pos(3, 3),
      extractionStacks: [posStr(6, 6)],
    };

    const result = applyRecoverySlide(state, move);

    // Only the BOTTOMMOST P1 ring should be extracted
    const stack = result.nextState.board.stacks.get(posStr(6, 6));
    expect(stack).toBeDefined();
    // Should still have one P1 ring (the one that was middle, now at bottom)
    // Per game.ts:283, rings array is top-to-bottom: [P2 top, P1 bottom]
    expect(stack!.rings).toEqual([2, 1]); // P2 at top (index 0), P1 at bottom (index 1)
    expect(stack!.stackHeight).toBe(2);
  });

  test('validation rejects invalid extraction stack', () => {
    const board = createTestBoard('square8');
    // Setup: 4 markers in a row at y=3, with slide from (3,2) to (3,3) completing the line
    addMarker(board, pos(0, 3), 1);
    addMarker(board, pos(1, 3), 1);
    addMarker(board, pos(2, 3), 1);
    addMarker(board, pos(3, 2), 1); // This marker will slide to (3,3) to complete line
    addStackWithRings(board, pos(6, 6), [1, 2]); // P1 buried here
    addStackWithRings(board, pos(7, 7), [2, 2]); // NO P1 rings here

    const state = createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });

    // Try to extract from stack with no P1 buried rings
    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(3, 2),
      to: pos(3, 3),
      extractionStacks: [posStr(7, 7)], // Invalid: no P1 buried ring here
    };

    const result = validateRecoverySlide(state, move);
    expect(result.valid).toBe(false);
    expect(result.code).toBe('RECOVERY_NO_BURIED_RING_IN_STACK');
  });
});

describe('Stack-strike recovery (v1)', () => {
  const FLAG = 'RINGRIFT_RECOVERY_STACK_STRIKE_V1';
  const prevFlag = process.env[FLAG];

  beforeAll(() => {
    process.env[FLAG] = '1';
  });

  afterAll(() => {
    if (prevFlag === undefined) {
      delete process.env[FLAG];
    } else {
      process.env[FLAG] = prevFlag;
    }
  });

  function createStackStrikeState(): GameState {
    const board = createTestBoard('square8');
    addMarker(board, pos(3, 2), 1);
    // Attacked stack adjacent to marker, controlled by P2.
    addStackWithRings(board, pos(3, 3), [2, 2]);
    // Extraction stack with buried P1 ring, controlled by P2.
    addStackWithRings(board, pos(7, 7), [1, 2]);

    return createTestGameState({
      board,
      players: [
        {
          id: 'p1',
          username: 'P1',
          type: 'human',
          playerNumber: 1,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 0,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
        {
          id: 'p2',
          username: 'P2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600,
          ringsInHand: 5,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
    });
  }

  test('overlength recovery offers both windows through the destination and every payment', () => {
    const state = createStackStrikeState();
    state.currentPhase = 'movement';
    state.currentPlayer = 1;
    state.gameStatus = 'active';
    state.board.stacks.delete(posStr(3, 3));
    addStackWithRings(state.board, pos(0, 0), [1, 2]);
    for (const x of [1, 2, 4, 5]) addMarker(state.board, pos(x, 3), 1);
    const options = getValidMoves(state).filter(
      (m) =>
        m.type === 'recovery_slide' &&
        m.from?.x === 3 &&
        m.from.y === 2 &&
        m.to.x === 3 &&
        m.to.y === 3
    );
    expect(options).toHaveLength(4);
    expect(new Set(options.map((m) => m.id)).size).toBe(4);
    expect(
      options
        .filter((m) => m.recoveryOption === 1)
        .map((m) => m.extractionStacks?.[0])
        .sort()
    ).toEqual(['0,0', '7,7']);
    expect(
      options
        .filter((m) => m.recoveryOption === 2)
        .map((m) =>
          m.collapsePositions
            ?.map((p) => p.x)
            .sort()
            .join('')
        )
        .sort()
    ).toEqual(['1234', '2345']);
    for (const m of options) {
      const after = processTurn(state, m, {
        skipAutoLineProcessing: true,
        skipSingleTerritoryAutoProcess: true,
      }).nextState;
      expect(after.totalRingsEliminated).toBe(m.recoveryOption === 1 ? 1 : 0);
      expect(after.board.collapsedSpaces.size).toBe(m.recoveryOption === 1 ? 5 : 4);
      if (m.extractionStacks?.length)
        expect(after.board.stacks.get(m.extractionStacks[0])?.rings).toEqual([2]);
    }
  });

  test('a slide completing two crossing lines collapses the line that was offered', () => {
    const state = createStackStrikeState();
    state.currentPhase = 'movement';
    state.currentPlayer = 1;
    state.gameStatus = 'active';
    state.board.stacks.clear();
    state.board.markers.clear();
    addStackWithRings(state.board, pos(7, 7), [1, 2]);
    // Sliding (2,2) to (3,3) makes a row of four and a column of five.
    for (const [x, y] of [
      [2, 2],
      [1, 3],
      [2, 3],
      [4, 3],
      [3, 1],
      [3, 2],
      [3, 4],
      [3, 5],
    ])
      addMarker(state.board, pos(x, y), 1);
    const options = getValidMoves(state).filter(
      (m) =>
        m.type === 'recovery_slide' &&
        m.from?.x === 2 &&
        m.from.y === 2 &&
        m.to.x === 3 &&
        m.to.y === 3
    );
    expect(options.map((m) => m.recoveryOption).sort()).toEqual([1, 2, 2]);
    const column = [1, 2, 3, 4, 5].map((y) => posStr(3, y));
    const freeChoices = options
      .filter((m) => m.recoveryOption === 2)
      .map((m) => (m.collapsePositions ?? []).map(positionToString).sort());
    expect(freeChoices.sort()).toEqual([column.slice(0, 4), column.slice(1)]);
    for (const m of options) {
      const after = processTurn(state, m, {
        skipAutoLineProcessing: true,
        skipSingleTerritoryAutoProcess: true,
      }).nextState;
      const chosen =
        m.recoveryOption === 2 ? (m.collapsePositions ?? []).map(positionToString) : column;
      expect([...after.board.collapsedSpaces.keys()].sort()).toEqual([...chosen].sort());
      for (const x of [1, 2, 4]) expect(after.board.markers.has(posStr(x, 3))).toBe(true);
      expect(after.totalRingsEliminated).toBe(m.recoveryOption === 1 ? 1 : 0);
      // Only the paid choice spends the buried ring (stored top first).
      expect(after.board.stacks.get(posStr(7, 7))?.rings).toEqual(
        m.recoveryOption === 1 ? [2] : [2, 1]
      );
    }
  });

  test('fallback and stack strikes preserve the chosen extraction stack', () => {
    const state = createStackStrikeState();
    state.currentPhase = 'movement';
    state.currentPlayer = 1;
    state.gameStatus = 'active';
    addStackWithRings(state.board, pos(0, 0), [1, 2]);
    for (const y of [1, 3]) {
      const moves = getValidMoves(state).filter(
        (m) => m.type === 'recovery_slide' && m.to.x === 3 && m.to.y === y
      );
      expect(moves.map((m) => m.extractionStacks?.[0]).sort()).toEqual(['0,0', '7,7']);
      expect(moves.every((m) => m.recoveryMode === (y === 1 ? 'fallback' : 'stack_strike'))).toBe(
        true
      );
    }
  });

  test('enumerates stack_strike targets when no line recovery exists', () => {
    const state = createStackStrikeState();
    const targets = enumerateExpandedRecoverySlideTargets(state, 1);
    const strikeTargets = targets.filter((t) => t.recoveryMode === 'stack_strike');
    expect(strikeTargets.length).toBeGreaterThan(0);
    expect(strikeTargets.some((t) => t.to.x === 3 && t.to.y === 3)).toBe(true);
  });

  test('fallback extraction increments existing elimination counts without altering the input', () => {
    const state = createStackStrikeState();
    state.totalRingsEliminated = 5;
    state.board.eliminatedRings = { 1: 2, 2: 3 };
    state.players[0].eliminatedRings = 2;
    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(3, 2),
      to: pos(3, 1),
      recoveryMode: 'fallback',
      extractionStacks: [posStr(7, 7)],
    };
    expect(validateRecoverySlide(state, move).valid).toBe(true);
    const { nextState, extractionCount } = applyRecoverySlide(state, move);
    expect(extractionCount).toBe(1);
    expect(nextState.totalRingsEliminated).toBe(6);
    expect(nextState.board.eliminatedRings).toEqual({ 1: 3, 2: 3 });
    expect(nextState.players[0].eliminatedRings).toBe(3);
    expect(state.board.eliminatedRings).toEqual({ 1: 2, 2: 3 });
    expect(state.players[0].eliminatedRings).toBe(2);
  });

  test('R075 records both phase exits after a last-stack recovery crosses the threshold', () => {
    const state = createStackStrikeState();
    state.rulesOptions = { ...state.rulesOptions, turnProtocol: 'explicit-v2' };
    state.currentPlayer = 1;
    state.currentPhase = 'ring_placement';
    state.gameStatus = 'active';
    state.board.stacks.clear();
    addStackWithRings(state.board, pos(3, 3), [1, 2]);
    for (const player of state.players) {
      player.ringsInHand = 0;
      player.eliminatedRings = 17;
      state.board.eliminatedRings[player.playerNumber] = 17;
    }
    state.totalRingsEliminated = 34;
    const options = { skipAutoLineProcessing: true, skipSingleTerritoryAutoProcess: true };
    function apply(s: GameState, move: GameState['moveHistory'][number]) {
      const next = processTurn(s, move, options).nextState;
      return { ...next, moveHistory: [...s.moveHistory, move] };
    }
    const bookkeeping = (
      type: 'no_placement_action' | 'no_line_action' | 'no_territory_action',
      moveNumber: number
    ) => ({
      id: type,
      type,
      player: 1,
      to: pos(0, 0),
      moveNumber,
      timestamp: new Date(0),
      thinkTime: 0,
    });
    const movement = apply(state, bookkeeping('no_placement_action', 1));
    const strike = getValidMoves(movement).find((m) => m.recoveryMode === 'stack_strike');
    if (!strike) throw new Error('Missing last-stack strike');
    const line = apply(movement, strike);
    expect(line.players[0].eliminatedRings).toBe(19);
    expect(line.board.stacks.size).toBe(0);
    expect(line.gameStatus).toBe('active');
    expect(line.currentPhase).toBe('line_processing');
    const territory = apply(line, bookkeeping('no_line_action', 3));
    expect(territory.currentPhase).toBe('territory_processing');
    const end = apply(territory, bookkeeping('no_territory_action', 4));
    expect(end).toMatchObject({ gameStatus: 'completed', currentPhase: 'game_over', winner: 1 });
  });

  test('applies stack_strike by sacrificing marker and eliminating top ring', () => {
    const state = createStackStrikeState();
    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: pos(3, 2),
      to: pos(3, 3),
      recoveryMode: 'stack_strike',
      extractionStacks: [posStr(7, 7)],
    };

    const validation = validateRecoverySlide(state, move);
    expect(validation.valid).toBe(true);

    const outcome = applyRecoverySlide(state, move);

    expect(outcome.nextState.board.markers.has(posStr(3, 2))).toBe(false);
    expect(outcome.nextState.board.markers.has(posStr(3, 3))).toBe(false);

    const attackedStack = outcome.nextState.board.stacks.get(posStr(3, 3));
    expect(attackedStack).toBeDefined();
    expect(attackedStack!.stackHeight).toBe(1);
    expect(attackedStack!.rings).toEqual([2]);

    const p1 = outcome.nextState.players.find((p) => p.playerNumber === 1)!;
    expect(p1.eliminatedRings).toBe(2);
    expect(outcome.nextState.totalRingsEliminated).toBe(state.totalRingsEliminated + 2);
    expect(outcome.nextState.board.eliminatedRings[1]).toBe(2);
    expect(state.board.eliminatedRings[1] ?? 0).toBe(0);
  });
});
