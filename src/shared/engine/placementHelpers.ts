/**
 * Placement Helpers - Shared placement application and skip-placement logic
 *
 * @module placementHelpers
 *
 * This module provides placement application and skip-placement decision logic.
 * It works in conjunction with PlacementAggregate and PlacementValidator:
 *
 * Canonical module hierarchy for placement logic:
 * - `./aggregates/PlacementAggregate.ts` - Core placement validation and enumeration
 * - `./validators/PlacementValidator.ts` - Board-level placement validation
 * - `./mutators/PlacementMutator.ts` - Board-level placement application
 * - This module - Decision enumeration and GameState-level updates
 *
 * For new code, prefer importing from PlacementAggregate for enumeration and
 * validation. This module focuses on GameState-level application and
 * skip-placement eligibility.
 */

import type { GameState, Move } from '../types/game';
import { storedKey } from './positionKeys';
import { mutatePlacement, validateSkipPlacement } from './aggregates/PlacementAggregate';

/**
 * Shared helpers for placement application and skip-placement decisions.
 *
 * This module is intended to absorb the remaining duplication between:
 *
 * - Backend:
 *   - `GameEngine.applyMove` branches for `place_ring` and `skip_placement`,
 *   - `RuleEngine.validateSkipPlacement`, and
 * - Sandbox:
 *   - `ClientSandboxEngine.tryPlaceRings`,
 *   - `sandboxPlacement.enumerateLegalRingPlacements`, and
 *   - sandbox skip-placement gating in `ClientSandboxEngine`.
 *
 * Core legality checks and board-level placement semantics are already
 * centralised in:
 *
 * - [`validatePlacementOnBoard()`](src/shared/engine/validators/PlacementValidator.ts:76)
 * - [`applyPlacementOnBoard()`](src/shared/engine/mutators/PlacementMutator.ts:16)
 *
 * The helpers here sit one level above those primitives and:
 *
 * - operate directly on the canonical {@link GameState} / {@link Move} types
 *   used by backend and sandbox engines, and
 * - define a single source of truth for:
 *   - how `place_ring` moves update `ringsInHand` and board stacks, and
 *   - when `skip_placement` is a legal decision for the active player.
 */

/**
 * Result of applying a canonical `place_ring` move.
 */
export interface PlacementApplicationOutcome {
  /**
   * Next GameState after applying the placement, including:
   *
   * - updated board stacks/markers in accordance with
   *   [`applyPlacementOnBoard()`](src/shared/engine/mutators/PlacementMutator.ts:16),
   * - decremented `ringsInHand` for the acting player, and
   * - updated `lastMoveAt` and `moveHistory` (when hosts choose to record
   *   the move here rather than in a higher-level GameEngine wrapper).
   */
  nextState: GameState;

  /**
   * Number of rings actually placed as part of this move. This will usually
   * equal `move.placementCount ?? 1` but is modelled explicitly so callers
   * can distinguish between:
   *
   * - requested count (from the wire payload), and
   * - effective count (clamped by supply / per-cell caps).
   */
  placementCount: number;

  /**
   * True when the placement landed on an existing stack (merge) rather than
   * creating a brand-new stack on an empty cell. This mirrors the
   * `placedOnStack` diagnostic flag sometimes recorded by backend engines.
   */
  placedOnStack: boolean;
}

/**
 * Apply a canonical `place_ring` move to the given GameState.
 *
 * Responsibilities (once implemented):
 *
 * - Interpret the {@link Move}:
 *   - require `move.type === 'place_ring'`,
 *   - use `move.to` as the destination position, and
 *   - treat `move.placementCount ?? 1` as the requested number of rings.
 * - Derive a placement context for the acting player from the GameState
 *   (ringsInHand, per-player cap from BOARD_CONFIGS, boardType).
 * - Delegate per-cell legality and no-dead-placement checks to
 *   [`validatePlacementOnBoard()`](src/shared/engine/validators/PlacementValidator.ts:76).
 * - Call [`applyPlacementOnBoard()`](src/shared/engine/mutators/PlacementMutator.ts:16)
 *   to update the BoardState, then project the board-level result back into
 *   GameState:
 *   - decrement `ringsInHand` for the acting player,
 *   - update board stacks and markers,
 *   - leave `totalRingsInPlay` unchanged to match current backend semantics
 *     (global pool initialised from BOARD_CONFIGS), and
 *   - refresh `lastMoveAt`.
 *
 * Error handling:
 *
 * - This helper assumes the move has already been validated by the shared
 *   placement validators or an equivalent rules layer.
 * - It is permitted to throw when structural invariants are violated
 *   (e.g. referenced player not found), but should not re-encode placement
 *   legality checks.
 */
export function applyPlacementMove(state: GameState, move: Move): PlacementApplicationOutcome {
  if (move.type !== 'place_ring') {
    throw new Error(`applyPlacementMove: Expected 'place_ring' move, got '${move.type}'`);
  }

  const playerObj = state.players.find((p) => p.playerNumber === move.player);
  if (!playerObj) {
    throw new Error('applyPlacementMove: Player not found');
  }

  const requestedCount = move.placementCount ?? 1;
  const effectiveCount = Math.min(requestedCount, playerObj.ringsInHand);

  if (effectiveCount <= 0) {
    // No rings to place - return state unchanged with zero placed
    return {
      nextState: state,
      placementCount: 0,
      placedOnStack: false,
    };
  }

  const key = storedKey(state.board.stacks, move.to, state.board.type);
  const isPlacingOnStack = (state.board.stacks.get(key)?.rings.length ?? 0) > 0;
  const nextState = mutatePlacement(state, {
    type: 'PLACE_RING',
    playerId: move.player,
    position: move.to,
    count: effectiveCount,
  });

  return {
    nextState,
    placementCount: effectiveCount,
    placedOnStack: isPlacingOnStack,
  };
}

/**
 * Result of evaluating whether the active player is allowed to perform a
 * `skip_placement` decision in the current state.
 *
 * This compatibility API uses canSkip in place of the validator's valid flag.
 */
export interface SkipPlacementEligibilityResult {
  /**
   * True when a `skip_placement` move is legal for the specified player in
   * the current state; false otherwise.
   */
  canSkip: boolean;
  /**
   * Optional human-readable explanation for why skip is disallowed. Provided
   * only when `canSkip === false`.
   */
  reason?: string;
  /**
   * Optional machine-readable code describing the reason. Intended to align
   * with the error codes used by
   * [`validateSkipPlacement()`](src/shared/engine/validators/PlacementValidator.ts:295)
   * and the backend `RuleEngine.validateSkipPlacement` helper.
   */
  code?: string;
}

/** R075 requires a legal placement to decline and a move, capture or recovery right. */
export function evaluateSkipPlacementEligibility(
  state: GameState,
  player: number
): SkipPlacementEligibilityResult {
  const { valid, ...details } = validateSkipPlacement(state, {
    type: 'SKIP_PLACEMENT',
    playerId: player,
  });
  return { canSkip: valid, ...details };
}
