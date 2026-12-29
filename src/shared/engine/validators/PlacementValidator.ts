import type { GameState, PlaceRingAction, SkipPlacementAction, ValidationResult } from '../types';
import { BOARD_CONFIGS, type GameState as CanonicalGameState } from '../../types/game';
import {
  type PlacementContext,
  validatePlacementOnBoard,
  validateSkipPlacement as validateCanonicalSkip,
} from '../aggregates/PlacementAggregate';

// Keep the original board API while sharing the aggregate's cell and count checks.
export { validatePlacementOnBoard };
export type { PlacementContext, PlacementValidationResult } from '../aggregates/PlacementAggregate';

/**
 * GameEngine-facing placement validator. This is a thin wrapper around the
 * board-level validatePlacementOnBoard helper that adds phase/turn checks
 * and maps errors into the shared ValidationResult shape.
 */
export function validatePlacement(state: GameState, action: PlaceRingAction): ValidationResult {
  // 1. Phase check
  if (state.currentPhase !== 'ring_placement') {
    return { valid: false, reason: 'Not in ring placement phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  const player = state.players.find((p) => p.playerNumber === action.playerId);
  if (!player) {
    return { valid: false, reason: 'Player not found', code: 'PLAYER_NOT_FOUND' };
  }

  if (!Number.isInteger(action.count) || action.count <= 0) {
    return { valid: false, reason: 'Must place at least 1 ring', code: 'INVALID_COUNT' };
  }

  if (player.ringsInHand <= 0 || player.ringsInHand < action.count) {
    return {
      valid: false,
      reason: 'Not enough rings in hand',
      code: 'INSUFFICIENT_RINGS',
    };
  }

  const boardType = state.board.type;
  const boardConfig = BOARD_CONFIGS[boardType];
  const ringsPerPlayerCap = state.rulesOptions?.ringsPerPlayer ?? boardConfig.ringsPerPlayer;

  const ctx: PlacementContext = {
    boardType,
    player: action.playerId,
    ringsInHand: player.ringsInHand,
    ringsPerPlayerCap,
  };

  const result = validatePlacementOnBoard(state.board, action.position, action.count, ctx);

  if (!result.valid) {
    return {
      valid: false,
      reason: result.reason ?? 'Invalid placement',
      code: result.code ?? 'INVALID_PLACEMENT',
    };
  }

  return { valid: true };
}

/** The shared GameEngine uses a narrower view of the same placement state. */
export function validateSkipPlacement(
  state: GameState,
  action: SkipPlacementAction
): ValidationResult {
  return validateCanonicalSkip(state as unknown as CanonicalGameState, action);
}
