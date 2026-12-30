import { positionKeys, storedKey } from '../positionKeys';
import {
  deriveTerritoryEliminationContext,
  getPendingTerritorySelfEliminationRegion,
} from '../turnHistory';
import { isStackEligibleForElimination } from '../aggregates/EliminationAggregate';
import {
  GameState,
  ProcessTerritoryAction,
  EliminateStackAction,
  ValidationResult,
} from '../types';

export function validateProcessTerritory(
  state: GameState,
  action: ProcessTerritoryAction
): ValidationResult {
  // 1. Phase Check
  if (state.currentPhase !== 'territory_processing') {
    return { valid: false, reason: 'Not in territory processing phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn Check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  // 3. Region Existence Check
  const region = state.board.territories.get(action.regionId);
  if (!region) {
    return { valid: false, reason: 'Region not found', code: 'REGION_NOT_FOUND' };
  }

  // 4. Disconnection Check
  if (!region.isDisconnected) {
    return { valid: false, reason: 'Region is not disconnected', code: 'REGION_NOT_DISCONNECTED' };
  }

  // 5. Prerequisite Check (Self-Elimination)
  //
  // The written rules state that before processing a specific disconnected
  // region, the player must already have at least one ring or stack cap under
  // their control outside that region. In the shared engine, we currently
  // enforce this prerequisite at the level of explicit elimination actions
  // (ELIMINATE_STACK and friends), not at PROCESS_TERRITORY itself.
  //
  // This keeps PROCESS_TERRITORY focused on selecting which region to
  // process, while the actual payment of the cost is handled via separate
  // actions and validators. The RefactoredEngine.rules tests (especially
  // the action-surface coverage for PROCESS_TERRITORY) assume that this
  // action is valid as long as the phase, turn, region existence, and
  // disconnection checks pass.

  return { valid: true };
}

export function validateEliminateStack(
  state: Pick<GameState, 'currentPhase' | 'currentPlayer' | 'board' | 'moveHistory'>,
  action: EliminateStackAction
): ValidationResult {
  // The action API handles stack payments during territory processing.
  if (state.currentPhase !== 'territory_processing') {
    return { valid: false, reason: 'Not in territory processing phase', code: 'INVALID_PHASE' };
  }

  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  // Resolve the same cell as the mutator on axial and cube saves.
  const key = storedKey(state.board.stacks, action.stackPosition, state.board.type);
  const stack = state.board.stacks.get(key);

  if (!stack) {
    return { valid: false, reason: 'Stack not found', code: 'STACK_NOT_FOUND' };
  }

  if (stack.stackHeight <= 0) {
    return { valid: false, reason: 'Stack is empty', code: 'EMPTY_STACK' };
  }

  // A recovery price must follow a claim on this recovery turn. A supplied
  // context alone must never enable extraction from an opponent's stack.
  const region = getPendingTerritorySelfEliminationRegion(state, action.playerId);
  const context = deriveTerritoryEliminationContext(state, action.playerId);
  const requested = action.eliminationContext ?? 'territory';
  // Legacy actions can omit the claim history for ordinary cap costs.
  const wrongCost = region
    ? requested !== context
    : context === 'recovery' || requested === 'recovery';
  if (wrongCost) {
    return { valid: false, reason: 'Wrong territory payment context', code: 'INVALID_CONTEXT' };
  }
  if (region?.spaces.some((pos) => positionKeys(pos, state.board.type).includes(key))) {
    return {
      valid: false,
      reason: 'Payment must come from outside the claim',
      code: 'INVALID_POSITION',
    };
  }
  if (context === 'recovery') {
    const eligibility = isStackEligibleForElimination(stack, context, action.playerId);
    if (!eligibility.eligible)
      return { valid: false, reason: eligibility.reason, code: 'NO_BURIED_RING' };
  } else if (stack.controllingPlayer !== action.playerId) {
    return { valid: false, reason: 'Stack is not controlled by player', code: 'NOT_YOUR_STACK' };
  }

  return { valid: true };
}
