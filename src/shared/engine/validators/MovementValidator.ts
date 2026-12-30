import type { GameState, MoveStackAction, ValidationResult } from '../types';
import { validateMovement as validateStep } from '../aggregates/MovementAggregate';

/** The original action API also accepts axial pairs. The aggregate expects cube coordinates. */
export function validateMovement(state: GameState, action: MoveStackAction): ValidationResult {
  if (state.board.type === 'hexagonal' || state.board.type === 'hex8') {
    const cube = (pos: MoveStackAction['from']) =>
      pos && pos.z == null ? { ...pos, z: -pos.x - pos.y } : pos;
    return validateStep(state, { ...action, from: cube(action.from), to: cube(action.to) });
  }
  return validateStep(state, action);
}
