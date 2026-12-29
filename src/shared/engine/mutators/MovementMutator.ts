import type { GameState, MoveStackAction } from '../types';
import type { GameState as SharedGameState } from '../../types/game';
import { mutateMovement as applyAction } from '../aggregates/MovementAggregate';

/** Adapt the action engine's read-only state as the capture mutator does.
 * Both hosts must resolve intermediate markers before charging the landing.
 */
export function mutateMovement(state: GameState, action: MoveStackAction): GameState {
  const next = applyAction(state as unknown as SharedGameState, action);
  return next as unknown as GameState;
}
