import type { BoardState, RulesOptions } from '../types/game';
import { usesLandTarget } from './core';

/** What a game's options can add to the check of a territory claim. */
export interface ClaimLimits {
  /** A normal claim needs two eligible stacks outside the region, so that one is left after paying. */
  keepsStack?: boolean;
  /** At most one player may control stacks in the region (RR-CANON-R147). */
  oneOwner?: boolean;
}

/** What the game's options add to the check of a territory claim: normally nothing. */
export function claimLimits(state: { rulesOptions?: RulesOptions | undefined }): ClaimLimits {
  return {
    ...(state.rulesOptions?.territoryClaim === 'keep-a-stack' && { keepsStack: true }),
    ...(usesLandTarget(state) && { oneOwner: true }),
  };
}

/** Whether two or more players control stacks on these spaces. Buried rings do not count. */
export function hasSeveralOwners(board: BoardState, regionKeys: ReadonlySet<string>): boolean {
  const owners = new Set<number>();
  for (const [key, stack] of board.stacks) {
    if (regionKeys.has(key)) owners.add(stack.controllingPlayer);
  }
  return owners.size > 1;
}
