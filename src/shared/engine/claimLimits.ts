import type { BoardState, RulesOptions } from '../types/game';

/** What a game's options can add to the check of a territory claim. */
export interface ClaimLimits {
  /** A normal claim needs two eligible stacks outside the region, so that one is left after paying. */
  keepsStack?: boolean;
  /** At most one player may control stacks in the region (RR-CANON-R147). */
  oneOwner?: boolean;
}

/** What the game's options add to the check of a territory claim: normally nothing. */
export function claimLimits({ rulesOptions }: { rulesOptions?: RulesOptions | undefined }) {
  // `territoryRules` is the older name for this rule and the land target together.
  const oneOwner =
    rulesOptions?.claimStacks === 'one-player' || rulesOptions?.territoryRules === 'land-target';
  const limits: ClaimLimits = {
    ...(rulesOptions?.territoryClaim === 'keep-a-stack' && { keepsStack: true }),
    ...(oneOwner && { oneOwner }),
  };
  return limits;
}

/** Whether two or more players control stacks on these spaces. Buried rings do not count. */
export function hasSeveralOwners(board: BoardState, regionKeys: ReadonlySet<string>): boolean {
  const owners = new Set<number>();
  for (const [key, stack] of board.stacks) {
    if (regionKeys.has(key)) owners.add(stack.controllingPlayer);
  }
  return owners.size > 1;
}
