import type { BoardState } from '../types/game';
import { farAheadPlayer, hadStackAtTurnStart, type TurnStart } from './multiplierScoring';

/** What a game's options can add to the check of a territory claim. */
export interface ClaimLimits {
  /** A normal claim needs two eligible stacks outside the region, so that one is left after paying. */
  keepsStack?: boolean;
  /** No normal claim this turn: the player controlled no stack when it began. */
  noStackAtStart?: boolean;
  /** At most one player may control stacks in the region (RR-CANON-R147). */
  oneOwner?: boolean;
}

/** What the game's options add to the check of a claim by the current player: normally nothing. */
export function claimLimits(state: TurnStart): ClaimLimits {
  const { rulesOptions } = state;
  const claim = rulesOptions?.territoryClaim;
  const needsStackAtStart =
    claim === 'stack-at-start' ||
    (claim === 'any-when-ahead' && farAheadPlayer(state) === undefined);
  // `territoryRules` is the older name for this rule and the land target together.
  const oneOwner =
    rulesOptions?.claimStacks === 'one-player' || rulesOptions?.territoryRules === 'land-target';
  return {
    ...(claim === 'keep-a-stack' && { keepsStack: true }),
    ...(needsStackAtStart && !hadStackAtTurnStart(state) && { noStackAtStart: true }),
    ...(oneOwner && { oneOwner }),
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
