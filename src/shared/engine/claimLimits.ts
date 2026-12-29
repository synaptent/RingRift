import type { BoardState, RulesOptions } from '../types/game';

/** What the game's options add to the check of a territory claim: normally nothing. */
export function claimLimits(state: { rulesOptions?: RulesOptions | undefined }): {
  keepsStack?: true;
  onePlayersStacks?: true;
} {
  const { territoryClaim, claimStacks } = state.rulesOptions ?? {};
  return {
    ...(territoryClaim === 'keep-a-stack' && { keepsStack: true as const }),
    ...(claimStacks === 'one-player' && { onePlayersStacks: true as const }),
  };
}

/** RR-CANON-R147: two or more players control stacks on these spaces. */
export function hasStacksOfSeveralPlayers(
  board: Pick<BoardState, 'stacks'>,
  spaces: ReadonlySet<string>
): boolean {
  let owner: number | undefined;
  for (const [key, stack] of board.stacks) {
    if (!spaces.has(key)) continue;
    if (owner !== undefined && owner !== stack.controllingPlayer) return true;
    owner = stack.controllingPlayer;
  }
  return false;
}
