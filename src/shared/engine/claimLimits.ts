import type { RulesOptions } from '../types/game';

/** What the game's options add to the check of a territory claim: normally nothing. */
export function claimLimits(state: { rulesOptions?: RulesOptions | undefined }): {
  keepsStack?: true;
} {
  return state.rulesOptions?.territoryClaim === 'keep-a-stack' ? { keepsStack: true } : {};
}
