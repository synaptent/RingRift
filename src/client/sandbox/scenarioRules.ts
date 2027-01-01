import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import type { RulesChoice } from '../../shared/engine/standardRules';
import type { RulesOptions } from '../../shared/types/game';

/** Shown with a practice position that does not use the rules of a new game. */
export const CLASSIC_POSITION_NOTE =
  'This position uses the classic rules: taking out enough rings wins, there are no points, and your last stack may pay for an area.';

/** A position without points is played by the classic rules (docs/rules/STANDARD_RULES.md). */
export function usesClassicRules(state: { rulesOptions?: RulesOptions | undefined }): boolean {
  return !usesMultiplierScoring(state);
}

/**
 * Play again follows the board just played. Setup may still show a different choice. It starts a new
 * game, so an older save continues with today's rules and numbers for that kind of game.
 */
export function rematchChoice(
  state: { rulesOptions?: RulesOptions | undefined },
  setup?: RulesChoice
): RulesChoice {
  if (usesClassicRules(state)) return { classic: true };
  const rules = state.rulesOptions;
  const played = {
    leaveRing: rules?.leaveRing === 'either',
    realMoves: rules?.realMoves === 'played',
    claimStacks: rules?.claimStacks === 'one-player',
  };
  // A saved position alone cannot opt a player into a hidden trial, or out of a new game's rules.
  const trial = (key: keyof typeof played) =>
    setup?.[key] === played[key] && { [key]: played[key] };
  return {
    ...(rules?.territoryClaim !== 'keep-a-stack' && { claim: 'last-stack' }),
    ...(rules?.boardEdges === 'joined' && {
      edges: rules.territoryJoins === 'corners' ? 'corners' : 'sides',
    }),
    ...trial('leaveRing'),
    ...trial('realMoves'),
    ...trial('claimStacks'),
  };
}
