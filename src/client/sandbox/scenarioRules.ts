import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import { hasLevels, levelOf, type RulesChoice } from '../../shared/engine/standardRules';
import type { BoardType, RulesOptions } from '../../shared/types/game';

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
  {
    rulesOptions: rules = {},
    boardType,
  }: { rulesOptions?: RulesOptions | undefined; boardType: BoardType },
  setup?: RulesChoice
): RulesChoice {
  if (usesClassicRules({ rulesOptions: rules })) return { classic: true };
  const claimStacks = rules.claimStacks === 'one-player';
  // A saved position alone cannot opt a player into a hidden trial, or out of a new game's rules.
  const trial = setup?.claimStacks === claimStacks && { claimStacks };
  if (!rules.boardEdges && hasLevels(boardType)) return { level: levelOf(rules), ...trial };
  const suddenDeath = !rules.territoryClaim;
  const edges = !rules.boardEdges ? undefined : (rules.territoryJoins ?? 'sides');
  return {
    ...(suddenDeath && { claim: 'last-stack' }),
    ...(edges && { edges }),
    // Stacks left only markers where a new game lets them leave a ring: those are the starter rules.
    ...(edges === 'sides' && !suddenDeath && !rules.leaveRing && { leaveRing: false }),
    ...trial,
  };
}
