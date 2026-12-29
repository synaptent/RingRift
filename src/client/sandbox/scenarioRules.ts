import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import type { RulesOptions } from '../../shared/types/game';

/** Shown with a practice position that does not use the rules of a new game. */
export const CLASSIC_POSITION_NOTE =
  'This position uses the classic rules: taking out enough rings wins, there are no points, and your last stack may pay for an area.';

/** A position without points is played by the classic rules (docs/rules/STANDARD_RULES.md). */
export function usesClassicRules(state: { rulesOptions?: RulesOptions | undefined }): boolean {
  return !usesMultiplierScoring(state);
}
