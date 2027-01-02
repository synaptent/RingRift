import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import { canLeaveRings, type RulesChoice } from '../../shared/engine/standardRules';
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
  state: {
    rulesOptions?: RulesOptions | undefined;
    boardType?: BoardType;
    players?: readonly unknown[];
  },
  setup?: RulesChoice
): RulesChoice {
  if (usesClassicRules(state)) return { classic: true };
  const rules = state.rulesOptions;
  const played = {
    realMoves: rules?.realMoves === 'played',
    claimStacks: rules?.claimStacks === 'one-player',
  };
  // A saved position alone cannot opt a player into a hidden trial, or out of a new game's rules.
  const trial = (key: keyof typeof played) =>
    setup?.[key] === played[key] && { [key]: played[key] };
  const edges =
    rules?.boardEdges !== 'joined'
      ? undefined
      : rules.territoryJoins === 'corners'
        ? 'corners'
        : 'sides';
  const suddenDeath = rules?.territoryClaim !== 'keep-a-stack';
  // Stacks left only markers where a new game lets them leave a ring: those are the starter rules.
  const starter =
    !suddenDeath &&
    !rules?.leaveRing &&
    !!state.boardType &&
    canLeaveRings(state.boardType, state.players?.length ?? 2, edges);
  return {
    ...(suddenDeath && { claim: 'last-stack' }),
    ...(edges && { edges }),
    ...(starter && { leaveRing: false }),
    ...trial('realMoves'),
    ...trial('claimStacks'),
  };
}
