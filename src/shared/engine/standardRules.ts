import type { BoardType, RulesOptions } from '../types/game';
import { departureRulesForNewGame } from './departures';

/**
 * The rules a new game gets. A game carries its rules in `rulesOptions`, so a
 * change here never changes a game that exists: one without `scoring` has the
 * rules from before 28 December 2026 (eliminated rings win, and a claim may use
 * the last stack). See docs/rules/STANDARD_RULES.md.
 */
export interface RulesChoice {
  /** The rules from before 28 December 2026. */
  classic?: boolean | undefined;
  /** Square8, two players: joined edges, with territory over the sides or over corners too. */
  edges?: 'sides' | 'corners' | undefined;
  /** What a claim may cost, when it is not the board's standard: `last-stack` is "sudden death". */
  claim?: 'keep-a-stack' | 'last-stack' | undefined;
}

interface Standard {
  rings: number;
  /** Points that win with two players. */
  target: number;
  claim: NonNullable<RulesChoice['claim']>;
}

const STANDARD: Record<BoardType, { two: Standard; more: Standard }> = {
  square8: {
    two: { rings: 24, target: 48, claim: 'keep-a-stack' },
    more: { rings: 18, target: 36, claim: 'keep-a-stack' },
  },
  square19: {
    two: { rings: 72, target: 144, claim: 'keep-a-stack' },
    more: { rings: 72, target: 144, claim: 'keep-a-stack' },
  },
  hex8: {
    two: { rings: 24, target: 56, claim: 'last-stack' },
    more: { rings: 18, target: 42, claim: 'last-stack' },
  },
  hexagonal: {
    two: { rings: 96, target: 384, claim: 'last-stack' },
    more: { rings: 96, target: 384, claim: 'last-stack' },
  },
};

const JOINED_TARGET = { sides: 36, corners: 60 } as const;

/** Joined edges exist for two players on the small square board. */
export const canJoinEdges = (boardType: BoardType, numPlayers: number): boolean =>
  boardType === 'square8' && numPlayers === 2;

export const standardClaim = (boardType: BoardType): Standard['claim'] =>
  STANDARD[boardType].two.claim;

/** The full rules of a new game, with everything that differs from the old ones written out. */
export function rulesForNewGame(
  boardType: BoardType,
  numPlayers: number,
  { classic, edges, claim }: RulesChoice = {}
): RulesOptions {
  const base: RulesOptions =
    numPlayers === 2 ? { swapRuleEnabled: false } : { ...departureRulesForNewGame(numPlayers) };
  if (classic) return base;
  const standard = STANDARD[boardType][numPlayers === 2 ? 'two' : 'more'];
  const joined = edges && canJoinEdges(boardType, numPlayers) ? edges : undefined;
  return {
    ...base,
    ringsPerPlayer: standard.rings,
    scoring: 'multiplier',
    // More players need more points, in the proportion of RR-CANON-R061.
    pointsTarget: joined
      ? JOINED_TARGET[joined]
      : Math.round((standard.target * (numPlayers + 1)) / 3),
    ...((claim ?? standard.claim) === 'keep-a-stack' && { territoryClaim: 'keep-a-stack' }),
    ...(joined && { boardEdges: 'joined' }),
    ...(joined === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);
