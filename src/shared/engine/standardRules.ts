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
  /** What a claim may cost: `keep-a-stack` is the standard, `last-stack` is "sudden death". */
  claim?: 'keep-a-stack' | 'last-stack' | undefined;
}

interface Standard {
  /** Rings at the start, for each player. */
  rings: number;
  /** Points that win with two, three and four players. */
  targets: readonly [two: number, three: number, four: number];
}

/**
 * Three or four players win by territory with fewer spaces, so their target must fall, not grow. All
 * targets were tested with several kinds of computer player (28 December 2026): STANDARD_RULES.md.
 */
const STANDARD: Record<BoardType, Standard> = {
  square8: { rings: 24, targets: [48, 24, 24] },
  square19: { rings: 72, targets: [120, 60, 48] },
  hex8: { rings: 24, targets: [56, 36, 30] },
  hexagonal: { rings: 96, targets: [336, 240, 168] },
};

const JOINED_TARGET = { sides: 36, corners: 60 } as const;

/** Joined edges exist for two players on the small square board. */
export const canJoinEdges = (boardType: BoardType, numPlayers: number): boolean =>
  boardType === 'square8' && numPlayers === 2;

/** The full rules of a new game, with everything that differs from the old ones written out. */
export function rulesForNewGame(
  boardType: BoardType,
  numPlayers: number,
  { classic, edges, claim }: RulesChoice = {}
): RulesOptions {
  const base: RulesOptions =
    numPlayers === 2 ? { swapRuleEnabled: false } : { ...departureRulesForNewGame(numPlayers) };
  if (classic) return base;
  const { rings, targets } = STANDARD[boardType];
  const [two, three, four] = targets;
  const target = numPlayers === 2 ? two : numPlayers === 3 ? three : four;
  const joined = edges && canJoinEdges(boardType, numPlayers) ? edges : undefined;
  return {
    ...base,
    ringsPerPlayer: rings,
    scoring: 'multiplier',
    pointsTarget: joined ? JOINED_TARGET[joined] : target,
    ...(claim !== 'last-stack' && { territoryClaim: 'keep-a-stack' }),
    ...(joined && { boardEdges: 'joined' }),
    ...(joined === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);
