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
  /** Points that win. For more than two players: the same number, or one for three and one for four. */
  target: number | readonly [three: number, four: number];
  claim: NonNullable<RulesChoice['claim']>;
}

/**
 * Three or four players on the small boards. More players hold fewer rings each and win by territory
 * with fewer spaces, so the target must fall, not grow: at 48 and 60 territory ended 83 of 85 test
 * games on square8, at 30 about half (28 December 2026, weak computer players).
 */
const SMALL_BOARD_MORE_PLAYERS = 30;

const STANDARD: Record<BoardType, { two: Standard; more: Standard }> = {
  square8: {
    two: { rings: 24, target: 48, claim: 'keep-a-stack' },
    more: { rings: 18, target: SMALL_BOARD_MORE_PLAYERS, claim: 'keep-a-stack' },
  },
  square19: {
    two: { rings: 72, target: 144, claim: 'keep-a-stack' },
    more: { rings: 72, target: [192, 240], claim: 'keep-a-stack' },
  },
  hex8: {
    two: { rings: 24, target: 56, claim: 'last-stack' },
    more: { rings: 18, target: SMALL_BOARD_MORE_PLAYERS, claim: 'last-stack' },
  },
  hexagonal: {
    two: { rings: 96, target: 384, claim: 'last-stack' },
    more: { rings: 96, target: [512, 640], claim: 'last-stack' },
  },
};

const JOINED_TARGET = { sides: 36, corners: 60 } as const;

/** Joined edges exist for two players on the small square board. */
export const canJoinEdges = (boardType: BoardType, numPlayers: number): boolean =>
  boardType === 'square8' && numPlayers === 2;

export const standardClaim = (boardType: BoardType): Standard['claim'] =>
  STANDARD[boardType].two.claim;

const targetFor = (target: Standard['target'], numPlayers: number): number =>
  typeof target === 'number' ? target : target[numPlayers === 3 ? 0 : 1];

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
    pointsTarget: joined ? JOINED_TARGET[joined] : targetFor(standard.target, numPlayers),
    ...((claim ?? standard.claim) === 'keep-a-stack' && { territoryClaim: 'keep-a-stack' }),
    ...(joined && { boardEdges: 'joined' }),
    ...(joined === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);
