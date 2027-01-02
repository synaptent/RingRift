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
  /**
   * Three or four players: a claim only where at most one player has stacks (RR-CANON-R147). Left
   * out, the board decides: `claimsNeedOneOwner`. Changing it is not offered to players yet.
   */
  claimStacks?: boolean | undefined;
  /**
   * Two players: rounds counted by the real moves players made, where placing one ring and losing it
   * on a marker is none (RR-CANON-R174). Not offered to players yet. Three and four players have it.
   */
  realMoves?: boolean | undefined;
  /**
   * Square8, two players, normal edges: a stack may leave its top or bottom ring instead of a
   * marker, with its own points target. An option, not offered to players yet.
   */
  leaveRing?: boolean | undefined;
}

/**
 * The rings each player starts with, and the points that win. For three and four players also the
 * spaces that win, where test games chose another number than RR-CANON-R064's formula.
 */
type Numbers = readonly [rings: number, points: number, spaces?: number];

/**
 * Three or four players win by territory with fewer spaces, so they do not need more points than two.
 * No simple formula gives these numbers. They come from test games with several kinds of
 * computer player, for three and four players together with the rules of 29 December 2026
 * (RR-CANON-R064, R147, R174). Hexagonal has no fitting numbers for them: STANDARD_RULES.md.
 */
const STANDARD: Record<BoardType, Record<2 | 3 | 4, Numbers>> = {
  square8: { 2: [24, 48], 3: [24, 30], 4: [24, 27] },
  square10: { 2: [36, 60], 3: [36, 48], 4: [36, 42] }, // A tested option: isPracticeOnlyBoard
  square19: { 2: [72, 120], 3: [72, 120], 4: [72, 108] },
  hex8: { 2: [24, 60], 3: [15, 30, 21], 4: [15, 29, 17] },
  hexagonal: { 2: [96, 336], 3: [96, 240], 4: [96, 168] },
};

/** Boards on which three and four players have the claim rule R147. On hexagonal it is still open. */
export const claimsNeedOneOwner = (boardType: BoardType, numPlayers: number): boolean =>
  numPlayers > 2 && boardType !== 'hexagonal';

const JOINED_TARGET = { sides: 40, corners: 60 } as const;
/** Leaving rings makes more stacks, so points come faster. */
const LEAVE_RING_TARGET = 72;

/** Joined edges exist for two players on the small square board. */
export const canJoinEdges = (boardType: BoardType, numPlayers: number): boolean =>
  boardType === 'square8' && numPlayers === 2;

/** A stack may leave a ring only where that was tested, and not with joined edges. */
export const canLeaveRings = (boardType: BoardType, numPlayers: number, edges?: string): boolean =>
  boardType === 'square8' && numPlayers === 2 && !edges;

/** The full rules of a new game, with everything that differs from the old ones written out. */
export function rulesForNewGame(
  boardType: BoardType,
  numPlayers: number,
  { classic, edges, claim, claimStacks, realMoves, leaveRing }: RulesChoice = {}
): RulesOptions {
  const base: RulesOptions =
    numPlayers === 2 ? { swapRuleEnabled: false } : { ...departureRulesForNewGame(numPlayers) };
  if (classic) return base;
  const several = numPlayers > 2;
  const [rings, points, spaces] = STANDARD[boardType][several ? (numPlayers === 3 ? 3 : 4) : 2];
  const oneOwner = claimStacks ?? claimsNeedOneOwner(boardType, numPlayers);
  const joined = edges && canJoinEdges(boardType, numPlayers) ? edges : undefined;
  const leaves = leaveRing && canLeaveRings(boardType, numPlayers, joined);
  return {
    ...base,
    ringsPerPlayer: rings,
    scoring: 'multiplier',
    pointsTarget: joined ? JOINED_TARGET[joined] : leaves ? LEAVE_RING_TARGET : points,
    ...(claim !== 'last-stack' && { territoryClaim: 'keep-a-stack' }),
    ...(several && { landTarget: 'alone' }),
    ...(spaces && { landSpaces: spaces }),
    ...(several && oneOwner && { claimStacks: 'one-player' }),
    ...((several || realMoves) && { realMoves: 'played' }),
    ...(leaves && { leaveRing: 'either' }),
    ...(joined && { boardEdges: 'joined' }),
    ...(joined === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);

/**
 * Rules that are not in use yet, which only the practice board offers: `realMoves` and `leaveRing` for
 * two players, and for three or four another claim rule than the board's own.
 */
export const hasTrialRules = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => {
  if (!rules) return false;
  const { landTarget, claimStacks, territoryRules, realMoves, leaveRing } = rules;
  // Only games of three or four have the land target.
  const usual = !!landTarget && !!boardType && claimsNeedOneOwner(boardType, 3);
  return !!(territoryRules || leaveRing || (realMoves && !landTarget)) || !!claimStacks !== usual;
};

/** Boards for the practice board only: the database, online games and the AI service lack them. */
export const isPracticeOnlyBoard = (boardType: BoardType | undefined): boolean =>
  boardType === 'square10';

/** Games whose board or edges a saved game cannot hold. */
export const isKeptOutOfSaves = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => isPracticeOnlyBoard(boardType) || hasJoinedEdges(rules);

/** Games that stay on this device, against its own computer player. */
export const staysOnDevice = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => isKeptOutOfSaves(boardType, rules) || hasTrialRules(boardType, rules);
