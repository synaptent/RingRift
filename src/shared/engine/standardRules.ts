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
   * on a marker is none (RR-CANON-R174). Every new game has it, except the starter rules and joined
   * sides and corners.
   */
  realMoves?: boolean | undefined;
  /**
   * A stack may leave its top or bottom ring instead of a marker, with its own points target. The
   * boards in `LEAVE_RING` have it, except with sudden death. `false` there gives the starter rules:
   * stacks leave only markers.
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
 * (RR-CANON-R064, R147, R174): STANDARD_RULES.md.
 */
const STANDARD: Record<BoardType, Record<2 | 3 | 4, Numbers>> = {
  square8: { 2: [24, 48], 3: [24, 30], 4: [24, 27] },
  square10: { 2: [36, 66], 3: [36, 48, 38], 4: [36, 39, 31] }, // A tested option: isPracticeOnlyBoard
  square19: { 2: [72, 192], 3: [72, 144, 136], 4: [72, 108, 109] },
  hex8: { 2: [24, 60], 3: [15, 30, 23], 4: [15, 30, 19] },
  hexagonal: { 2: [120, 720], 3: [96, 360, 149], 4: [96, 240, 141] },
};

/** Boards on which three and four players have the claim rule R147. Hexagonal tested best without it. */
export const claimsNeedOneOwner = (boardType: BoardType, numPlayers: number): boolean =>
  numPlayers > 2 && boardType !== 'hexagonal';

const JOINED_TARGET = { sides: 40, corners: 60 } as const;

/**
 * Two players: where a stack may leave a ring, when, and the points that then win. Leaving rings
 * makes more stacks, so points come faster. Boards that are not here have no tested target yet.
 * On joined sides and corners no target passed the tests.
 */
const LEAVE_RING: Partial<
  Record<BoardType | 'sides', { when: NonNullable<RulesOptions['leaveRing']>; points: number }>
> = {
  square8: { when: 'either', points: 72 },
  sides: { when: 'either', points: 54 },
  hex8: { when: 'jumps', points: 96 },
};

/** Joined edges exist for two players on the small square board. */
export const canJoinEdges = (boardType: BoardType, numPlayers: number): boolean =>
  boardType === 'square8' && numPlayers === 2;

const leaveRingOf = (boardType: BoardType, numPlayers: number, edges?: string) =>
  numPlayers !== 2 || edges === 'corners'
    ? undefined
    : LEAVE_RING[edges === 'sides' ? 'sides' : boardType];

/** A stack may leave a ring only where that was tested. New games there have it. */
export const canLeaveRings = (boardType: BoardType, numPlayers: number, edges?: string): boolean =>
  !!leaveRingOf(boardType, numPlayers, edges);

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
  const ring = leaveRingOf(boardType, numPlayers, joined);
  // With a ring left behind, sudden death ended too many test games within 15 turns.
  const leaves = (leaveRing ?? claim !== 'last-stack') ? ring : undefined;
  // The starter rules and sudden death are those of 28 December 2026.
  const earlier = joined === 'corners' || (!joined && !!ring && !leaves);
  return {
    ...base,
    ringsPerPlayer: rings,
    scoring: 'multiplier',
    pointsTarget: leaves?.points ?? (joined ? JOINED_TARGET[joined] : points),
    ...(claim !== 'last-stack' && { territoryClaim: 'keep-a-stack' }),
    ...(several && { landTarget: 'alone' }),
    ...(spaces && { landSpaces: spaces }),
    ...(several && oneOwner && { claimStacks: 'one-player' }),
    ...((several || (realMoves ?? !earlier)) && { realMoves: 'played' }),
    ...(leaves && { leaveRing: leaves.when, leftRings: 'safe' }),
    ...(joined && { boardEdges: 'joined' }),
    ...(joined === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);

/**
 * Rules that only the practice board offers: with two players another mix than the board's standard or
 * starter rules, and for three or four another claim rule than the board's own.
 */
export const hasTrialRules = (
  boardType: BoardType | undefined,
  rules: RulesOptions | undefined
): boolean => {
  if (!rules) return false;
  const { landTarget, claimStacks, territoryRules, realMoves, leaveRing, leftRings } = rules;
  if (territoryRules) return true;
  // Only games of three or four have the land target.
  if (landTarget) return !!claimStacks !== (!!boardType && claimsNeedOneOwner(boardType, 3));
  if (claimStacks) return true;
  const ring = boardType && leaveRingOf(boardType, 2);
  // Without any of these, a game has the starter rules or the earlier ones, which every host knows.
  if (!leaveRing) return !!realMoves && !!ring;
  return (
    !ring ||
    leaveRing !== ring.when ||
    leftRings !== 'safe' ||
    !realMoves ||
    rules.territoryClaim !== 'keep-a-stack'
  );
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
