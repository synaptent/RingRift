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
  /** Three or four players: the land target of RR-CANON-R064. Not offered to players yet. */
  landTarget?: boolean | undefined;
  /**
   * Three or four players: a claim only where at most one player has stacks (RR-CANON-R147).
   * Not offered to players yet.
   */
  claimStacks?: boolean | undefined;
  /**
   * Rounds counted by the real moves players made, where placing one ring and losing it on a marker
   * is none (RR-CANON-R174). Not offered to players yet.
   */
  realMoves?: boolean | undefined;
  /**
   * Square8, two players, normal edges: a stack may leave its top or bottom ring instead of a
   * marker, with its own points target. An option, not offered to players yet.
   */
  leaveRing?: boolean | undefined;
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
  square10: { rings: 36, targets: [60, 48, 42] }, // A tested option: isPracticeOnlyBoard
  square19: { rings: 72, targets: [120, 60, 48] },
  hex8: { rings: 24, targets: [60, 36, 30] },
  hexagonal: { rings: 96, targets: [336, 240, 168] },
};

/**
 * Points for three and four players with the land target or the claim rule. They were tested only
 * with both rules together. Boards without tested ones keep theirs.
 */
const LAND_TARGETS: Partial<Record<BoardType, readonly [three: number, four: number]>> = {
  square8: [30, 27],
};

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
  { classic, edges, claim, landTarget, claimStacks, realMoves, leaveRing }: RulesChoice = {}
): RulesOptions {
  const base: RulesOptions =
    numPlayers === 2 ? { swapRuleEnabled: false } : { ...departureRulesForNewGame(numPlayers) };
  if (classic) return base;
  const { rings, targets } = STANDARD[boardType];
  const land = landTarget && numPlayers > 2;
  const oneOwner = claimStacks && numPlayers > 2;
  const [two] = targets;
  const [three, four] = ((land || oneOwner) && LAND_TARGETS[boardType]) || targets.slice(1);
  const target = numPlayers === 2 ? two : numPlayers === 3 ? three : four;
  const joined = edges && canJoinEdges(boardType, numPlayers) ? edges : undefined;
  const leaves = leaveRing && canLeaveRings(boardType, numPlayers, joined);
  return {
    ...base,
    ringsPerPlayer: rings,
    scoring: 'multiplier',
    pointsTarget: joined ? JOINED_TARGET[joined] : leaves ? LEAVE_RING_TARGET : target,
    ...(claim !== 'last-stack' && { territoryClaim: 'keep-a-stack' }),
    ...(land && { landTarget: 'alone' }),
    ...(oneOwner && { claimStacks: 'one-player' }),
    ...(realMoves && { realMoves: 'played' }),
    ...(leaves && { leaveRing: 'either' }),
    ...(joined && { boardEdges: 'joined' }),
    ...(joined === 'corners' && { territoryJoins: 'corners' }),
  };
}

/** Joined edges are known only to the practice board: not to saved games, notation or the AI service. */
export const hasJoinedEdges = (rules: RulesOptions | undefined): boolean =>
  Boolean(rules?.boardEdges || rules?.territoryJoins);

/** Rules not yet in use, from `landTarget` to `leaveRing`. Only the practice board offers them. */
export const hasTrialRules = (rules: RulesOptions | undefined): boolean =>
  Boolean(
    rules?.landTarget ||
    rules?.claimStacks ||
    rules?.territoryRules ||
    rules?.realMoves ||
    rules?.leaveRing
  );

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
): boolean => isKeptOutOfSaves(boardType, rules) || hasTrialRules(rules);
