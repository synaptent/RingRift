/**
 * Final ranking, RR-CANON-R175 to R179. This file is the only place that orders
 * players at the end of a game. Python twin: ai-service/app/rules/final_ranking.py.
 */

/** R175: the player still had a ring somewhere when the game ended. */
export const NEVER_ELIMINATED = Infinity;

export interface RankingScore {
  playerNumber: number;
  territorySpaces: number;
  /** Includes rings in hand that a global stalemate turned into eliminated rings (R173). */
  eliminatedRings: number;
  markersOnBoard: number;
  /** Turn of permanent elimination, NEVER_ELIMINATED, or undefined when it is not known. */
  eliminationTurn: number | undefined;
  /** When the player left the game (higher is later), or undefined if they played to the end. */
  leftAt?: number;
}

export interface FinalRanking {
  /** Place of every seat, 1 = winner. Tied players share a place: 1, 2, 2, 4. */
  ranks: { [playerNumber: number]: number };
  /**
   * Seats that share a place only because the record does not show which of
   * them lost their last ring first. Absent when every place is certain.
   */
  eliminationOrderUnknown?: number[];
  /** Seats that resigned, ran out of time or were removed. Absent when nobody left. */
  left?: number[];
}

/** The first three steps of R177. Positive when `a` ranks above `b`. */
export function compareScores(a: RankingScore, b: RankingScore): number {
  return (
    a.territorySpaces - b.territorySpaces ||
    a.eliminatedRings - b.eliminatedRings ||
    a.markersOnBoard - b.markersOnBoard
  );
}

/** Tied so far, and at least one elimination turn needed to separate them is missing. */
function orderUnknown(a: RankingScore, b: RankingScore): boolean {
  return (
    a.leftAt === undefined &&
    b.leftAt === undefined &&
    compareScores(a, b) === 0 &&
    (a.eliminationTurn === undefined || b.eliminationTurn === undefined) &&
    a.eliminationTurn !== NEVER_ELIMINATED &&
    b.eliminationTurn !== NEVER_ELIMINATED
  );
}

/** R178 compareRankingScore. Positive when `a` ranks above `b`, 0 when they share a place. */
function compareRankingScore(a: RankingScore, b: RankingScore): number {
  // Whoever left is below everyone who played to the end. The first to leave is last.
  if (a.leftAt !== undefined || b.leftAt !== undefined) {
    return (a.leftAt ?? Infinity) > (b.leftAt ?? Infinity) ? 1 : a.leftAt === b.leftAt ? 0 : -1;
  }
  const byScore = compareScores(a, b);
  if (byScore !== 0) return byScore;
  if (a.eliminationTurn === b.eliminationTurn || orderUnknown(a, b)) return 0;
  // An unknown turn is still an elimination, so it is below NEVER_ELIMINATED.
  return (a.eliminationTurn ?? 0) > (b.eliminationTurn ?? 0) ? 1 : -1;
}

/**
 * R178: the winner is first, alone. The others follow in cascade order with
 * standard competition ranking. Seat number never breaks a tie. Without a
 * winner (a position still being played) everyone is placed by the cascade.
 */
export function rankPlayers(
  winner: number | undefined,
  scores: readonly RankingScore[]
): FinalRanking {
  const ranks: FinalRanking['ranks'] = {};
  const others = scores.filter((s) => s.playerNumber !== winner);
  const first = others.length < scores.length ? 2 : 1;
  if (winner !== undefined && first === 2) ranks[winner] = 1;
  for (const score of others) {
    ranks[score.playerNumber] =
      first + others.filter((other) => compareRankingScore(other, score) > 0).length;
  }
  const unknown = others
    .filter((a) => others.some((b) => a !== b && orderUnknown(a, b)))
    .map((s) => s.playerNumber);
  const left = others.filter((s) => s.leftAt !== undefined).map((s) => s.playerNumber);
  return {
    ranks,
    ...(unknown.length > 0 && { eliminationOrderUnknown: unknown }),
    ...(left.length > 0 && { left }),
  };
}
