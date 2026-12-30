import type { GameResult, GameState } from '../../shared/types/game';
import { readFinalScore } from '../../shared/engine/finalScore';

// RematchService requires a different seated account to accept. AI seats
// have game IDs but no account. Eliminated and disconnected humans still count.
export function roomSupportsRematch(board: GameState): boolean {
  if (board.gameStatus === 'abandoned' || !board.players?.length) return false;
  const humans = board.players.filter((player) => player.type === 'human' && player.id);
  return new Set(humans.map((player) => player.id)).size >= 2;
}

// A room can announce the outcome before sending its final board and scores.
// The retained board may predate the winning move, so never score it locally.
export function hasFinalScore(result: GameResult, seats?: number): boolean {
  const scores = result.finalScore;
  if (seats !== undefined) {
    try {
      return readFinalScore(scores, seats) !== undefined;
    } catch {
      // A partial room score must not hide the result or turn missing seats into zeros.
      return false;
    }
  }
  // Local and historical view models can carry sparse counter maps.
  return [scores?.ringsEliminated, scores?.territorySpaces, scores?.ringsRemaining].every(
    (row) =>
      row != null &&
      typeof row === 'object' &&
      !Array.isArray(row) &&
      Object.values(row).every((value) => Number.isSafeInteger(value) && value >= 0)
  );
}

// Places are optional and can arrive independently of the scores. Keep a
// bad ranking out of the table, result explanation and dismissal key together.
export function readFinalPlaces(
  result: Pick<GameResult, 'finalRanking' | 'winner'>,
  seats?: number
) {
  const ranking = result.finalRanking;
  if (!ranking) return;
  const { ranks, left = [], eliminationOrderUnknown = [] } = ranking;
  if (!ranks || typeof ranks !== 'object' || Array.isArray(ranks)) return;
  const count = Object.keys(ranks).length;
  if (count < 3 || count > 4 || (seats !== undefined && seats !== count)) return;

  // R178 allows 1,2,2,4. Only the announced winner can be first.
  const numbers = Array.from({ length: count }, (_, i) => i + 1);
  const places = numbers.map((seat) => ranks[seat]);
  if (!places.every(Number.isInteger)) return;
  for (const seat of numbers) {
    const place = ranks[seat];
    if ((place === 1) !== (seat === result.winner)) return;
    if (place !== 1 + places.filter((other) => other < place).length) return;
  }

  for (const group of [left, eliminationOrderUnknown]) {
    if (
      !Array.isArray(group) ||
      new Set(group).size !== group.length ||
      !group.every((seat) => numbers.includes(seat))
    )
      return;
  }
  // R177 puts every departure behind everyone who stayed.
  const stayed = numbers.filter((seat) => !left.includes(seat));
  if (!stayed.length || left.some((seat) => stayed.some((other) => ranks[other] >= ranks[seat])))
    return;
  for (const seat of eliminationOrderUnknown) {
    if (
      left.includes(seat) ||
      !eliminationOrderUnknown.some((other) => other !== seat && ranks[other] === ranks[seat])
    )
      return;
  }
  return ranking;
}

export function roomResult(
  previous: GameResult | null,
  next: GameResult,
  seats?: number
): GameResult {
  // A repeat announcement can carry the missing board but omit its scores.
  // Never transfer a score to a different outcome or combine partial rows.
  if (!previous || previous.reason !== next.reason || previous.winner !== next.winner) return next;
  // Before the first board, a corrected score can itself reveal the seat count.
  const complete = (result: GameResult) =>
    hasFinalScore(result, seats ?? Object.keys(result.finalScore?.ringsEliminated ?? {}).length);
  if (complete(previous) && !complete(next)) {
    return { ...previous, ...next, finalScore: previous.finalScore };
  }
  return next;
}
