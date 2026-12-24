import type { Game } from '@prisma/client';
import type { GameResult, GameState } from '../../shared/types/game';

export const ratingSeats = {
  isRated: true,
  maxPlayers: true,
  player1Id: true,
  player2Id: true,
  player3Id: true,
  player4Id: true,
} as const;

type RatingSeats = Pick<Game, keyof typeof ratingSeats>;

/** Only complete human rosters. Seat order in a terminal state may have changed via swap. */
export function ratedParticipants(
  game: RatingSeats,
  winnerId: string | null,
  snapshot: Record<string, unknown>,
  result?: Pick<GameResult, 'reason' | 'winner'>,
  finalState?: GameState
): string[] | undefined {
  if (!game.isRated || snapshot.isRated === false || finalState?.isRated === false) return;
  const ai = snapshot.aiOpponents as { count?: number } | undefined;
  if (ai && ai.count !== 0) return;
  if (Array.isArray(snapshot._localOpponents) && snapshot._localOpponents.length > 0) return;
  const ids = [game.player1Id, game.player2Id, game.player3Id, game.player4Id].filter(
    (id): id is string => !!id
  );
  if (ids.length < 2 || ids.length !== game.maxPlayers || new Set(ids).size !== ids.length) return;
  if (
    finalState &&
    (finalState.players.length !== ids.length ||
      !ids.every((id) => finalState.players.some((p) => p.id === id && p.type === 'human')))
  )
    return;
  if (winnerId === null) {
    // A missing timeout winner and all players disconnecting are not draws.
    if (result?.reason !== 'draw' || result.winner != null) return;
  } else {
    if (!ids.includes(winnerId)) return;
    if (result && result.reason === 'draw') return;
    if (
      result &&
      (!Number.isInteger(result.winner) ||
        !result.winner ||
        result.winner < 1 ||
        result.winner > ids.length)
    )
      return;
    if (
      finalState &&
      result &&
      finalState.players.find((p) => p.playerNumber === result.winner)?.id !== winnerId
    )
      return;
  }
  return ids;
}

/**
 * Final places by user id for a 3 or 4 player game (RR-CANON-R178), read from
 * the saved result. `ids` are in seat order: only a two-player game can swap
 * seats. Undefined when the result carries no places, which is the case for
 * timeouts, resignations and games that ended before places were recorded.
 * Null when the places do not fit the roster or the winner.
 */
export function seatPlaces(
  ids: readonly string[],
  winnerId: string | null,
  result: Pick<GameResult, 'finalRanking'> | undefined
): Map<string, number> | null | undefined {
  const ranks = result?.finalRanking?.ranks;
  if (!ranks || ids.length < 3) return undefined;
  const places = new Map(ids.map((id, i) => [id, ranks[i + 1]]));
  const valid = [...places].every(
    ([id, place]) =>
      Number.isInteger(place) &&
      place >= 1 &&
      place <= ids.length &&
      (place === 1) === (id === winnerId)
  );
  return valid ? places : null;
}
