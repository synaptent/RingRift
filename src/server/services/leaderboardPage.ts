import type { Prisma } from '@prisma/client';

export function rankedPlayers() {
  return { isActive: true, gamesPlayed: { gt: 0 } };
}

/** Keep equal ratings in the same order as the filtered leaderboard's SQL. */
export function leaderboardPage(limit: number, offset: number) {
  return {
    where: rankedPlayers(),
    select: { id: true, username: true, rating: true, gamesPlayed: true, gamesWon: true },
    orderBy: [{ rating: 'desc' }, { id: 'asc' }],
    take: limit,
    skip: offset,
  } satisfies Prisma.UserFindManyArgs;
}

/** Count rows before this player in the global list, independent of page size. */
export function playersAhead(player: { id: string; rating: number; gamesPlayed: number }) {
  const higher = { rating: { gt: player.rating } };
  // Unplayed accounts have no row. Preserve their provisional estimate.
  if (player.gamesPlayed === 0) return { ...rankedPlayers(), ...higher };
  return {
    ...rankedPlayers(),
    OR: [higher, { rating: player.rating, id: { lt: player.id } }],
  };
}
