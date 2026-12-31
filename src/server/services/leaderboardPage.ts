import type { Prisma, PrismaClient, User } from '@prisma/client';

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

export type LeaderboardPlayer = Pick<
  User,
  'id' | 'username' | 'rating' | 'gamesPlayed' | 'gamesWon'
>;

/** Round integer counters to hundredths of a percent. Scaling first keeps
 * exact half steps (such as 57 wins in 800 games) from rounding down. */
export function winRatePercent({ gamesWon, gamesPlayed }: Pick<User, 'gamesWon' | 'gamesPlayed'>) {
  if (gamesPlayed <= 0) return 0;
  const wins = Math.min(gamesPlayed, Math.max(0, gamesWon));
  return Math.round((wins * 10000) / gamesPlayed) / 100;
}

export function leaderboardEntry(player: LeaderboardPlayer, rank: number) {
  const { id, username, rating, gamesPlayed, gamesWon } = player;
  return { id, username, rating, gamesPlayed, gamesWon, winRate: winRatePercent(player), rank };
}

/** Match the filtered query's single snapshot even if a new player qualifies mid-page. */
export async function globalLeaderboard(db: PrismaClient, limit: number, offset: number) {
  const page = leaderboardPage(limit, offset);
  const [rows, total] = await db.$transaction(
    [db.user.findMany(page), db.user.count({ where: page.where })],
    { isolationLevel: 'RepeatableRead' }
  );
  return { users: rows.map((row, index) => leaderboardEntry(row, offset + index + 1)), total };
}
