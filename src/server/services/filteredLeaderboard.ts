import { Prisma, type PrismaClient } from '@prisma/client';
import type { LeaderboardQueryInput } from '../../shared/validation/schemas';

type Player = {
  id: string;
  username: string;
  rating: number;
  gamesPlayed: number;
  gamesWon: number;
};

type PageRow = { total: number } & (Player | { id: null });

/** Count a player's appearances in rated seats and rank by overall rating.
 * The count and page share one snapshot, including offsets beyond the last player.
 */
export async function filteredLeaderboard(
  db: Pick<PrismaClient, '$queryRaw'>,
  { boardType, limit, offset }: Pick<LeaderboardQueryInput, 'boardType' | 'limit' | 'offset'>,
  since?: Date
) {
  const safeOffset = Number.isFinite(offset) && offset > 0 ? Math.floor(offset) : 0;
  const safeLimit = Number.isFinite(limit) && limit > 0 ? Math.floor(limit) : 1;
  const board =
    boardType && boardType !== 'all'
      ? Prisma.sql`AND g."boardType" = ${boardType}::"BoardType"`
      : Prisma.empty;
  const period =
    since instanceof Date && !Number.isNaN(since.getTime())
      ? Prisma.sql`AND g."endedAt" >= ${since}`
      : Prisma.empty;
  const rows = await db.$queryRaw<PageRow[]>(Prisma.sql`
    WITH stats AS (
      SELECT seat.id, count(*)::int AS "gamesPlayed",
             (count(*) FILTER (WHERE g."winnerId" = seat.id))::int AS "gamesWon"
      FROM games g
      CROSS JOIN LATERAL (VALUES (g."player1Id"), (g."player2Id"),
                                 (g."player3Id"), (g."player4Id")) AS seat(id)
      WHERE g."isRated" AND g.status IN ('completed', 'finished')
        AND seat.id IS NOT NULL AND seat.id <> ''
        ${board} ${period}
      GROUP BY seat.id
    ), ranked AS (
      SELECT u.id, u.username, u.rating, s."gamesPlayed", s."gamesWon"
      FROM stats s JOIN users u ON u.id = s.id
      WHERE u."isActive"
    ), page AS (
      SELECT * FROM ranked ORDER BY rating DESC, id ASC LIMIT ${safeLimit} OFFSET ${safeOffset}
    )
    SELECT page.*, counts.total
    FROM (SELECT count(*)::int AS total FROM ranked) counts
    LEFT JOIN page ON true
    ORDER BY page.rating DESC, page.id ASC
  `);

  // A count-only row carries the total for an empty page.
  const users = rows
    .filter((row): row is Player & { total: number } => row.id !== null)
    .map(({ id, username, rating, gamesPlayed, gamesWon }, index) => ({
      id,
      username,
      rating,
      gamesPlayed,
      gamesWon,
      winRate:
        gamesPlayed > 0
          ? Math.min(100, Math.max(0, Math.round((gamesWon / gamesPlayed) * 10000) / 100))
          : 0,
      rank: safeOffset + index + 1,
    }));
  const rawTotal = rows[0]?.total ?? 0;
  const parsedTotal = Number(rawTotal);
  return { users, total: Number.isFinite(parsedTotal) && parsedTotal >= 0 ? parsedTotal : 0 };
}
