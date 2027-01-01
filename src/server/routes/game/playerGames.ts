import type { Prisma, PrismaClient } from '@prisma/client';
import type { GameListingQueryInput } from '../../../shared/validation/schemas';

/** A player's own games. The two routes project different details from the same page. */
export async function playerGamePage(
  db: PrismaClient,
  userId: string,
  { boardType, maxPlayers, status, limit, offset }: GameListingQueryInput
) {
  const where: Prisma.GameWhereInput = {
    OR: [
      { player1Id: userId },
      { player2Id: userId },
      { player3Id: userId },
      { player4Id: userId },
    ],
  };
  if (boardType) where.boardType = boardType;
  if (maxPlayers) where.maxPlayers = maxPlayers;
  if (status) where.status = status === 'completed' ? { in: ['completed', 'finished'] } : status;

  // A game can start or finish between the page and its count. PostgreSQL's
  // default isolation gives each statement its own snapshot, even in a transaction.
  return db.$transaction(
    async (tx) => {
      const rows = await tx.game.findMany({
        where,
        orderBy: [{ createdAt: 'desc' }, { id: 'desc' }],
        take: limit,
        skip: offset,
      });
      const total = await tx.game.count({ where });

      // Read all four seats together. Prisma's four separate relation lookups
      // otherwise start concurrent queries on the same transaction connection.
      const ids = new Set<string>();
      for (const row of rows) {
        for (const id of [row.player1Id, row.player2Id, row.player3Id, row.player4Id]) {
          if (id !== null) ids.add(id);
        }
      }
      const players = ids.size
        ? await tx.user.findMany({
            where: { id: { in: [...ids] } },
            select: { id: true, username: true, rating: true },
          })
        : [];
      const byId = new Map(players.map((player) => [player.id, player]));
      const seat = (id: string | null) => (id === null ? null : (byId.get(id) ?? null));
      const games = rows.map((game) => ({
        ...game,
        player1: seat(game.player1Id),
        player2: seat(game.player2Id),
        player3: seat(game.player3Id),
        player4: seat(game.player4Id),
      }));
      return { games, pagination: { total, limit, offset, hasMore: offset + limit < total } };
    },
    { isolationLevel: 'RepeatableRead' }
  );
}
