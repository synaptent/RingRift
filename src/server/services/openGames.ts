import type { Game, Prisma, PrismaClient } from '@prisma/client';

type Db = PrismaClient | Prisma.TransactionClient;
type Seats = Pick<Game, 'player1Id' | 'player2Id' | 'player3Id' | 'player4Id'>;

const seatedIn = (userId: string) => [
  { player1Id: userId },
  { player2Id: userId },
  { player3Id: userId },
  { player4Id: userId },
];

/**
 * Take a player out of a game that is still waiting for players. The first remaining
 * player hosts it. Without players it is closed.
 *
 * @returns The remaining players, or undefined if the seats changed in the meantime
 */
export async function giveUpWaitingSeat(
  db: Db,
  { id, player1Id, player2Id, player3Id, player4Id }: Seats & { id: string },
  userId: string
): Promise<string[] | undefined> {
  const remaining = [player1Id, player2Id, player3Id, player4Id].filter(
    (seat): seat is string => !!seat && seat !== userId
  );
  try {
    // Close gaps only before play begins. A leaving host must not strand
    // the lobby with an empty first seat or move a bot into a human seat.
    await db.game.update({
      where: { id, status: 'waiting', player1Id, player2Id, player3Id, player4Id },
      data: {
        player1Id: remaining[0] ?? null,
        player2Id: remaining[1] ?? null,
        player3Id: remaining[2] ?? null,
        player4Id: null,
        updatedAt: new Date(),
        ...(remaining.length === 0 && { status: 'abandoned', endedAt: new Date() }),
      },
    });
  } catch (error: unknown) {
    if (error && typeof error === 'object' && 'code' in error && error.code === 'P2025') {
      return undefined;
    }
    throw error;
  }
  return remaining;
}

/** Give up every seat of a deleted account in games that are still waiting for players. */
export async function leaveWaitingGames(
  db: Db,
  userId: string
): Promise<{ game: Game; remaining: string[] }[]> {
  const left: { game: Game; remaining: string[] }[] = [];
  // Someone may be joining at this moment. Then look at the new seats.
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const games = await db.game.findMany({ where: { status: 'waiting', OR: seatedIn(userId) } });
    if (games.length === 0) break;
    for (const game of games) {
      const remaining = await giveUpWaitingSeat(db, game, userId);
      if (remaining) left.push({ game, remaining });
    }
  }
  return left;
}

/**
 * Close the started games of a deleted account that nobody else plays in: nobody can
 * finish them. They end without a winner. A game with another person goes on.
 *
 * Computer players have no seat in the database. A seat whose account was deleted too
 * does not count.
 */
export async function closeGamesWithoutPeople(
  db: Db,
  userId: string
): Promise<{ id: string; allowSpectators: boolean }[]> {
  const person = { select: { deletedAt: true } };
  const status: Prisma.EnumGameStatusFilter = { in: ['active', 'paused'] };
  const games = await db.game.findMany({
    where: { status, OR: seatedIn(userId) },
    select: {
      id: true,
      allowSpectators: true,
      player1: person,
      player2: person,
      player3: person,
      player4: person,
    },
  });
  const closed: { id: string; allowSpectators: boolean }[] = [];
  for (const { id, allowSpectators, player1, player2, player3, player4 } of games) {
    if ([player1, player2, player3, player4].some((p) => p && !p.deletedAt)) continue;
    // Only if it has not ended in the meantime. Nobody can join a started game.
    const { count } = await db.game.updateMany({
      where: { id, status },
      data: { status: 'abandoned', endedAt: new Date() },
    });
    if (count) closed.push({ id, allowSpectators });
  }
  return closed;
}
