import { Prisma, type PrismaClient } from '@prisma/client';
import { createError } from '../../middleware/errorHandler';
import { verifyHostedHistory, HostedHistoryConflict } from '../../services/hostedHistory';
import { readGameSnapshot, replayMetadata, replayOpponents } from '../../services/replayMetadata';
import { DELETED_USER_DISPLAY_NAME, getDisplayUsername } from '../../utils/deletedUsers';
import { assertUserCanViewGame } from './accessControl';

/** All moves of a game for the replay, with names, if this user may see the game. */
export async function gameHistory(prisma: PrismaClient, gameId: string, userId: string) {
  // First check game exists and user has access
  const game = await prisma.game.findUnique({
    where: { id: gameId },
    select: {
      id: true,
      player1Id: true,
      player2Id: true,
      player3Id: true,
      player4Id: true,
      winnerId: true,
      allowSpectators: true,
      status: true,
      finalState: true,
      gameState: true,
      rngSeed: true,
      maxPlayers: true,
      finalScore: true,
      outcome: true,
    },
  });

  if (!game) {
    throw createError('Game not found', 404, 'GAME_NOT_FOUND');
  }

  // Enforce game-level authorization
  assertUserCanViewGame(userId, game);

  // Get move history using the persistence service
  const moves = await prisma.move.findMany({
    where: { gameId },
    orderBy: { moveNumber: 'asc' },
    include: {
      player: { select: { id: true, username: true } },
    },
  });

  const historyConflict = () =>
    createError(
      'Game history is inconsistent. Reload the game to try again.',
      409,
      'HISTORY_CONFLICT'
    );
  try {
    await verifyHostedHistory(game, moves);
  } catch (error) {
    if (error instanceof HostedHistoryConflict) throw historyConflict();
    throw error;
  }

  // An import can store the uploader's account on moves by several seats.
  // Keep the original id, but avoid crediting that account for someone else's turn.
  const seats = [game.player1Id, game.player2Id, game.player3Id, game.player4Id].slice(
    0,
    game.maxPlayers
  );
  let swapped = false;
  const formattedMoves = moves.map((move) => {
    // Older saves can contain JSON text. Use the same object shape for
    // replay and the badge, after verifying the original rows.
    let moveData: Record<string, unknown>;
    try {
      moveData = readGameSnapshot(move.moveData);
    } catch {
      throw historyConflict();
    }

    const seat = moveData.player;
    let playerName = getDisplayUsername(move.player?.username);
    if (
      playerName !== DELETED_USER_DISPLAY_NAME &&
      typeof seat === 'number' &&
      Number.isInteger(seat) &&
      seat >= 1 &&
      seat <= seats.length &&
      move.playerId &&
      seats.includes(move.playerId) &&
      seats[swapped ? 2 - seat : seat - 1] !== move.playerId
    ) {
      playerName = `Player ${seat}`;
    }
    // The swap itself belongs to the original seat. Only subsequent moves change sides.
    if (game.maxPlayers === 2 && moveData.type === 'swap_sides') swapped = true;

    const rawAutoResolved = moveData.decisionAutoResolved as Prisma.JsonObject | undefined;

    // Project any persisted decisionAutoResolved metadata into a compact
    // autoResolved badge payload for the history API. This intentionally
    // mirrors a subset of DecisionAutoResolvedMeta so that the client can
    // render lightweight badges without depending on WebSocket types.
    const autoResolved = rawAutoResolved
      ? {
          reason: rawAutoResolved.reason as 'timeout' | 'disconnected' | 'fallback',
          choiceKind: rawAutoResolved.choiceKind as string | undefined,
          choiceType: rawAutoResolved.choiceType as string | undefined,
        }
      : undefined;

    return {
      moveNumber: move.moveNumber,
      playerId: move.playerId,
      playerName,
      moveType: move.moveType,
      moveData,
      timestamp: move.timestamp.toISOString(),
      ...(autoResolved && { autoResolved }),
    };
  });

  const aiPlayers = replayOpponents(game, moves.length);
  return {
    gameId,
    moves: formattedMoves,
    totalMoves: moves.length,
    ...replayMetadata(game),
    ...(aiPlayers.length > 0 && { aiPlayers }),
  };
}
