import type { Response } from 'express';
import { GameStatus } from '@prisma/client';
import { getDatabaseClient } from '../../database/connection';
import { getAuthUserId, type AuthenticatedRequest } from '../../middleware/auth';
import { createError } from '../../middleware/errorHandler';
import { readGameSnapshot } from '../../services/replayMetadata';
import { withDisplayNames } from '../../utils/deletedUsers';
import { httpLogger, logger } from '../../utils/logger';
import type { GameRouteContext } from './routeContext';
import { refreshSeatsBestEffort } from './seatRefresh';

type JoinKey = { id: string } | { inviteCode: string };

/** Public and invite joins compete for the same human seats. */
export async function joinGame(
  req: AuthenticatedRequest,
  res: Response,
  context: GameRouteContext,
  where: JoinKey
): Promise<void> {
  const userId = getAuthUserId(req);
  const prisma = getDatabaseClient();
  if (!prisma) throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
  const game = await prisma.game.findUnique({ where });
  const invited = 'inviteCode' in where;
  if (!game) {
    throw createError(
      invited ? 'Game not found for this invite code' : 'Game not found',
      404,
      'GAME_NOT_FOUND'
    );
  }
  if (!invited && !game.allowSpectators) {
    throw createError('Use the invitation link to join this private game', 403, 'INVITE_REQUIRED');
  }
  if (game.status !== GameStatus.waiting) {
    throw createError('Game is not accepting players', 400, 'GAME_NOT_JOINABLE');
  }

  const slots = ['player1Id', 'player2Id', 'player3Id', 'player4Id'] as const;
  const seated = slots.map((slot) => game[slot]).filter((id): id is string => !!id);
  if (seated.includes(userId)) {
    if (!invited) throw createError('Already joined this game', 400, 'ALREADY_JOINED');
    res.json({ success: true, data: { game: { id: game.id } }, message: 'Already in this game' });
    return;
  }

  // AI seats are built by GameSession and have no player column in Prisma.
  let snapshot: Record<string, unknown>;
  try {
    snapshot = readGameSnapshot(game.gameState);
  } catch (error) {
    logger.warn('Refusing join for waiting game with unreadable gameState', {
      gameId: game.id,
      userId,
      error: error instanceof Error ? error.message : String(error),
    });
    throw createError('Game state is unavailable and cannot be joined', 409, 'GAME_NOT_JOINABLE');
  }
  const ai = snapshot.aiOpponents as { count?: number } | undefined;
  const rawReserved = ai?.count;
  const reserved =
    typeof rawReserved === 'number' && Number.isFinite(rawReserved)
      ? Math.max(0, Math.min(Math.floor(rawReserved), game.maxPlayers))
      : 0;
  const playerSlot = slots.slice(1, game.maxPlayers).find((slot) => !game[slot]);
  if (!playerSlot || seated.length + reserved >= game.maxPlayers) {
    throw createError('Game is full', 400, 'GAME_FULL');
  }

  // Compare the seat snapshot in the write itself. Another join, departure or
  // start makes this request stale, even if a different slot is still free.
  const profile = { select: { id: true, username: true, rating: true } } as const;
  const updatedGame = await prisma.game
    .update({
      where: {
        ...where,
        id: game.id,
        status: GameStatus.waiting,
        allowSpectators: game.allowSpectators,
        player1Id: game.player1Id,
        player2Id: game.player2Id,
        player3Id: game.player3Id,
        player4Id: game.player4Id,
      },
      data: { [playerSlot]: userId, updatedAt: new Date() },
      include: { player1: profile, player2: profile, player3: profile, player4: profile },
    })
    .catch((error: unknown) => {
      if (error && typeof error === 'object' && 'code' in error && error.code === 'P2025') {
        throw createError(
          'The seats changed. Refresh the game and try again.',
          409,
          'GAME_SEATS_CHANGED'
        );
      }
      throw error;
    });

  const server = context.getWebSocketServer();
  const gameId = game.id;
  if (server) {
    const playerCount = seated.length + 1 + reserved;
    if (updatedGame.allowSpectators) {
      try {
        server.broadcastLobbyEvent('lobby:game_joined', { gameId, playerCount });
      } catch (error) {
        logger.warn('Lobby game_joined broadcast failed after committed join', {
          gameId,
          userId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
    // Only the live session may start play, including private games. The seat
    // is already committed: a 500 here made clients retry into ALREADY_JOINED.
    const status = await refreshSeatsBestEffort(
      () => server.refreshSeatsAfterJoin(gameId),
      'Seat refresh failed after a committed join',
      gameId,
      userId
    );
    if (!updatedGame.allowSpectators && status !== 'active') {
      try {
        server.notifyLobbyPlayers([...seated, userId]);
      } catch (error) {
        logger.warn('Lobby player notification failed after committed join', {
          gameId,
          userId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
    if (status === 'active' && updatedGame.allowSpectators) {
      try {
        server.broadcastLobbyEvent('lobby:game_started', {
          gameId,
          status,
          startedAt: new Date(),
          playerCount,
        });
      } catch (error) {
        logger.warn('Lobby game_started broadcast failed after committed join', {
          gameId,
          userId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
  }
  httpLogger.info(req, 'Player joined game', { gameId, userId, playerSlot, invited });
  res.json({
    success: true,
    data: { game: withDisplayNames(updatedGame) },
    message: 'Joined game successfully',
  });
}
