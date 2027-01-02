import type { Request } from 'express';
import type { PrismaClient } from '@prisma/client';
import type { TransactionClient } from '../../database/connection';
import { createError } from '../../middleware/errorHandler';
import { closeGamesWithoutPeople, leaveWaitingGames } from '../../services/openGames';
import { deletedAccountData, rememberDeletedUser } from '../../utils/deletedUsers';
import { httpLogger } from '../../utils/logger';
import type { WebSocketServer } from '../../websocket/server';
import { announceWaitingLeave } from '../game/announceWaitingLeave';
import { refreshSeatsBestEffort } from '../game/seatRefresh';

/** Anonymize an account, end its sessions and settle its open games. */
export async function deleteAccount(
  req: Request,
  prisma: PrismaClient,
  wsServer: WebSocketServer | null,
  userId: string
): Promise<void> {
  await prisma.$transaction(async (tx: TransactionClient) => {
    const user = await tx.user.findUnique({
      where: { id: userId },
    });

    if (!user) {
      throw createError('User not found', 404, 'USER_NOT_FOUND');
    }

    if (user.deletedAt) {
      // Already soft-deleted; idempotent behaviour
      return;
    }

    // Soft-delete and anonymize the user record.
    // Game history is preserved: Game.player1Id/player2Id/etc. still reference this user,
    // but queries that JOIN to User will receive the anonymized username.
    // This ensures opponents can still see their game history while protecting
    // the deleted user's PII. The Move table retains playerId references but
    // moves contain no PII (just game positions and actions).
    await tx.user.update({
      where: { id: userId },
      data: { ...deletedAccountData(userId), deletedAt: new Date() },
    });

    // Best-effort cleanup of any persisted refresh tokens for this user.
    await tx.refreshToken.deleteMany({ where: { userId } });
  });

  // Before the sockets close, because that sends the player's name to the opponents.
  rememberDeletedUser(userId);

  // Terminate any active WebSocket connections for the deleted user.
  // This is done outside the transaction to ensure the DB changes are committed
  // before we disconnect the user's sessions. The tokenVersion increment within
  // the transaction ensures that even if this call fails, the user cannot
  // establish new connections.
  if (wsServer) {
    try {
      const terminatedCount = wsServer.terminateUserSessions(userId, 'Account deleted');
      httpLogger.info(req, 'WebSocket sessions terminated for deleted user', {
        event: 'user_delete_ws_termination',
        userId,
        terminatedCount,
      });
    } catch (wsError) {
      httpLogger.warn(req, 'Failed to terminate WebSocket sessions for deleted user', {
        event: 'user_delete_ws_termination_failed',
        userId,
        error: wsError instanceof Error ? wsError.message : String(wsError),
      });
    }
  }

  // The account is gone already, so a failure here must not look like a failed
  // deletion. The clean-up that removes the rest of the account tries again.
  try {
    for (const { game, remaining } of await leaveWaitingGames(prisma, userId)) {
      void announceWaitingLeave(wsServer, game, userId, remaining);
    }
    for (const { id, allowSpectators } of await closeGamesWithoutPeople(prisma, userId)) {
      // Not awaited: a computer player's turn can hold the game for a while.
      void refreshSeatsBestEffort(
        async () => wsServer?.refreshSeatsAfterLeave(id, userId, true),
        'Could not end the live session of a closed game',
        id,
        userId
      );
      if (allowSpectators) {
        wsServer?.broadcastLobbyEvent('lobby:game_cancelled', { gameId: id });
      }
    }
  } catch (error) {
    httpLogger.error(req, 'Failed to leave or close the games of a deleted account', {
      userId,
      error: error instanceof Error ? error.message : String(error),
    });
  }
}
