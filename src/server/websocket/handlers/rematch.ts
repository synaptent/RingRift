import type { Server } from 'socket.io';
import { ZodError } from 'zod';
import type {
  ClientToServerEvents,
  ServerToClientEvents,
  WebSocketErrorCode,
} from '../../../shared/types/websocket';
import { generateGameSeed } from '../../../shared/utils/rng';
import {
  rematchIdForAttempt,
  WebSocketPayloadSchemas,
} from '../../../shared/validation/websocketSchemas';
import type { TransactionClient } from '../../database/connection';
import { hostedTimeControl } from '../../services/hostedTimeControl';
import { getRematchService } from '../../services/RematchService';
import { rematchSetup, seatSelection } from '../../services/rematchSetup';
import { logger } from '../../utils/logger';
import { offerRematch } from '../roomEvents';
import type { AuthenticatedSocket } from '../server';
import { emitError, rejectInvalidPayload } from '../socketErrors';

async function createRematchGame(
  originalGameId: string,
  prisma: TransactionClient
): Promise<string> {
  // Use the same transaction that claims the rematch.
  const originalGame = await prisma.game.findUnique({
    where: { id: originalGameId },
    select: {
      boardType: true,
      maxPlayers: true,
      timeControl: true,
      gameState: true,
      isRated: true,
      allowSpectators: true,
      ...seatSelection,
    },
  });

  if (!originalGame) {
    throw new Error('Original game not found');
  }

  const setup = rematchSetup(originalGame);
  if (!setup) throw new Error('Original rematch lineup is no longer available');
  const newGame = await prisma.game.create({
    data: {
      boardType: originalGame.boardType,
      maxPlayers: originalGame.maxPlayers,
      timeControl: { ...hostedTimeControl(originalGame.timeControl, 'rematch') },
      isRated: originalGame.isRated,
      allowSpectators: originalGame.allowSpectators,
      status: 'waiting',
      ...setup,
      rngSeed: generateGameSeed(),
    },
  });

  return newGame.id;
}

/** Asking for another game with the same players, and answering. */
export function registerRematchHandlers(
  io: Server<ClientToServerEvents, ServerToClientEvents>,
  socket: AuthenticatedSocket
): void {
  socket.on('rematch_request', async (data: unknown) => {
    let requestId: string | undefined;
    const rejectRequest = (code: WebSocketErrorCode, message: string) =>
      emitError(socket, code, message, 'rematch_request', requestId);
    try {
      const { gameId, attemptId } = WebSocketPayloadSchemas.rematch_request.parse(data);

      if (!socket.userId) {
        rejectRequest('ACCESS_DENIED', 'User not authenticated');
        return;
      }

      if (attemptId) requestId = rematchIdForAttempt(socket.userId, attemptId);
      const service = getRematchService();
      const result = await service.createRematchRequest(gameId, socket.userId, attemptId);

      if (!result.success || !result.request) {
        rejectRequest('INVALID_PAYLOAD', result.error || 'Failed to create rematch request');
        return;
      }

      // Broadcast to all players in the game room
      offerRematch(io.to(gameId), result.request);

      logger.info('Rematch request broadcast', {
        requestId: result.request.id,
        gameId,
        requesterId: socket.userId,
      });
    } catch (error) {
      if (!requestId && error instanceof ZodError) {
        rejectInvalidPayload(socket, 'rematch_request', error);
        return;
      }

      logger.error('Error handling rematch_request', {
        socketId: socket.id,
        userId: socket.userId,
        error: error instanceof Error ? error.message : String(error),
      });
      rejectRequest('INTERNAL_ERROR', 'Failed to process rematch request');
    }
  });

  socket.on('rematch_respond', async (data: unknown) => {
    let requestId: string | undefined;
    const rejectVote = (code: WebSocketErrorCode, message: string) =>
      emitError(socket, code, message, 'rematch_respond', requestId);
    try {
      const payload = WebSocketPayloadSchemas.rematch_respond.parse(data);
      requestId = payload.requestId;

      if (!socket.userId) {
        rejectVote('ACCESS_DENIED', 'User not authenticated');
        return;
      }

      const rematchService = getRematchService();

      if (payload.accept) {
        // The last required reply creates the new game.
        const result = await rematchService.acceptRematch(
          payload.requestId,
          socket.userId,
          createRematchGame
        );

        if (!result.success || !result.request) {
          rejectVote('INVALID_PAYLOAD', result.error || 'Failed to accept rematch');
          return;
        }

        if (!result.newGameId) return offerRematch(socket, result.request); // Confirm this vote only.
        io.to(result.request.gameId).emit('rematch_response', {
          requestId: payload.requestId,
          gameId: result.request.gameId,
          status: 'accepted' as const,
          newGameId: result.newGameId,
        });

        logger.info('Rematch accepted', {
          requestId: payload.requestId,
          accepterId: socket.userId,
          newGameId: result.newGameId,
        });
      } else {
        // Decline rematch
        const result = await rematchService.declineRematch(payload.requestId, socket.userId);

        if (!result.success || !result.request) {
          rejectVote('INVALID_PAYLOAD', result.error || 'Failed to decline rematch');
          return;
        }

        // Broadcast decline to all players
        io.to(result.request.gameId).emit('rematch_response', {
          requestId: payload.requestId,
          gameId: result.request.gameId,
          status: 'declined' as const,
        });

        logger.info('Rematch declined', {
          requestId: payload.requestId,
          declinerId: socket.userId,
        });
      }
    } catch (error) {
      if (requestId === undefined && error instanceof ZodError) {
        rejectInvalidPayload(socket, 'rematch_respond', error);
        return;
      }

      logger.error('Error handling rematch_respond', {
        socketId: socket.id,
        userId: socket.userId,
        error: error instanceof Error ? error.message : String(error),
      });
      rejectVote('INTERNAL_ERROR', 'Failed to process rematch response');
    }
  });
}
