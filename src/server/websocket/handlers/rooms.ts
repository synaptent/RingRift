import { ZodError } from 'zod';
import { WebSocketPayloadSchemas } from '../../../shared/validation/websocketSchemas';
import { logger } from '../../utils/logger';
import { LOBBY_ROOM, personalLobbyRoom } from '../personalLobby';
import type { AuthenticatedSocket } from '../server';
import { emitError, rejectInvalidPayload } from '../socketErrors';

interface Rooms {
  join(gameId: string, rematchRequestId?: string): Promise<void>;
  leave(gameId: string): Promise<void>;
}

/** Entering and leaving a game's room and the lobby. */
export function registerRoomHandlers(socket: AuthenticatedSocket, rooms: Rooms): void {
  socket.on('join_game', async (data: unknown) => {
    try {
      const { gameId, rematchRequestId } = WebSocketPayloadSchemas.join_game.parse(data);
      await rooms.join(gameId, rematchRequestId);
    } catch (error) {
      if (error instanceof ZodError) {
        rejectInvalidPayload(socket, 'join_game', error);
        return;
      }

      const message = error instanceof Error ? error.message : String(error);

      if (message === 'Game not found') {
        emitError(socket, 'GAME_NOT_FOUND', 'Game not found', 'join_game');
      } else if (message === 'Access denied') {
        emitError(socket, 'ACCESS_DENIED', 'You are not allowed to join this game', 'join_game');
      } else {
        logger.error('Error joining game', {
          gameId: socket.gameId,
          socketId: socket.id,
          userId: socket.userId,
          error: error instanceof Error ? error.message : String(error),
        });
        emitError(socket, 'INTERNAL_ERROR', 'Failed to join game', 'join_game');
      }
    }
  });

  socket.on('leave_game', async (data: unknown) => {
    try {
      const { gameId } = WebSocketPayloadSchemas.leave_game.parse(data);
      await rooms.leave(gameId);
    } catch (error) {
      if (error instanceof ZodError) {
        rejectInvalidPayload(socket, 'leave_game', error);
        return;
      }
      logger.error('Error leaving game', {
        gameId: socket.gameId,
        socketId: socket.id,
        userId: socket.userId,
        error: error instanceof Error ? error.message : String(error),
      });
      emitError(socket, 'INTERNAL_ERROR', 'Failed to leave game', 'leave_game');
    }
  });

  socket.on('lobby:subscribe', () => {
    socket.join(LOBBY_ROOM);
    if (socket.userId) socket.join(personalLobbyRoom(socket.userId));
    logger.info('Client subscribed to lobby updates', {
      socketId: socket.id,
      userId: socket.userId,
    });
  });

  socket.on('lobby:unsubscribe', () => {
    socket.leave(LOBBY_ROOM);
    if (socket.userId) socket.leave(personalLobbyRoom(socket.userId));
    logger.info('Client unsubscribed from lobby updates', {
      socketId: socket.id,
      userId: socket.userId,
    });
  });
}
