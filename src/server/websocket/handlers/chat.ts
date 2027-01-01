import { ZodError } from 'zod';
import type { DiagnosticPongPayload } from '../../../shared/types/websocket';
import {
  WebSocketPayloadSchemas,
  type ChatMessagePayload,
} from '../../../shared/validation/websocketSchemas';
import { logger } from '../../utils/logger';
import { checkDiagnosticRateLimit } from '../rateLimits';
import type { AuthenticatedSocket } from '../server';
import { emitError, rejectInvalidPayload } from '../socketErrors';

/** Chat in a game, and the ping of the load tests. */
export function registerChatHandlers(
  socket: AuthenticatedSocket,
  sendMessage: (payload: ChatMessagePayload) => Promise<void>
): void {
  socket.on('chat_message', async (data: unknown) => {
    try {
      const payload = WebSocketPayloadSchemas.chat_message.parse(data);
      await sendMessage(payload);
    } catch (error) {
      if (error instanceof ZodError) {
        rejectInvalidPayload(socket, 'chat_message', error);
        return;
      }

      const message = error instanceof Error ? error.message : String(error);

      if (message === 'User not in game room') {
        // Authorization invariant: only sockets that have successfully joined
        // the game room (via join_game) may send chat messages for that game.
        emitError(
          socket,
          'ACCESS_DENIED',
          'You are not allowed to chat in this game',
          'chat_message'
        );
      } else {
        logger.error('Error handling chat message', {
          socketId: socket.id,
          userId: socket.userId,
          gameId: socket.gameId,
          error: message,
        });
        emitError(socket, 'INVALID_PAYLOAD', 'Invalid chat message', 'chat_message');
      }
    }
  });

  // Lightweight diagnostic ping/pong channel used by load tests.
  // This is intentionally transport-only and does not touch game
  // state, the rules engine, or the database.
  socket.on('diagnostic:ping', (data: unknown) => {
    // Rate limit to prevent abuse while allowing legitimate load testing
    if (!checkDiagnosticRateLimit(socket)) {
      emitError(
        socket,
        'RATE_LIMITED',
        'Too many diagnostic pings. Please slow down.',
        'diagnostic:ping'
      );
      return;
    }

    try {
      const payload = WebSocketPayloadSchemas['diagnostic:ping'].parse(data);

      // Echo the payload back with a server-side timestamp so clients
      // (including k6) can compute round-trip latency.
      const pongPayload: DiagnosticPongPayload = {
        timestamp: payload.timestamp,
        serverTimestamp: new Date().toISOString(),
        ...(payload.vu !== undefined && { vu: payload.vu }),
        ...(typeof payload.sequence === 'number' && { sequence: payload.sequence }),
      };

      socket.emit('diagnostic:pong', pongPayload);
    } catch (error) {
      if (error instanceof ZodError) {
        rejectInvalidPayload(socket, 'diagnostic:ping', error);
        return;
      }

      logger.warn('Error handling diagnostic:ping', {
        socketId: socket.id,
        userId: socket.userId,
        gameId: socket.gameId,
        error: error instanceof Error ? error.message : String(error),
      });

      emitError(socket, 'INVALID_PAYLOAD', 'Invalid diagnostic ping payload', 'diagnostic:ping');
    }
  });
}
