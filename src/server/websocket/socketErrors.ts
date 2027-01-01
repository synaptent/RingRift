import type { WebSocketErrorCode, WebSocketErrorPayload } from '../../shared/types/websocket';
import { logger } from '../utils/logger';
import type { AuthenticatedSocket } from './server';

/** Tell one socket what went wrong with the event that it sent. */
export function emitError(
  socket: AuthenticatedSocket,
  code: WebSocketErrorCode,
  message: string,
  event?: string,
  rematchRequestId?: string
): void {
  logger.warn('WebSocket error', {
    code,
    event,
    socketId: socket.id,
    userId: socket.userId,
    gameId: socket.gameId,
  });

  const payload: WebSocketErrorPayload = {
    type: 'error',
    code,
    message,
    ...(event ? { event } : {}),
    ...(rematchRequestId !== undefined && { rematchRequestId }),
  };

  socket.emit('error', payload);
}

export function rejectInvalidPayload(
  socket: AuthenticatedSocket,
  eventName: string,
  error: unknown
) {
  logger.warn('Rejected WebSocket payload due to validation error', {
    eventName,
    socketId: socket.id,
    userId: socket.userId,
    gameId: socket.gameId,
    error: error instanceof Error ? { name: error.name, message: error.message } : error,
  });

  emitError(socket, 'INVALID_PAYLOAD', 'Invalid payload', eventName);
}
