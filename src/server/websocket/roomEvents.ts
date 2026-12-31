import type { GameState } from '../../shared/types/game';
import type { ChatMessagePersisted, RematchRequestPayload } from '../../shared/types/websocket';
import type { ChatMessageDTO } from '../services/ChatPersistenceService';
import { getRematchService, type RematchRequestDTO } from '../services/RematchService';
import { logger } from '../utils/logger';
import type { AuthenticatedSocket } from './server';

// Live broadcasts and restored room events must share their wire format.
export function socketPlayer(socket: AuthenticatedSocket) {
  return { id: socket.userId ?? '', username: socket.username ?? '' };
}

export function announceReconnection(
  socket: AuthenticatedSocket,
  gameId: string,
  playerNumber: number
) {
  socket.to(gameId).emit('player_reconnected', {
    type: 'player_reconnected',
    data: { gameId, player: socketPlayer(socket), playerNumber },
    timestamp: new Date().toISOString(),
  });
}

export function chatPayload(messageRow: ChatMessageDTO): ChatMessagePersisted {
  const { id, gameId, userId, username, message, createdAt } = messageRow;
  return { id, gameId, userId, username, message, createdAt: createdAt.toISOString() };
}

// Subscribe synchronously after sending the preview, before yielding to the
// owning move. Only suppress updates actually sent to this socket.
export function observePreview(socket: AuthenticatedSocket, gameId: string, announced: boolean) {
  const sent: { state?: GameState; result?: boolean; offer?: string } = {};
  const remember = (
    event: string,
    message: { gameId?: string; id?: string; data?: { gameId: string; gameState: GameState } }
  ) => {
    if (event === 'game_state' && message?.data?.gameId === gameId) {
      sent.state = message.data.gameState;
    } else if (event === 'game_over' && message?.data?.gameId === gameId) {
      sent.result = true;
    } else if (event === 'rematch_requested' && message?.gameId === gameId && message.id) {
      sent.offer = message.id;
    }
  };
  socket.onAnyOutgoing?.(remember);
  return { announced, sent, stop: () => socket.offAnyOutgoing?.(remember) };
}

/** Announce an offer to a room, or confirm a recorded vote to the player who gave it. */
export function offerRematch(
  target: { emit(event: 'rematch_requested', payload: RematchRequestPayload): unknown },
  request: RematchRequestDTO
): void {
  target.emit('rematch_requested', {
    id: request.id,
    gameId: request.gameId,
    requesterId: request.requesterId,
    requesterUsername: request.requesterUsername,
    expiresAt: request.expiresAt.toISOString(),
    ...(request.alreadyAccepted && { alreadyAccepted: true }),
  });
}

/** Restore the live offer first, or an answer missed by this returning seat. */
export async function restoreRematch(
  socket: AuthenticatedSocket,
  gameId: string,
  playerId: string,
  requestId: string | undefined,
  shouldSend: (id: string) => boolean
) {
  const present = (id: string) =>
    !socket.disconnected && socket.userId === playerId && shouldSend(id);
  try {
    const service = getRematchService();
    const offer = await service.getPendingRequest(gameId, playerId);
    if (offer) {
      if (
        offer.gameId === gameId &&
        offer.status === 'pending' &&
        offer.expiresAt.getTime() > Date.now() &&
        present(offer.id)
      ) {
        offerRematch(socket, offer);
      }
      return;
    }
    if (!requestId || !present(requestId)) return;
    const newGameId = await service.getAcceptedGameId(gameId, requestId, playerId);
    if (newGameId && present(requestId)) {
      socket.emit('rematch_response', { gameId, requestId, status: 'accepted', newGameId });
    }
  } catch (error) {
    logger.warn('Failed to restore rematch on join', {
      gameId,
      error: error instanceof Error ? error.message : String(error),
    });
  }
}
