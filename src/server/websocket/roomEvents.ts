import type { GameState } from '../../shared/types/game';
import type { ChatMessagePersisted } from '../../shared/types/websocket';
import type { ChatMessageDTO } from '../services/ChatPersistenceService';
import type { RematchRequestDTO } from '../services/RematchService';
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

export function rematchPayload(request: RematchRequestDTO) {
  return {
    id: request.id,
    gameId: request.gameId,
    requesterId: request.requesterId,
    requesterUsername: request.requesterUsername,
    expiresAt: request.expiresAt.toISOString(),
  };
}
