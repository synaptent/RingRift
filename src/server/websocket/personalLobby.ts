import { logger } from '../utils/logger';
import type { Server } from 'socket.io';
import type { ClientToServerEvents, ServerToClientEvents } from '../../shared/types/websocket';

/** Everyone who looks at the list of open games. */
export const LOBBY_ROOM = 'lobby';

export function personalLobbyRoom(userId: string) {
  return 'lobby:account:' + userId;
}

// Private changes must reach every signed-in lobby tab without identifying
// the game on a public channel. The list itself is read under HTTP auth.
export function notifyPersonalLobbies(
  io: Server<ClientToServerEvents, ServerToClientEvents>,
  ids: string[]
) {
  const rooms = [...new Set(ids.filter(Boolean))].map(personalLobbyRoom);
  // An empty socket.io room selection broadcasts to everyone.
  if (!rooms.length) return;
  try {
    io.to(rooms).emit('lobby:my_games_changed');
  } catch {
    // This notification follows a committed update. A transport problem
    // must never turn that success into an apparent failed join or result.
    logger.warn('Could not refresh personal lobby lists');
  }
}
