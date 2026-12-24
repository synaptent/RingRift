import type { Socket } from 'socket.io';
import type { GameStateUpdateMessage } from '../../shared/types/websocket';

type Packet = object;
/** Engine.IO's queue of packets not yet handed to the connection. */
type Connection = {
  writeBuffer?: Packet[];
  on?: (event: 'packetCreate', listener: (packet: Packet) => void) => void;
  off?: (event: 'packetCreate', listener: (packet: Packet) => void) => void;
};

/** The last replaceable state sent to each socket. */
const lastSent = new WeakMap<object, { gameId: string; packet: Packet }>();

/**
 * Send a game state, in place of an older one still waiting for this socket.
 *
 * Every state holds the whole game, so a slow client only needs the newest.
 * Without this, unread states pile up in the server's memory without limit.
 * All other messages stay queued, in order.
 */
export function sendGameState(
  socket: Pick<Socket, 'emit'> & { conn?: unknown },
  payload: GameStateUpdateMessage
): void {
  const conn = socket.conn as Connection | undefined;
  const { gameId, meta } = payload.data;

  const older = lastSent.get(socket);
  if (older?.gameId === gameId) {
    const index = conn?.writeBuffer?.indexOf(older.packet) ?? -1;
    if (index >= 0) conn?.writeBuffer?.splice(index, 1);
  }
  lastSent.delete(socket);

  // Later states don't repeat the notice that a choice was made for the player.
  const replaceable = !meta?.diffSummary;
  const remember = (packet: Packet) => {
    if (replaceable) lastSent.set(socket, { gameId, packet });
  };
  conn?.on?.('packetCreate', remember);
  try {
    socket.emit('game_state', payload);
  } finally {
    conn?.off?.('packetCreate', remember);
  }
}
