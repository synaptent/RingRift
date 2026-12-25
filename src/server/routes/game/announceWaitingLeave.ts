import type { Game } from '@prisma/client';
import { readGameSnapshot } from '../../services/replayMetadata';
import { logger } from '../../utils/logger';
import type { WebSocketServer } from '../../websocket/server';
import { refreshSeatsBestEffort } from './seatRefresh';

/**
 * Tell everyone concerned that a player gave up a seat in a waiting game. The
 * database already has the change, so this only logs what goes wrong.
 */
export async function announceWaitingLeave(
  wsServer: WebSocketServer | null,
  game: Pick<Game, 'id' | 'gameState' | 'allowSpectators' | 'maxPlayers'>,
  userId: string,
  remaining: string[]
): Promise<void> {
  const gameId = game.id;
  const empty = remaining.length === 0;
  let reserved = 0;
  try {
    const ai = readGameSnapshot(game.gameState).aiOpponents as { count?: unknown } | undefined;
    const rawReserved = ai?.count;
    if (typeof rawReserved === 'number' && Number.isInteger(rawReserved) && rawReserved > 0) {
      reserved = rawReserved;
    }
  } catch (snapshotErr: unknown) {
    logger.warn('Waiting game snapshot unavailable while leaving', {
      gameId,
      userId,
      error: snapshotErr instanceof Error ? snapshotErr.message : String(snapshotErr),
    });
  }
  // The departure is already committed: a 500 here made clients retry into 403.
  await refreshSeatsBestEffort(
    async () => wsServer?.refreshSeatsAfterLeave?.(gameId, userId, empty),
    'Seat refresh failed after a committed leave',
    gameId,
    userId
  );
  if (!wsServer) return;
  try {
    if (!game.allowSpectators) {
      wsServer.notifyLobbyPlayers([...remaining, userId]);
    } else if (empty) {
      wsServer.broadcastLobbyEvent('lobby:game_cancelled', { gameId });
    } else {
      const maxPlayers =
        typeof game.maxPlayers === 'number' &&
        Number.isInteger(game.maxPlayers) &&
        game.maxPlayers > 0
          ? game.maxPlayers
          : remaining.length + reserved;
      wsServer.broadcastLobbyEvent('lobby:game_joined', {
        gameId,
        playerCount: Math.min(maxPlayers, remaining.length + reserved),
      });
    }
  } catch (wsErr: unknown) {
    logger.warn('Failed to publish lobby update after committed leave', {
      gameId,
      userId,
      error: wsErr instanceof Error ? wsErr.message : String(wsErr),
    });
  }
}
