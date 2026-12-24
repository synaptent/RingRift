import { withDisplayNames } from '../../utils/deletedUsers';
import { readGameSnapshot } from '../../services/replayMetadata';

type GameRow = Parameters<typeof withDisplayNames>[0] & { gameState?: unknown };

/** The lobby counts the seats kept for computer players. An unreadable row has none. */
function readAiOpponents(gameState: unknown) {
  try {
    const { aiOpponents } = readGameSnapshot(gameState);
    return aiOpponents ? { aiOpponents } : {};
  } catch {
    return {};
  }
}

/**
 * A game row as sent to clients. The saved positions and the training metadata stay on
 * the server: replays use the history route, live games the socket. Of `gameState` only
 * the computer players' settings are left.
 */
export function toGameReply<G extends GameRow>(game: G) {
  const {
    finalState: _finalState,
    recordMetadata: _recordMetadata,
    ...sent
  } = withDisplayNames(game) as G & { finalState?: unknown; recordMetadata?: unknown };
  return { ...sent, gameState: readAiOpponents(game.gameState) };
}
