import type { PlayerViewModel } from '../../adapters/gameViewModels';

/**
 * What to call each player on this screen. The one person here is "You"; a
 * single computer opponent needs no number.
 */
export function namePlayers(
  players: readonly PlayerViewModel[],
  you: number | undefined
): PlayerViewModel[] {
  const computers = players.filter((player) => player.aiInfo.isAI).length;
  return players.map((player) => ({
    ...player,
    username:
      player.playerNumber === you
        ? 'You'
        : player.aiInfo.isAI
          ? computers === 1
            ? 'Computer'
            : `Computer ${player.playerNumber}`
          : player.username,
  }));
}
