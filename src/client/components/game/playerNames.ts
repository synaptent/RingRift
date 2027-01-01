import type { PlayerViewModel } from '../../adapters/gameViewModels';
import type { Player } from '../../../shared/types/game';
import { BEST_OF_TWO } from '../../utils/aiLevels';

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

/**
 * What a screen reader calls one seat. Every seat of the practice opponent has
 * the same name, so these get the name that the screen shows.
 */
export function spokenName(players: readonly Player[] | undefined, seat: number): string {
  const name = players?.find((player) => player.playerNumber === seat)?.username;
  if (name !== BEST_OF_TWO) return name || `Player ${seat}`;
  const several = (players?.filter((player) => player.type === 'ai').length ?? 0) > 1;
  return several ? `Computer ${seat}` : 'Computer';
}
