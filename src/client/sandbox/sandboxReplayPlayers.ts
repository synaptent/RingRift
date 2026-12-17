import type { Player } from '../../shared/types/game';

/** Sandbox uploads describe the final seats, including any swap. */
export function sandboxReplayPlayer(player: Player) {
  const seat = { playerNumber: player.playerNumber, playerType: player.type };
  if (player.type !== 'ai') return seat;
  const requestedDifficulty = player.aiProfile?.difficulty ?? player.aiDifficulty;
  if (player.aiProfile?.mode === 'local_heuristic') {
    return {
      ...seat,
      aiMode: 'local_heuristic' as const,
      requestedDifficulty,
      localAfterMove: player.aiProfile.localAfterMove,
    };
  }
  return {
    ...seat,
    aiMode: player.aiProfile?.mode,
    aiDifficulty: requestedDifficulty,
    aiType: player.aiProfile?.aiType,
  };
}
