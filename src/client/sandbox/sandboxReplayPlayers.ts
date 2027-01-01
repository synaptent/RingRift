import type { GameState, Player } from '../../shared/types/game';
import { BEST_OF_TWO } from '../utils/aiLevels';
import type { SandboxAiDiagnosticEntry } from './sandboxAiDiagnostics';

/** Sandbox uploads describe the final seats, including any swap. */
export function sandboxReplayPlayer(player: Player) {
  const seat = { playerNumber: player.playerNumber, playerType: player.type };
  if (player.type !== 'ai') return seat;
  const requestedDifficulty = player.aiProfile?.difficulty ?? player.aiDifficulty;
  if (player.aiProfile?.mode === 'local_heuristic') {
    return {
      ...seat,
      aiMode: 'local_heuristic' as const,
      // Nobody asked for a level when they chose the practice opponent.
      ...(player.username !== BEST_OF_TWO && { requestedDifficulty }),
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

/** A single model and decision record can describe only a single opponent. */
export function sandboxReplayOpponents(
  game: Pick<GameState, 'id' | 'boardType' | 'players'>,
  diagnostics: Readonly<Record<number, SandboxAiDiagnosticEntry>>
) {
  const opponents = game.players.filter((player) => player.type === 'ai');
  if (!opponents.length) return;

  // Match the replay service's final-seat treatment of switches to local play.
  const local = opponents.filter((player) => player.aiProfile?.mode === 'local_heuristic');
  if (local.length) {
    const mode = local.length === opponents.length ? 'local_heuristic' : 'mixed';
    return { opponent_type: mode, engine_mode: mode, opponent_model_id: null };
  }

  const decisions = opponents.map((player) => {
    const entry = diagnostics[player.playerNumber];
    const level = player.aiProfile?.difficulty ?? player.aiDifficulty;
    if (
      entry?.source === 'service' &&
      entry.gameId === game.id &&
      entry.boardType === game.boardType &&
      entry.numPlayers === game.players.length &&
      entry.playerNumber === player.playerNumber &&
      (level === undefined || entry.requestedDifficulty === level)
    )
      return entry;
    return undefined;
  });
  const types = opponents.map((player, i) => decisions[i]?.aiType ?? player.aiProfile?.aiType);
  const known = new Set(types.filter(Boolean));
  const type = known.size > 1 ? 'mixed' : types.every(Boolean) ? types[0] : undefined;
  const aiDiagnostics = decisions.length === 1 ? decisions[0] : undefined;
  return {
    opponent_type: type ?? 'unknown',
    engine_mode: type ?? 'human_vs_ai',
    opponent_model_id: aiDiagnostics?.nnModelId ?? aiDiagnostics?.nnCheckpoint ?? null,
    aiDiagnostics,
  };
}
