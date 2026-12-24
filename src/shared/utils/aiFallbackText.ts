import type { AIFallbackMeta } from '../types/websocket';

/**
 * Player-facing wording for AI engine downgrades (shared by the sandbox and
 * hosted-game screens).
 */
const PART_MISSING = 'part of it could not be loaded';
const UNREACHABLE = 'the strong computer player cannot be reached right now';
const BAD_MOVE = 'it suggested a move the rules do not allow';
const TROUBLE = 'something went wrong while it was thinking';
const SIMPLE_ONLY = 'only a simpler computer player is available here';

const REASON_TEXT: Record<string, string> = {
  requested_neural_net_unavailable: PART_MISSING,
  configured_model_not_active: PART_MISSING,
  neural_network_unavailable: PART_MISSING,
  nnue_model_missing: PART_MISSING,
  heuristic_profile_missing: PART_MISSING,
  timeout: 'it took too long to answer',
  overloaded: 'too many games are being played at once',
  service_unavailable: UNREACHABLE,
  service_unreachable: UNREACHABLE,
  connection_refused: UNREACHABLE,
  circuit_open: UNREACHABLE,
  python_error: TROUBLE,
  server_error: TROUBLE,
  client_error: TROUBLE,
  no_move: TROUBLE,
  validation_failed: BAD_MOVE,
  move_rejected: BAD_MOVE,
  service_move_not_in_candidates: BAD_MOVE,
  local_mode: SIMPLE_ONLY,
  sandbox_ai_disabled: SIMPLE_ONLY,
  level_not_configured: 'this level is not ready for this board',
};

function reasonText(reason: string | null | undefined): string {
  return (reason && REASON_TEXT[reason]) || 'of a problem on our side';
}

/**
 * Pre-game wording for a level that cannot play at full strength on the
 * chosen board and player count.
 */
export function describeWeakerLevel(difficulty: number, reason: string | null | undefined): string {
  return (
    `Level ${difficulty} cannot play at full strength here, because ${reasonText(reason)}. ` +
    `If you start, you will face a weaker opponent than level ${difficulty} should be.`
  );
}

export function describeAiFallback(aiTier: number, reason: string | null | undefined): string {
  return `Level ${aiTier} is not at full strength, because ${reasonText(reason)}.`;
}

/**
 * Notice for the latest AI move's telemetry, or null when that move was
 * served by the engine its level promises.
 */
export function toAIFallbackMeta(
  last: {
    playerNumber: number;
    aiTier: number;
    fallbackUsed: boolean;
    fallbackReason: string | null;
  } | null
): AIFallbackMeta | null {
  if (!last || !last.fallbackUsed) {
    return null;
  }
  return {
    playerNumber: last.playerNumber,
    aiTier: last.aiTier,
    reason: last.fallbackReason ?? 'unknown',
  };
}
