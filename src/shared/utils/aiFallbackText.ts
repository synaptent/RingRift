import type { AIFallbackMeta } from '../types/websocket';

/**
 * Player-facing wording for AI engine downgrades (shared by the sandbox and
 * hosted-game screens).
 */
const REASON_TEXT: Record<string, string> = {
  requested_neural_net_unavailable: 'its neural network could not be loaded',
  configured_model_not_active: 'its configured model is not active',
  timeout: 'the AI service took too long to answer',
  overloaded: 'the AI service is overloaded',
  service_unavailable: 'the AI service is unavailable',
  circuit_open: 'the AI service is temporarily unavailable',
  local_mode: 'it is running in local mode',
  service_unreachable: 'the AI service cannot be reached, so a simple built-in AI would play',
  nnue_model_missing: 'its NNUE evaluation model is missing or cannot be loaded',
  connection_refused: 'the AI service is unavailable',
  python_error: 'the AI service hit an internal error',
  server_error: 'the AI service hit an internal error',
  client_error: 'the AI service rejected the request',
  validation_failed: 'the AI service suggested a move the rules do not allow',
  move_rejected: 'the AI service suggested a move the rules do not allow',
  service_move_not_in_candidates: 'the AI service suggested a move the rules do not allow',
  no_move: 'the AI service returned no move',
  neural_network_unavailable: 'its neural network could not be loaded',
  heuristic_profile_missing: 'its tuned evaluation profile is missing',
  level_not_configured: 'this level is not set up for this board',
  sandbox_ai_disabled: 'this server runs practice games with a simple built-in AI',
};

function reasonText(reason: string | null | undefined): string {
  return reason ? (REASON_TEXT[reason] ?? reason.replace(/_/g, ' ')) : 'a service problem';
}

/**
 * Pre-game wording for a level that cannot play at full strength on the
 * chosen board and player count.
 */
export function describeWeakerLevel(difficulty: number, reason: string | null | undefined): string {
  return (
    `Level ${difficulty} cannot play at full strength here: ${reasonText(reason)}. ` +
    `If you start, you will face a weaker opponent than level ${difficulty} should be.`
  );
}

export function describeAiFallback(aiTier: number, reason: string | null | undefined): string {
  const why = reasonText(reason);
  return (
    `The level ${aiTier} AI is playing without its full engine (${why}), ` +
    'so it is weaker than that level should be.'
  );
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
