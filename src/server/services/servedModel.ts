import type { MoveResponse } from './AIServiceClient';

/** A configured checkpoint must never be presented as the source of a degraded move. */
export function servedModel(reply: MoveResponse) {
  const hasFallbackReason = reply.fallback_reason !== undefined && reply.fallback_reason !== null;
  const trimmedReason =
    typeof reply.fallback_reason === 'string' ? reply.fallback_reason.trim() : '';
  const fallbackReason =
    hasFallbackReason || reply.fallback_used === true ? trimmedReason || 'service_degraded' : null;
  const served = reply.use_neural_net !== false && !fallbackReason;
  return {
    fallbackReason,
    useNeuralNet: served ? reply.use_neural_net : false,
    modelId: served ? reply.model_id : null,
    nnModelId: served ? reply.nn_model_id : null,
    nnCheckpoint: served ? reply.nn_checkpoint : null,
    nnueCheckpoint: served ? reply.nnue_checkpoint : null,
    modelVersion: served ? (reply.nn_model_version ?? reply.model_version ?? null) : null,
    modelSha256: served ? (reply.model_sha256 ?? null) : null,
    modelPath: served
      ? (reply.nn_model_path ??
        reply.model_path ??
        reply.nn_checkpoint ??
        reply.nnue_checkpoint ??
        reply.model_id ??
        null)
      : null,
  };
}
