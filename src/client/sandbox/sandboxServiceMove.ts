import { apiPath } from '../utils/apiBase';
import type { Move } from '../../shared/types/game';
import type { serializeGameState } from '../../shared/engine/contracts/serialization';
import { sandboxMoveTimeoutMs } from '../../shared/utils/aiTimeouts';
import { getSandboxAIServiceAvailable } from '../utils/aiServiceAvailability';

/** One transport for primary turns and follow-up choices. */
export async function tryRequestSandboxAIMove(
  payload: {
    state: ReturnType<typeof serializeGameState>;
    difficulty: number;
    playerNumber: number;
  },
  parent?: AbortSignal
): Promise<{
  move: Move;
  evaluation: unknown;
  thinkingTimeMs: number | null;
  aiType?: string;
  difficulty?: number;
  heuristicProfileId: string | null;
  useNeuralNet: boolean | null;
  nnModelId: string | null;
  nnCheckpoint: string | null;
  nnueCheckpoint: string | null;
  fallbackReason: string | null;
  modelId: string | null;
  evalMode: string | null;
  simulationBudget: number | null;
  device: string | null;
  searchStatsSummary: Record<string, unknown> | null;
} | null> {
  if (parent?.aborted || typeof fetch !== 'function') {
    return null;
  }

  // Skip API call in production without AI service configured
  if (!getSandboxAIServiceAvailable()) {
    return null;
  }

  const controller = new AbortController();
  const cancel = () => controller.abort();
  const timer = setTimeout(cancel, sandboxMoveTimeoutMs(payload.difficulty));
  parent?.addEventListener('abort', cancel, { once: true });
  try {
    // A board exit or deadline must also end a wait on a reader that
    // ignores AbortSignal. Use the same budget for headers and body.
    const aborted = new Promise<null>((resolve) => {
      controller.signal.addEventListener('abort', () => resolve(null), { once: true });
    });
    const request = fetch(apiPath('/games/sandbox/ai/move'), {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const response = await Promise.race([request, aborted]);
    if (controller.signal.aborted || !response?.ok) {
      return null;
    }

    const raw: unknown = await Promise.race([response.json(), aborted]);
    if (controller.signal.aborted || !raw || typeof raw !== 'object') {
      return null;
    }

    const data = raw as Record<string, unknown>;
    const move = data.move as Move | null | undefined;
    if (!move) {
      return null;
    }

    const text = (field: unknown) => (typeof field === 'string' ? field : null);
    const number = (field: unknown) =>
      typeof field === 'number' && Number.isFinite(field) ? field : null;
    const difficulty = number(data.difficulty);
    const fallbackReason =
      text(data.fallbackReason) ||
      (data.fallbackUsed === true ? 'service_degraded' : null) ||
      (difficulty !== null && difficulty !== payload.difficulty ? 'difficulty_mismatch' : null);

    return {
      fallbackReason,
      move,
      evaluation: data.evaluation,
      thinkingTimeMs: number(data.thinkingTimeMs),
      ...(typeof data.aiType === 'string' ? { aiType: data.aiType } : {}),
      ...(difficulty !== null ? { difficulty } : {}),
      heuristicProfileId: text(data.heuristicProfileId),
      useNeuralNet: typeof data.useNeuralNet === 'boolean' ? data.useNeuralNet : null,
      nnModelId: text(data.nnModelId),
      nnCheckpoint: text(data.nnCheckpoint),
      nnueCheckpoint: text(data.nnueCheckpoint),
      modelId: text(data.modelId),
      evalMode: text(data.evalMode),
      simulationBudget: number(data.simulationBudget),
      device: text(data.device),
      searchStatsSummary:
        data.searchStatsSummary && typeof data.searchStatsSummary === 'object'
          ? (data.searchStatsSummary as Record<string, unknown>)
          : null,
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
    parent?.removeEventListener('abort', cancel);
  }
}
