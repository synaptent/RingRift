import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import type { RulesOptions } from '../../shared/types/game';

const REPLAY_READ_TIMEOUT_MS = 15_000;

// The replay panels use the message to decide whether to show recovery controls.
export function replayReadMessage(error: unknown, fallback: string): string {
  const message = error instanceof Error ? error.message : null;
  return typeof message === 'string' && message.trim() ? message : fallback;
}

// Match the statuses for which the host can return a final result in replayMetadata.
export function isTerminalReplayStatus(status: string): boolean {
  return ['completed', 'abandoned', 'finished'].includes(status);
}

// Points wins share the ring_elimination outcome. Only show a target recorded
// with this game. New-game defaults can change after a recording is saved.
export function replayPointsLabel(
  reason: string | undefined,
  rules: RulesOptions | undefined
): string | undefined {
  if (reason !== 'ring_elimination' || !usesMultiplierScoring({ rulesOptions: rules })) {
    return undefined;
  }
  const target = rules?.pointsTarget;
  return typeof target === 'number' && Number.isSafeInteger(target) && target > 0
    ? `Points (target ${target})`
    : 'Points';
}

// Register before starting the transport. A stalled adapter may ignore abort.
export async function readWithDeadline<T>(
  controller: AbortController,
  message: string,
  read: (signal: AbortSignal) => Promise<T>
): Promise<T> {
  const { signal } = controller;
  if (signal.aborted) {
    throw new Error(message);
  }
  const timer = setTimeout(() => controller.abort(), REPLAY_READ_TIMEOUT_MS);
  let onAbort: (() => void) | undefined;
  const stopped = new Promise<never>((_, reject) => {
    onAbort = () => {
      // Dispose of the timer during unmount, before the next promise turn.
      clearTimeout(timer);
      reject(new Error(message));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([read(signal), stopped]);
  } finally {
    clearTimeout(timer);
    if (onAbort) {
      signal.removeEventListener('abort', onAbort);
    }
  }
}
