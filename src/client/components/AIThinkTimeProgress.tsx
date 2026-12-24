import { useEffect, useState } from 'react';
import clsx from 'clsx';
import { aiMoveTimeoutMs, expectedAIThinkMs } from '../../shared/utils/aiTimeouts';

/** Upper bound the server waits for one AI move (shared with the server). */
const SERVICE_DEFAULT_TIMEOUT_MS = 30_000;

interface AIThinkTimeProgressProps {
  /** Whether an AI is currently thinking */
  isAiThinking: boolean;
  /** When the AI started thinking (timestamp) */
  thinkingStartedAt: number | null;
  /** AI difficulty level (1-10) */
  aiDifficulty: number;
}

const seconds = (ms: number) => {
  const whole = Math.max(1, Math.round(ms / 1000));
  return whole === 1 ? '1 second' : `${whole} seconds`;
};

/** How long the computer usually takes, and how much of that has passed. */
export function AIThinkTimeProgress({
  isAiThinking,
  thinkingStartedAt,
  aiDifficulty,
}: AIThinkTimeProgressProps) {
  const [elapsed, setElapsed] = useState(0);

  const expectedMs = expectedAIThinkMs(aiDifficulty);
  const maxWaitMs = aiMoveTimeoutMs(aiDifficulty, SERVICE_DEFAULT_TIMEOUT_MS);

  // Update elapsed time while AI is thinking
  useEffect(() => {
    if (!isAiThinking || !thinkingStartedAt) {
      setElapsed(0);
      return;
    }

    // Initialize elapsed immediately
    setElapsed(Date.now() - thinkingStartedAt);

    const interval = setInterval(() => {
      setElapsed(Date.now() - thinkingStartedAt);
    }, 250);

    return () => clearInterval(interval);
  }, [isAiThinking, thinkingStartedAt]);

  // Don't render if AI is not thinking
  if (!isAiThinking || !thinkingStartedAt) {
    return null;
  }

  // Strong levels often search past their usual time. That is normal, so say
  // how long it may take instead of raising an alarm.
  const overTypical = elapsed > expectedMs;
  const passed = Math.min(elapsed / expectedMs, 1);

  return (
    <div className="grid w-full gap-2" data-testid="ai-think-time-progress">
      <div aria-hidden="true" className="h-1.5 overflow-hidden rounded-full bg-raised">
        <div
          className={clsx(
            'h-full rounded-full bg-soft transition-[width] duration-300 ease-linear',
            overTypical && 'animate-pulse motion-reduce:animate-none'
          )}
          style={{ width: `${passed * 100}%` }}
        />
      </div>
      <p className="text-base text-soft">
        {overTypical
          ? `Still looking. Level ${aiDifficulty} can take up to ${seconds(maxWaitMs)}.`
          : `Level ${aiDifficulty} usually takes about ${seconds(expectedMs)}.`}
      </p>
    </div>
  );
}
