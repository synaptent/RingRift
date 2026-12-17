import { useEffect, useState } from 'react';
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
  /** Optional: AI player name */
  aiPlayerName?: string;
}

/**
 * Progress bar showing AI think time elapsed vs expected.
 * Shrinks from full width as time elapses.
 */
export function AIThinkTimeProgress({
  isAiThinking,
  thinkingStartedAt,
  aiDifficulty,
  aiPlayerName = 'AI',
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
    }, 50);

    return () => clearInterval(interval);
  }, [isAiThinking, thinkingStartedAt]);

  // Don't render if AI is not thinking
  if (!isAiThinking || !thinkingStartedAt) {
    return null;
  }

  // Calculate progress (0 to 1, where 1 = expected time reached)
  const progress = Math.min(elapsed / expectedMs, 1);
  // Remaining percentage (shrinking bar)
  const remainingPercent = Math.max(0, 100 - progress * 100);

  // Past the typical time the search is still normal for strong levels, so
  // keep the bar calm (no alarm colours) and say how long it may take.
  const overTypical = elapsed > expectedMs;
  const barColorClass = 'bg-blue-500';
  const pulseClass = overTypical ? 'animate-pulse' : '';

  return (
    <div
      className="px-3 py-2 rounded-lg border border-slate-700 bg-slate-900/60"
      role="status"
      aria-live="polite"
      aria-label={`${aiPlayerName} is thinking`}
      data-testid="ai-think-time-progress"
    >
      <div className="flex items-center justify-between text-[11px] text-slate-300 mb-1.5">
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-2 h-2 rounded-full bg-blue-400 animate-pulse" />
          <span className="font-medium text-slate-100">{aiPlayerName} is thinking...</span>
        </span>
        <span aria-hidden="true" className="text-slate-300 font-mono text-xs">
          {(elapsed / 1000).toFixed(1)}s
        </span>
      </div>
      <div className="h-1.5 bg-slate-700 rounded-full overflow-hidden">
        <div
          className={`h-full ${barColorClass} ${pulseClass} transition-all duration-75`}
          style={{ width: `${remainingPercent}%` }}
        />
      </div>
      <div className="mt-1 text-xs text-slate-300">
        {overTypical
          ? `Still searching. Level ${aiDifficulty} can take up to ~${Math.round(maxWaitMs / 1000)}s per decision.`
          : `Typical wait per decision ~${Math.round(expectedMs / 1000)}s`}
      </div>
    </div>
  );
}
