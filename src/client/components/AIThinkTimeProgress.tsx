import { useEffect, useState } from 'react';
import clsx from 'clsx';
import type { BoardType, GameState } from '../../shared/types/game';
import { aiMoveTimeoutMs, expectedAIThinkMs } from '../../shared/utils/aiTimeouts';
import { useUsualWait } from '../hooks/useUsualWait';

/** Upper bound the server waits for one AI move (shared with the server). */
const SERVICE_DEFAULT_TIMEOUT_MS = 30_000;

/**
 * Measured time for one level 6 answer with two players, in seconds. Only for
 * this display: the server plans its retries with expectedAIThinkMs.
 */
const LEVEL_6_SECONDS: Readonly<Record<BoardType, number>> = {
  hex8: 8,
  square8: 6,
  hexagonal: 10,
  square10: 6, // Not measured: the service does not play this board
  square19: 8,
};

interface AIThinkTimeProgressProps {
  /** Whether an AI is currently thinking */
  isAiThinking: boolean;
  /** When the AI started thinking (timestamp) */
  thinkingStartedAt: number | null;
  /** AI difficulty level (1-10) */
  aiDifficulty: number;
  /** Its players include those who have left. */
  game: Pick<GameState, 'boardType' | 'players' | 'rulesOptions'>;
}

const seconds = (ms: number) => {
  const whole = Math.max(1, Math.round(ms / 1000));
  return whole === 1 ? '1 second' : `${whole} seconds`;
};

/** The usual wait in words, the time in which the bar fills, and when to say more. */
function usualWait(
  level: number,
  boardType: BoardType,
  playerCount: number,
  measuredMs: number | undefined
) {
  if (measuredMs !== undefined) {
    const text = `Level ${level} usually takes about ${seconds(measuredMs)}.`;
    // The limits below are for the usual ten levels, far above what these players need.
    const lateText = 'Still looking. This turn takes longer than usual.';
    return { text, lateText, ms: measuredMs, lateMs: measuredMs + 2_000 };
  }
  const expectedMs = expectedAIThinkMs(level);
  if (level !== 6) {
    const text = `Level ${level} usually takes about ${seconds(expectedMs)}.`;
    return { text, ms: expectedMs, lateMs: expectedMs };
  }
  const steps = 'for each step, and a turn often has two or more steps.';
  // Too few times were measured with three or four players to give a number.
  if (playerCount > 2) {
    return { text: `Level 6 needs some time ${steps}`, ms: expectedMs, lateMs: expectedMs };
  }
  const ms = LEVEL_6_SECONDS[boardType] * 1000;
  // Most answers come just after the usual time, so only call a later one late.
  return {
    text: `Level 6 usually takes about ${seconds(ms)} ${steps}`,
    ms,
    lateMs: ms + 2_000,
  };
}

/** How long the computer usually takes, and how much of that has passed. */
export function AIThinkTimeProgress({
  isAiThinking,
  thinkingStartedAt,
  aiDifficulty,
  game: { boardType, players, rulesOptions },
}: AIThinkTimeProgressProps) {
  const [elapsed, setElapsed] = useState(0);

  const measuredMs = useUsualWait(boardType, players.length, rulesOptions, aiDifficulty);
  const usual = usualWait(aiDifficulty, boardType, players.length, measuredMs);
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
  const overTypical = elapsed > usual.ms;
  const passed = Math.min(elapsed / usual.ms, 1);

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
        {elapsed > usual.lateMs
          ? (usual.lateText ??
            `Still looking. Level ${aiDifficulty} can take up to ${seconds(maxWaitMs)}.`)
          : usual.text}
      </p>
    </div>
  );
}
