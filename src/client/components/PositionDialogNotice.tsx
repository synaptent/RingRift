import { formatDecisionCountdown } from '../utils/countdown';

export type PositionNotice = 'ended' | { reminder: string; timeLeft: number };

// Keep ticks outside the announcement of whose clock is running.
export function LiveGameTimer({ timeLeft }: { timeLeft: number }) {
  return (
    <span
      role="timer"
      aria-label="Time left in the live game"
      className="font-semibold tabular-nums"
    >
      {formatDecisionCountdown(timeLeft)}
    </span>
  );
}

/** The open dialog covers the board, but play can continue behind it. */
export function PositionDialogNotice({ id, notice }: { id: string; notice: PositionNotice }) {
  return (
    <p className="text-sm text-amber-200">
      <span id={id} role="status">
        {notice === 'ended'
          ? 'The live game has ended. Close this window to see the result.'
          : notice.reminder}
      </span>{' '}
      {notice !== 'ended' && <LiveGameTimer timeLeft={notice.timeLeft} />}
    </p>
  );
}
