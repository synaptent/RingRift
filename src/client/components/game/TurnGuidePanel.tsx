import type { MouseEventHandler, ReactNode } from 'react';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import clsx from 'clsx';
import type { GamePhase } from '../../../shared/types/game';
import { getCountdownSeverity, formatDecisionCountdown } from '../../utils/countdown';
import { LiveGameTimer } from '../PositionDialogNotice';
import { Button } from '../ui/Button';
import type { TurnGuide } from './turnGuide';

export interface PlacementCount {
  /** Legal numbers of rings for this stack, smallest first. */
  counts: number[];
  current: number;
  onChoose: (count: number) => void;
}

export interface TurnGuidePanelProps {
  guide: TurnGuide;
  phase: GamePhase;
  /** Why the last press did nothing. */
  warning?: string | null | undefined;
  /** What the previous player did. */
  lastTurn?: string | null | undefined;
  placement?: PlacementCount | null | undefined;
  /** Time left for a decision, when it has a limit. */
  countdownMs?: number | null | undefined;
  /** The live player's clock while inspecting a different position. */
  liveTimeMs?: number | undefined;
  onHelp?: MouseEventHandler<HTMLButtonElement> | undefined;
  /** Buttons for this step. */
  actions?: ReactNode;
  children?: ReactNode;
}

function RingCount({ counts, current, onChoose }: PlacementCount) {
  return (
    <fieldset className="flex items-center gap-2">
      <legend className="float-left mr-1 text-base text-soft">Rings to place</legend>
      {counts.map((count) => (
        <button
          key={count}
          type="button"
          aria-pressed={count === current}
          onClick={() => onChoose(count)}
          className={clsx(
            'min-h-11 min-w-11 touch-manipulation rounded-xl font-display text-lg font-bold',
            count === current ? 'bg-ink text-ground' : 'bg-raised text-ink hover:bg-line'
          )}
        >
          {count}
        </button>
      ))}
    </fieldset>
  );
}

/**
 * The one place that says what to do next.
 *
 * Its height has a floor so that a change of step does not move the panel below
 * it, or on a phone the player's own score.
 */
export function TurnGuidePanel({
  guide,
  phase,
  warning,
  lastTurn,
  placement,
  countdownMs,
  liveTimeMs,
  onHelp,
  actions,
  children,
}: TurnGuidePanelProps) {
  const timeLeft = countdownMs == null ? null : formatDecisionCountdown(countdownMs);
  return (
    <section
      aria-label="What to do now"
      className="grid content-start justify-items-start gap-2 lg:gap-3"
      data-testid="turn-guide"
      data-phase={phase}
    >
      <div role="status" className="grid gap-1.5 lg:gap-3">
        <h2 className="text-[1.6rem] leading-[1.05] lg:text-4xl">{guide.title}</h2>
        {warning ? (
          <p className="font-medium text-red-300" data-testid="invalid-move-reason">
            {warning}
          </p>
        ) : (
          guide.text && <p className="text-pretty text-soft lg:text-lg">{guide.text}</p>
        )}
      </div>
      {lastTurn && <p className="text-base text-soft">{lastTurn}</p>}
      {timeLeft !== null && (
        <p
          className={clsx(
            'font-medium tabular-nums',
            getCountdownSeverity(countdownMs) === 'normal' ? 'text-soft' : 'text-red-300'
          )}
          data-testid="decision-countdown"
        >
          {timeLeft} left to choose
        </p>
      )}
      {placement && placement.counts.length > 1 && <RingCount {...placement} />}
      {children}
      {(actions || onHelp || liveTimeMs != null) && (
        <div className="flex flex-wrap items-center gap-2">
          {liveTimeMs != null && (
            <p className="text-amber-200">
              Live game · <LiveGameTimer timeLeft={liveTimeMs} />
            </p>
          )}
          {actions}
          {onHelp && (
            <Button
              variant="ghost"
              className="first:-ml-4"
              onKeyDown={preventHeldEnter}
              onClick={onHelp}
              data-testid="turn-guide-help"
            >
              {guide.topic === 'chain_capture' || guide.topic === 'forced_elimination'
                ? 'Why is this forced?'
                : 'How this works'}
            </Button>
          )}
        </div>
      )}
    </section>
  );
}
