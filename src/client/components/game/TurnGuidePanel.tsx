import { useLayoutEffect, useRef, useState } from 'react';
import { returnPlacementFocus } from '../../hooks/usePlacementGesture';
import type { MouseEventHandler, ReactNode, Ref } from 'react';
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
  /** Hosted games preview the placement until a landing is chosen. */
  onCancel?: () => void;
}

export interface TurnGuidePanelProps {
  panelRef?: Ref<HTMLElement>;
  guide: TurnGuide;
  phase: GamePhase;
  /** Why the last press did nothing. */
  warning?: string | null | undefined;
  /** What the previous player did. */
  lastTurn?: string | null | undefined;
  /** This turn only, before the player commits a placement. */
  swapOffer?: ReactNode;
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

function RingCount({ counts, current, onChoose, onCancel }: PlacementCount) {
  return (
    <fieldset aria-live="off" className={clsx('flex items-center', onCancel ? 'gap-1' : 'gap-2')}>
      <legend className={clsx('float-left text-soft', onCancel ? 'text-sm' : 'mr-1 text-base')}>
        Rings<span className={onCancel ? 'sr-only lg:not-sr-only' : undefined}> to place</span>
      </legend>
      {counts.map((count) => (
        <button
          key={count}
          type="button"
          aria-pressed={count === current}
          onClick={() => onChoose(count)}
          onKeyDown={preventHeldEnter}
          className={clsx(
            'min-h-11 min-w-[44px] touch-manipulation rounded-xl font-display text-lg font-bold lg:min-w-11',
            count === current ? 'bg-ink text-ground' : 'bg-raised text-ink hover:bg-line'
          )}
        >
          {count}
        </button>
      ))}
    </fieldset>
  );
}

function MoveWarning({ reason }: { reason: string }) {
  const slot = useRef<HTMLParagraphElement>(null);
  const [offset, setOffset] = useState(0);

  useLayoutEffect(() => {
    const anchor = slot.current;
    const table = anchor?.closest('.game-table');
    const board = table?.querySelector('.game-table-board');
    const guide = anchor?.closest('.game-table-guide');
    if (!anchor || !table || !board) return;

    // Measure the original slot, never the displaced text. Keep a single live
    // announcement and leave the board under the player's finger.
    const position = () => {
      const message = anchor.getBoundingClientRect();
      const bounds = board.getBoundingClientRect();
      const viewport = window.innerHeight;
      if (message.bottom <= viewport || bounds.bottom <= 0 || bounds.top >= viewport) {
        setOffset(0);
        return;
      }

      const gap = 12;
      // The toolbar above the table contains Undo. The guide starts with the
      // running clock and the next action. Neither is free space for a warning.
      const start = Math.max(0, table.getBoundingClientRect().top) + gap;
      const end = Math.min(viewport, guide?.getBoundingClientRect().top ?? viewport) - gap;
      const fits = (top: number) => top >= start && top + message.height <= end;
      const above = bounds.top - gap - message.height;
      const below = bounds.bottom + gap;
      if (fits(above)) setOffset(above - message.top);
      else if (fits(below)) setOffset(below - message.top);
      else setOffset(0);
    };
    position();
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, true);
    return () => {
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', position, true);
    };
  }, [reason]);

  return (
    <p ref={slot} className="font-medium text-red-300" data-testid="invalid-move-reason">
      <span
        className={clsx(
          'block',
          offset !== 0 &&
            'pointer-events-none relative z-20 rounded bg-slate-950 text-center text-white ring-4 ring-slate-950'
        )}
        style={offset ? { top: offset } : undefined}
      >
        {reason}
      </span>
    </p>
  );
}

/**
 * The one place that says what to do next.
 *
 * Its height has a floor so that a change of step does not move the panel below
 * it, or on a phone the player's own score.
 */
export function TurnGuidePanel({
  panelRef,
  guide,
  phase,
  warning,
  lastTurn,
  swapOffer,
  placement,
  countdownMs,
  liveTimeMs,
  onHelp,
  actions,
  children,
}: TurnGuidePanelProps) {
  const adjustable = placement && placement.counts.length > 1 ? placement : null;
  const compact = !!(swapOffer || placement?.onCancel);
  const timeLeft = countdownMs == null ? null : formatDecisionCountdown(countdownMs);
  return (
    <section
      ref={panelRef}
      aria-label="What to do now"
      className="grid content-start justify-items-start gap-2 [overflow-wrap:anywhere] lg:gap-3"
      data-testid="turn-guide"
      data-phase={phase}
    >
      <div
        role="status"
        aria-atomic={adjustable ? false : undefined}
        className={clsx(
          'grid gap-1.5 lg:gap-3',
          (adjustable || swapOffer) && 'justify-self-stretch',
          compact && 'max-[22rem]:gap-1'
        )}
      >
        {/* Leave space for the controls even when the opponent's clock takes a second row. */}
        <h2
          className={clsx(
            compact
              ? 'text-base leading-none lg:text-4xl'
              : 'text-[1.6rem] leading-[1.05] lg:text-4xl',
            lastTurn && !compact && 'max-[22rem]:text-lg max-[22rem]:leading-tight'
          )}
        >
          {guide.title}
        </h2>
        {/* A warning can expire between touch-down and release. Keep its wrapping
            text below the choices so the pressed button stays under the finger. */}
        {placement?.onCancel ? (
          <div data-placement-controls="" className="flex flex-wrap items-center gap-2">
            {adjustable && <RingCount {...adjustable} />}
            <Button
              variant="outline"
              className={clsx(
                'w-14 px-0! py-0! text-sm! leading-4! lg:w-auto lg:px-3!',
                swapOffer && 'ml-auto'
              )}
              onKeyDown={preventHeldEnter}
              onClick={(event) => {
                if (event.detail === 0) returnPlacementFocus(event.currentTarget);
                placement.onCancel?.();
              }}
            >
              Take it back
            </Button>
          </div>
        ) : (
          adjustable && <RingCount {...adjustable} />
        )}
        {/* Keep the first-turn choice above wrapping prose. Undo stays on the
            opposite edge even if its button wraps to a new row. */}
        {swapOffer}
        {/* A shorter warning can shrink the page and scroll the board under
            the next tap. Reserve the wrapped hint's space without reading it out. */}
        {(guide.text || warning) && (
          <div className="grid items-start *:col-start-1 *:row-start-1">
            {guide.text && (
              <p
                aria-hidden={warning ? true : undefined}
                className={clsx('text-pretty text-soft lg:text-lg', warning && 'invisible')}
              >
                {guide.text}
              </p>
            )}
            {warning && <MoveWarning reason={warning} />}
          </div>
        )}
      </div>
      {lastTurn && <p className="text-sm text-soft sm:text-base">{lastTurn}</p>}
      {timeLeft !== null && (
        <p
          className={clsx(
            'font-medium tabular-nums',
            getCountdownSeverity(countdownMs) === 'normal' ? 'text-soft' : 'text-red-300'
          )}
          data-choice-clock=""
          data-testid="decision-countdown"
        >
          {timeLeft} left to choose
          <span className="choice-connection" aria-hidden="true">
            {' · Online'}
          </span>
        </p>
      )}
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
