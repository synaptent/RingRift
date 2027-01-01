import { useRef, type CSSProperties } from 'react';
import clsx from 'clsx';
import type { PlayerViewModel } from '../../adapters/gameViewModels';
import { useAccessibility } from '../../contexts/AccessibilityContext';
import { usePlayerClock } from '../../hooks/usePlayerClock';
import { pieceColors } from '../board/pieces';

export interface PlayerPanelProps {
  player: PlayerViewModel;
  serverQuiet?: boolean;
  /** Rings a player must knock out to win. */
  ringGoal: number;
  /** Points that win, when points are scored instead of rings (optional rules). */
  pointsGoal?: number | undefined;
  /** Spaces a player must hold to win. */
  territoryGoal: number;
  /** Rounds in a row in which only this player could move, and how many win. */
  aloneRounds?: { count: number; goal: number } | null | undefined;
  /** Three or four players share the space, so each panel is shorter. */
  compact?: boolean | undefined;
}

function Clock({ player, serverQuiet }: Pick<PlayerPanelProps, 'player' | 'serverQuiet'>) {
  const running = player.isCurrentPlayer && player.clockRunning !== false;
  const ms = usePlayerClock(player.timeRemaining ?? 0, running);
  const lastFraction = ms > 0 && ms < 1000;
  const minutes = Math.floor(ms / 60_000);
  const seconds = Math.floor((ms % 60_000) / 1000);
  return (
    <span
      role="timer"
      data-turn-clock={running && (player.localClock || player.isUserPlayer) ? '' : undefined}
      aria-label={
        lastFraction
          ? `${player.username}: less than a second left`
          : `${player.username}: ${minutes} minutes ${seconds} seconds left`
      }
      className={clsx(
        'ml-auto shrink-0 basis-[4.75ch] text-end font-display text-xl font-bold tabular-nums',
        ms < 30_000 ? 'text-red-300' : running ? 'text-ink' : 'text-soft'
      )}
      data-testid={`player-clock-${player.playerNumber}`}
    >
      {lastFraction ? '<1s' : `${minutes}:${seconds.toString().padStart(2, '0')}`}
      {serverQuiet && running && player.isUserPlayer && (
        // The full warning is announced below the board. Keep this copy out of the timer label.
        <span
          data-server-delay=""
          aria-hidden="true"
          className="absolute right-0 top-full hidden whitespace-nowrap rounded bg-accent px-0.5 font-sans text-xs font-semibold leading-[0.875rem] tracking-tight text-on-accent"
        >
          No update
        </span>
      )}
    </span>
  );
}

function Progress({
  label,
  value,
  goal,
  color,
  compact,
  ringsOutOf,
}: {
  label: string;
  value: number | undefined;
  goal: number;
  color: string;
  compact: boolean;
  /** Rings that go out travel to this player's total. */
  ringsOutOf?: number;
}) {
  const first = useRef(value);
  if (value === undefined) {
    return (
      <div className="flex flex-wrap justify-between gap-x-2 text-sm">
        <span>{label}</span>
        <span>Unavailable</span>
      </div>
    );
  }
  const changed = first.current !== value;
  return (
    <div className="grid grid-cols-[1fr_auto] gap-x-2 gap-y-1 text-sm leading-tight lg:text-base">
      <span>{label}</span>
      <span className="tabular-nums">
        <b
          key={value}
          className={changed ? 'total-changed' : undefined}
          data-rings-out={ringsOutOf}
        >
          {value}
        </b>{' '}
        of {goal}
      </span>
      <span
        aria-hidden="true"
        className={clsx(
          'col-span-2 h-1.5 overflow-hidden rounded-full bg-track lg:h-2',
          compact && 'max-lg:hidden'
        )}
      >
        <span
          className="block h-full rounded-full"
          style={{
            width: `${Math.min(100, (value / Math.max(1, goal)) * 100)}%`,
            background: color,
          }}
        />
      </span>
    </div>
  );
}

/** One player: who they are, their clock, and how close they are to winning. */
export function PlayerPanel({
  player,
  ringGoal,
  pointsGoal,
  territoryGoal,
  aloneRounds,
  compact = false,
  serverQuiet = false,
}: PlayerPanelProps) {
  const { colorVisionMode } = useAccessibility();
  const { face } = pieceColors(player.playerNumber, colorVisionMode);
  const inHand = player.ringStats.inHand;
  const { isAI, difficulty, aiTypeLabel } = player.aiInfo;
  return (
    <section
      aria-label={player.username}
      aria-current={player.isCurrentPlayer ? 'true' : undefined}
      className={clsx(
        'player-panel grid gap-x-4 rounded-xl bg-deep px-3 lg:rounded-2xl lg:px-4',
        // Give each score room for its label and total, or put it on its own row.
        // The 40% floor prevents a third column on wide panels.
        'grid-cols-[repeat(auto-fit,minmax(clamp(40%,7.25rem,100%),1fr))]',
        compact
          ? 'gap-y-0.5 py-1.5 lg:gap-y-1.5 lg:py-3'
          : 'gap-y-1.5 py-2.5 lg:grid-cols-1 lg:gap-y-2.5 lg:py-4',
        player.isCurrentPlayer && 'shadow-[inset_0_0_0_3px_var(--color-ink)]'
      )}
      style={{ '--seat': face } as CSSProperties}
      data-testid={`player-panel-${player.playerNumber}`}
    >
      <div className="col-span-full flex min-w-0 flex-wrap items-start gap-x-2">
        {/* Wrap the hand count first. When even the seat and colour would be
            squeezed, let the clock move to the next line. */}
        <div className="flex min-w-0 flex-[1_1_6.5rem] flex-wrap items-center gap-x-2">
          <span className="flex min-w-0 items-center gap-2">
            <span
              aria-hidden="true"
              className="h-4 w-4 shrink-0 rounded-full shadow-[0_0_0_2px_var(--color-rim)]"
              style={{ background: face }}
            />
            <span
              className="min-w-0 truncate font-display text-lg font-bold"
              title={player.username}
            >
              {player.username}
            </span>
          </span>
          {isAI && (
            <span className="text-sm text-soft">
              {difficulty === undefined ? aiTypeLabel : `Level ${difficulty}`}
            </span>
          )}
          <span className="text-sm text-soft">
            {player.departure
              ? player.departure === 'timeout'
                ? 'ran out of time'
                : 'left the game'
              : `${inHand} ${inHand === 1 ? 'ring' : 'rings'} to place`}
          </span>
        </div>
        {/* The computer is not timed. */}
        {!isAI && !player.departure && player.timeRemaining !== undefined && (
          <Clock player={player} serverQuiet={serverQuiet} />
        )}
      </div>
      <Progress
        label={pointsGoal ? 'Points' : 'Rings out'}
        value={pointsGoal ? player.points : player.ringStats.eliminated}
        goal={pointsGoal ?? ringGoal}
        color={face}
        compact={compact}
        ringsOutOf={player.playerNumber}
      />
      <Progress
        label="Territory"
        value={player.territorySpaces}
        goal={territoryGoal}
        color={face}
        compact={compact}
      />
      {aloneRounds && aloneRounds.count > 0 && (
        <p className="col-span-full text-sm font-medium">
          The only one able to move for {aloneRounds.count} of {aloneRounds.goal} rounds
        </p>
      )}
    </section>
  );
}
