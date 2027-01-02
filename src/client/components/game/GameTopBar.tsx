import type { MouseEventHandler, ReactNode } from 'react';
import { Link } from 'react-router-dom';
import type { usePressGuard } from '../../hooks/useRematchPress';
import { BrandMark } from '../ui/BrandMark';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import { Button } from '../ui/Button';
import { ThemeButton } from './ThemeButton';

export interface GameTopBarProps {
  title: string;
  serverQuiet?: boolean;
  /** Leaves the game page's own buttons to each kind of game. */
  children?: ReactNode;
  onShowControls: MouseEventHandler<HTMLButtonElement>;
  /** Share the board's repeat check with controls that can uncover a legal move. */
  pressGuard: Pick<ReturnType<typeof usePressGuard>, 'guard' | 'guardDismiss'>;
}

/** A slim bar in place of the full site menu, so that the board keeps the room. */
export function GameTopBar({
  title,
  serverQuiet,
  children,
  onShowControls,
  pressGuard,
}: GameTopBarProps) {
  return (
    <header
      {...pressGuard.guard}
      className="game-top-bar flex min-h-14 flex-wrap items-center gap-x-1 px-3 max-[400px]:px-1 sm:gap-2 lg:min-h-16 lg:px-[max(1rem,4vw)]"
    >
      <Link
        to="/"
        aria-label="RingRift home"
        className="flex min-h-11 min-w-11 shrink-0 items-center justify-center gap-2.5 sm:pr-1"
      >
        <BrandMark className="h-8 w-8" />
        <span className="font-display text-2xl font-extrabold max-lg:hidden">RingRift</span>
      </Link>
      <div className="min-w-min flex-1 lg:ml-4">
        <h1 className="text-sm/tight font-medium text-soft sm:text-base lg:text-lg">{title}</h1>
        {/* Keep the same space before and after a ping, even with large text.
            The full message below the board announces the delay. */}
        {serverQuiet !== undefined && (
          <span
            aria-hidden="true"
            style={{ visibility: serverQuiet ? 'visible' : 'hidden' }}
            className="block w-fit whitespace-nowrap rounded bg-accent px-1 text-xs font-bold text-on-accent"
          >
            Server quiet
          </span>
        )}
      </div>
      {/* Keep the controls together and let longer labels wrap before
          moving the group below the board name on very narrow screens. */}
      <div className="ml-auto flex flex-wrap items-center justify-end gap-1 max-[400px]:gap-0.5 max-[480px]:[&>button]:w-min max-[480px]:[&>button]:px-1.5 max-[480px]:[&>button]:whitespace-normal max-[400px]:[&>button]:text-xs sm:gap-2 [&>button]:min-w-11">
        {children}
        <ThemeButton compact guardDismiss={pressGuard.guardDismiss} />
        <Button
          variant="ghost"
          size="sm"
          className="min-h-11! min-w-11!"
          aria-label="Show board controls"
          title="Controls (?)"
          onClick={onShowControls}
          onKeyDown={preventHeldEnter}
          data-testid="board-controls-button"
        >
          ?
        </Button>
      </div>
    </header>
  );
}
