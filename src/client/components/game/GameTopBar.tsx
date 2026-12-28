import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { BrandMark } from '../ui/BrandMark';
import { Button } from '../ui/Button';
import { ThemeButton } from './ThemeButton';

export interface GameTopBarProps {
  title: string;
  /** Leaves the game page's own buttons to each kind of game. */
  children?: ReactNode;
  onShowControls: () => void;
}

/** A slim bar in place of the full site menu, so that the board keeps the room. */
export function GameTopBar({ title, children, onShowControls }: GameTopBarProps) {
  return (
    <header className="flex min-h-14 items-center gap-1 px-3 max-[359px]:[&_button]:px-1.5 max-[359px]:[&_button]:text-xs sm:gap-2 lg:min-h-16 lg:px-[max(1rem,4vw)]">
      <Link
        to="/"
        aria-label="RingRift home"
        className="flex min-h-11 shrink-0 items-center gap-2.5 pr-1"
      >
        <BrandMark className="h-8 w-8" />
        <span className="font-display text-2xl font-extrabold max-lg:hidden">RingRift</span>
      </Link>
      <h1 className="mr-auto min-w-0 truncate text-base font-medium text-soft lg:ml-4 lg:text-lg">
        {title}
      </h1>
      {children}
      <ThemeButton compact />
      <Button
        variant="ghost"
        size="sm"
        className="min-h-11! min-w-11!"
        aria-label="Show board controls"
        title="Controls (?)"
        onClick={onShowControls}
        data-testid="board-controls-button"
      >
        ?
      </Button>
    </header>
  );
}
