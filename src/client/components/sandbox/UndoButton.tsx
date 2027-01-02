import type { Ref } from 'react';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import { Button } from '../ui/Button';

interface UndoButtonProps {
  disabled: boolean;
  onClick: (event: React.MouseEvent<HTMLButtonElement>) => void;
  /** During a review the timeline puts its Play and Pause button in this place. */
  reviewing: boolean;
  historyRef: Ref<HTMLSpanElement>;
}

export function UndoButton({ disabled, onClick, reviewing, historyRef }: UndoButtonProps) {
  if (reviewing) return <span ref={historyRef} />;
  return (
    <Button
      variant="secondary"
      size="sm"
      className="min-h-11! shrink-0 whitespace-nowrap max-sm:px-2.5"
      title="Take back your last move (Ctrl+Z or ⌘Z)"
      disabled={disabled}
      onClick={onClick}
      onKeyDown={preventHeldEnter}
    >
      Undo
    </Button>
  );
}
