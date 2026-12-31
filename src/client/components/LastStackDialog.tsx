import { useRef } from 'react';
import type { GameState } from '../../shared/types/game';
import { preventRepeatedChoice } from '../hooks/useChoiceRevision';
import type { LastStackLoss } from '../utils/lastStack';
import { Button } from './ui/Button';
import { Dialog, type DialogProps } from './ui/Dialog';

const REASON: Record<LastStackLoss['by'], string> = {
  marker: 'Landing on a marker takes the top ring of your only stack, and with it the stack.',
  line: 'This makes a line, and you pay for it with the top ring of your only stack.',
};

interface LastStackDialogProps {
  state: GameState | null | undefined;
  /** Null while there is nothing to warn about. */
  loss: LastStackLoss | null;
  openingGuard?: DialogProps['openingGuard'];
  onCancel: () => void;
  onConfirm: () => void;
}

/** Asks before a move that leaves the player without a stack. */
export function LastStackDialog({
  state,
  loss,
  openingGuard,
  onCancel,
  onConfirm,
}: LastStackDialogProps) {
  const cancelRef = useRef<HTMLButtonElement | null>(null);
  const player = state?.players.find((p) => p.playerNumber === state.currentPlayer);
  return (
    <Dialog
      isOpen={!!loss}
      openingGuard={openingGuard}
      onKeyDown={preventRepeatedChoice}
      onClose={onCancel}
      role="alertdialog"
      labelledBy="last-stack-title"
      describedBy="last-stack-description"
      initialFocusRef={cancelRef}
      overlayTestId="last-stack-overlay"
      className="mx-[min(4vw,1rem)] flex max-h-[92dvh] w-full min-w-0 max-w-md flex-col gap-[min(3dvh,1rem)] overflow-y-auto overscroll-contain wrap-anywhere rounded-2xl bg-raised transition-[opacity,transform] p-[min(4vw,4dvh,1.5rem)] text-ink shadow-xl"
    >
      <div
        role="region"
        tabIndex={0}
        aria-labelledby="last-stack-title"
        className="min-h-0 space-y-4 overflow-y-auto overscroll-contain"
      >
        <h2 id="last-stack-title" className="font-display text-xl font-bold">
          This costs you your last stack
        </h2>
        <div id="last-stack-description" className="space-y-2 text-soft">
          <p>{loss && REASON[loss.by]}</p>
          <p>
            {loss?.buried
              ? 'Your rings on the board would all be buried. Until you have a stack again, any walled-off area can be claimed, however big it is. That can end the game at once.'
              : 'You would have no rings on the board.'}
          </p>
          {player?.ringsInHand === 0 && <p>You have no rings left to place a new stack.</p>}
        </div>
      </div>
      <div className="flex shrink-0 flex-wrap justify-end gap-[min(2dvh,0.75rem)] [&>button]:min-h-[44px] [&>button]:max-w-full [&>button]:px-[min(3vw,1rem)] [&>button]:py-[min(2dvh,0.5rem)]">
        <Button ref={cancelRef} variant="secondary" onClick={onCancel}>
          Choose another move
        </Button>
        <Button variant="danger" onClick={onConfirm}>
          Move anyway
        </Button>
      </div>
    </Dialog>
  );
}
