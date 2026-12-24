import React from 'react';
import { Button } from '../ui/Button';

/** The optional steps a player may turn down, in the order they can come up. */
export type OptionalStep = 'capture' | 'territory' | 'recovery';

const COPY: Record<OptionalStep, { prompt: string; decline: string }> = {
  capture: {
    prompt: 'You can jump with the stack you just moved, or stop here.',
    decline: "Don't capture",
  },
  territory: {
    prompt: 'You can claim another area on the board, or leave it for now.',
    decline: 'Leave it',
  },
  recovery: {
    prompt: 'You can slide a marker to recover a ring, or let it go this turn.',
    decline: "Don't recover",
  },
};

export interface OptionalMoveBarProps {
  /** The step on offer, or null when the player has nothing to turn down. */
  step: OptionalStep | null;
  onDecline: () => void;
}

/**
 * Offers the way out of an optional step.
 *
 * The bar is pinned to the bottom of the window so that it is always in view
 * and never moves the board while the player is aiming at a cell.
 */
export const OptionalMoveBar: React.FC<OptionalMoveBarProps> = ({ step, onDecline }) => (
  <div
    role="status"
    className="pointer-events-none fixed inset-x-0 bottom-0 z-30 flex justify-center px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]"
  >
    {step && (
      <div
        className="pointer-events-auto flex w-full max-w-xl items-center justify-between gap-3 rounded-xl border border-amber-400 bg-slate-900 px-4 py-3 text-sm text-slate-100 shadow-xl"
        data-testid="optional-move-bar"
      >
        <span>{COPY[step].prompt}</span>
        <Button
          variant="secondary"
          onClick={onDecline}
          className="min-h-[44px] shrink-0 touch-manipulation"
          data-testid={`sandbox-skip-${step}-button`}
        >
          {COPY[step].decline}
        </Button>
      </div>
    )}
  </div>
);
