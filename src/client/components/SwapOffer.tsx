import { useId, useEffect, useRef } from 'react';
import { preventRepeatedChoice } from '../hooks/useChoiceRevision';
import { revealBesideBoard } from '../hooks/useLineRewardVisibility';
import { Button } from './ui/Button';

/** A second player can miss the swap altogether by making an ordinary first move. */
export function SwapOffer({ onSwap }: { onSwap: () => void }) {
  const offer = useRef<HTMLDivElement>(null);
  const explanation = useId();
  useEffect(() => {
    // Opening a saved game resets the page in the parent effect.
    // Measure once that reset has finished, if the choice is still here.
    queueMicrotask(() => {
      if (offer.current) revealBesideBoard(offer.current);
    });
  }, []);

  return (
    <div ref={offer} className="flex w-full items-center gap-2">
      <p id={explanation} className="text-sm text-soft">
        Take Player 1’s position instead. This turn only.
      </p>
      <Button
        variant="outline"
        className="min-h-[44px] shrink-0 px-2!"
        aria-describedby={explanation}
        onKeyDown={preventRepeatedChoice}
        onClick={onSwap}
      >
        Swap colours
      </Button>
    </div>
  );
}
