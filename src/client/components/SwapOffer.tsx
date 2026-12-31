import { useId, useEffect, useRef } from 'react';
import { preventRepeatedChoice } from '../hooks/useChoiceRevision';
import { revealBesideBoard } from '../hooks/useLineRewardVisibility';
import { Button } from './ui/Button';

/** A second player can miss the swap altogether by making an ordinary first move. */
export function SwapOffer({ onSwap, covered }: { onSwap: () => void; covered?: boolean }) {
  const offer = useRef<HTMLDivElement>(null);
  const explanation = useId();
  useEffect(() => {
    if (covered) return;
    const reveal = () => {
      if (offer.current) revealBesideBoard(offer.current, 'swap');
    };
    // Let the parent reset a saved game or return focus from Help first.
    queueMicrotask(reveal);

    // A turn of the phone moves the guide between rows and columns.
    // Ignore the height changes caused by scrolling the browser bar away.
    let width = window.innerWidth;
    let frame: number | undefined;
    const resize = () => {
      if (width === window.innerWidth) return;
      width = window.innerWidth;
      if (frame !== undefined) cancelAnimationFrame(frame);
      frame = requestAnimationFrame(reveal);
    };
    window.addEventListener('resize', resize);
    return () => {
      window.removeEventListener('resize', resize);
      if (frame !== undefined) cancelAnimationFrame(frame);
    };
  }, [covered]);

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
