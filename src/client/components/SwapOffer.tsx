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
    let revealedAt: number | undefined;
    const reveal = () => {
      if (!offer.current) return;
      revealBesideBoard(offer.current, 'swap');
      revealedAt = document.scrollingElement?.scrollTop;
    };
    // Let the parent reset a saved game or return focus from Help first.
    queueMicrotask(reveal);

    // Rotation changes the layout. When the browser bar returns, only follow
    // the offer if the player has left the page where we showed it.
    let width = window.innerWidth;
    let height = window.innerHeight;
    let frame: number | undefined;
    const resize = () => {
      if (frame !== undefined) return;
      frame = requestAnimationFrame(() => {
        frame = undefined;
        const shorter = window.innerHeight < height;
        const turned = window.innerWidth !== width;
        width = window.innerWidth;
        height = window.innerHeight;
        if (turned || (shorter && document.scrollingElement?.scrollTop === revealedAt)) reveal();
      });
    };
    window.addEventListener('resize', resize);
    return () => {
      window.removeEventListener('resize', resize);
      if (frame !== undefined) cancelAnimationFrame(frame);
    };
  }, [covered]);

  return (
    <div ref={offer} className="flex w-full items-center gap-2 @max-[10rem]/local-guide:gap-1">
      <Button
        variant="outline"
        className="min-h-[44px] max-w-[45%] shrink-0 px-2! py-1! leading-tight! max-[22rem]:text-sm! @max-[10rem]/local-guide:px-1! @max-[10rem]/local-guide:text-xs!"
        aria-describedby={explanation}
        onKeyDown={preventRepeatedChoice}
        onClick={onSwap}
      >
        Swap colours
      </Button>
      <p
        id={explanation}
        className="text-sm leading-tight text-soft @max-[10rem]/local-guide:text-xs @max-[10rem]/local-guide:leading-[1.1]"
      >
        Take Player 1’s position. This turn only.
      </p>
    </div>
  );
}
