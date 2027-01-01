import { useId, useEffect, useRef } from 'react';
import { preventRepeatedChoice } from '../hooks/useChoiceRevision';
import { revealBesideBoard } from '../hooks/useLineRewardVisibility';
import { Button } from './ui/Button';

/** A second player can miss the swap altogether by making an ordinary first move. */
export function SwapOffer({
  onSwap,
  covered,
  compact,
}: {
  onSwap: () => void;
  covered?: boolean;
  compact?: boolean;
}) {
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

  const description = (
    <p
      id={explanation}
      className={compact ? 'text-sm leading-tight text-soft' : 'text-sm text-soft'}
    >
      {compact ? 'Take Player 1’s position.' : 'Take Player 1’s position instead.'} This turn only.
    </p>
  );
  return (
    <div ref={offer} className="flex w-full items-center gap-2">
      {!compact && description}
      <Button
        variant="outline"
        className={
          compact
            ? 'min-h-[44px] max-w-[45%] shrink-0 px-2! py-1! leading-tight! max-[22rem]:text-sm!'
            : 'min-h-[44px] shrink-0 px-2!'
        }
        aria-describedby={explanation}
        onKeyDown={preventRepeatedChoice}
        onClick={onSwap}
      >
        Swap colours
      </Button>
      {compact && description}
    </div>
  );
}
