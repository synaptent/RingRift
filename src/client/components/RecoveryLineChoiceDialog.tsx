import { useEffect, useLayoutEffect, useRef } from 'react';
import { formatPosition } from '../../shared/engine/notation';
import {
  positionsEqual,
  stringToPosition,
  type Position,
  type Move,
  type BoardType,
} from '../../shared/types/game';
import { preventRepeatedChoice, useMoveChoiceControls } from '../hooks/useChoiceRevision';
import { Dialog, type DialogProps } from './ui/Dialog';
import { Button } from './ui/Button';
import { SpacesPicture, eachSpaceOnce } from './SpacesPicture';

export interface RecoveryLineChoiceDialogProps {
  boardType: BoardType;
  choices: Move[];
  openingGuard?: DialogProps['openingGuard'];
  onDismissPress?: (event?: React.MouseEvent) => void;
  onChoose: (move: Move | null) => void;
}

export function RecoveryLineChoiceDialog({
  boardType,
  choices,
  openingGuard,
  onDismissPress,
  onChoose,
}: RecoveryLineChoiceDialogProps) {
  const titleRef = useRef<HTMLHeadingElement>(null);
  const { revision, firstRef } = useMoveChoiceControls(choices);
  const initialFocus = useRef<HTMLElement | null>(null);

  // Dialog focuses its initial target after layout. Keep the free shortcut
  // only when focusing it won't scroll the question and price out of view.
  useLayoutEffect(() => {
    initialFocus.current = titleRef.current;
    const first = firstRef.current;
    if (!first || !choices?.some((choice) => choice.recoveryOption === 2)) return;
    const dialog = first.closest('[role="dialog"]');
    if (!dialog) return;
    const frame = dialog.getBoundingClientRect();
    const button = first.getBoundingClientRect();
    if (button.top >= frame.top && button.bottom <= frame.bottom) initialFocus.current = first;
  }, [choices, firstRef]);

  useEffect(() => {
    const dialog = titleRef.current?.closest('[role="dialog"]');
    if (!dialog || typeof ResizeObserver === 'undefined') return;
    // The dialog can finish resizing after the window does. Keep the
    // keyboard choice in sight without moving someone reading by touch.
    const size = new ResizeObserver(() => {
      const button = document.activeElement;
      if (button?.matches('button:focus-visible') && dialog.contains(button)) {
        button.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
      }
    });
    size.observe(dialog);
    return () => size.disconnect();
  }, [choices?.length]);

  if (!choices?.length) return null;
  const coord = (pos: Position) => formatPosition(pos, { boardType, squareRankFromBottom: true });
  const ordered = [...choices].sort(
    (a, b) => Number(b.recoveryOption === 2) - Number(a.recoveryOption === 2)
  );
  const { from, to, recoveryMode } = ordered[0];
  // A paid choice names its line only when the slide completes several (R112).
  const severalLines = ordered.some((c) => c.recoveryOption === 1 && c.collapsePositions?.length);
  const all = eachSpaceOnce(ordered.map((c) => c.collapsePositions));

  function answer(move: Move | null, event?: React.MouseEvent) {
    onDismissPress?.(event);
    onChoose(move);
  }

  return (
    <Dialog
      openingGuard={openingGuard}
      isOpen
      onClose={(event) => answer(null, event)}
      labelledBy="recovery-choice-title"
      describedBy="recovery-choice-description"
      initialFocusRef={initialFocus}
      onKeyDown={preventRepeatedChoice}
      className="mx-[min(4vw,1rem)] max-h-[92dvh] w-full min-w-0 max-w-lg space-y-4 overflow-y-auto overscroll-contain rounded-2xl bg-raised p-[min(4vw,4dvh,1.5rem)] wrap-anywhere text-ink"
      overlayTestId="recovery-choice-overlay"
    >
      <div className="space-y-1">
        <h2
          ref={titleRef}
          tabIndex={-1}
          id="recovery-choice-title"
          className="font-display text-xl font-bold focus:outline-none"
        >
          How do you want to pay?
        </h2>
        <p id="recovery-choice-description" className="text-soft">
          {from &&
            (recoveryMode === 'stack_strike'
              ? `Sacrifice your marker on ${coord(from)} to remove the top ring at ${coord(to)}. `
              : `You are sliding your marker from ${coord(from)} to ${coord(to)}. `)}
          {severalLines ? 'This slide makes more than one line. Pick one to claim. ' : ''}
          {ordered[0].recoveryOption === 2
            ? severalLines
              ? 'Part of a longer line is free. A whole line costs one of your buried rings.'
              : 'Claim part of the line for free, or all of it for one of your buried rings.'
            : 'It costs one of your buried rings. Pick the stack to take it from.'}{' '}
          If this also seals off an area, claiming it costs a buried ring from outside it.
        </p>
      </div>
      <div key={revision} className="grid gap-3">
        {ordered.map((choice, index) => {
          const free = choice.recoveryOption === 2;
          const stack = choice.extractionStacks?.[0];
          const payer = stack ? stringToPosition(stack) : undefined;
          const strikeLosses = !payer
            ? ''
            : positionsEqual(payer, choice.to)
              ? ` ${coord(choice.to)} loses two rings in all.`
              : ` ${coord(choice.to)} and ${coord(payer)} each lose one ring.`;
          const effect =
            choice.recoveryMode === 'stack_strike'
              ? `This uses up your marker and knocks out the top ring at ${coord(choice.to)}.${strikeLosses}`
              : choice.recoveryMode === 'fallback'
                ? 'Your marker moves. No line is made.'
                : choice.collapsePositions?.length
                  ? `Claim the whole line: ${choice.collapsePositions.map(coord).join(', ')}.`
                  : 'The whole line becomes your territory.';
          return (
            <button
              key={choice.id}
              type="button"
              onClick={(event) => answer(choice, event)}
              ref={index === 0 ? firstRef : undefined}
              className="flex min-h-[44px] w-full flex-wrap items-center gap-[min(3vw,1rem)] rounded-xl border-2 border-line px-[min(3vw,1rem)] py-3 text-left hover:border-accent"
            >
              {severalLines && choice.collapsePositions && (
                <SpacesPicture spaces={choice.collapsePositions} all={all} />
              )}
              <span>
                <span className="block font-bold">
                  {free
                    ? `Claim ${choice.collapsePositions?.map(coord).join(', ')} for free`
                    : 'Pay one buried ring' + (payer ? ` from ${coord(payer)}` : '')}
                </span>
                <span className="mt-1 block text-sm text-soft">
                  {free ? 'This line costs no buried ring.' : effect}
                </span>
              </span>
            </button>
          );
        })}
      </div>
      <Button
        key={'back-' + revision}
        type="button"
        variant="secondary"
        onClick={(event) => answer(null, event)}
      >
        Back to the board
      </Button>
    </Dialog>
  );
}
