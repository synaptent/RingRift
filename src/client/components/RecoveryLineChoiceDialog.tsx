import { formatPosition } from '../../shared/engine/notation';
import {
  positionsEqual,
  stringToPosition,
  type Position,
  type Move,
  type BoardType,
} from '../../shared/types/game';
import { preventRepeatedChoice, useMoveChoiceControls } from '../hooks/useChoiceRevision';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';
import { SpacesPicture, eachSpaceOnce } from './SpacesPicture';

export interface RecoveryLineChoiceDialogProps {
  boardType: BoardType;
  choices: Move[];
  onChoose: (move: Move | null) => void;
}

export function RecoveryLineChoiceDialog({
  boardType,
  choices,
  onChoose,
}: RecoveryLineChoiceDialogProps) {
  const { revision, firstRef } = useMoveChoiceControls(choices);
  if (!choices?.length) return null;
  const coord = (pos: Position) => formatPosition(pos, { boardType, squareRankFromBottom: true });
  const ordered = [...choices].sort(
    (a, b) => Number(b.recoveryOption === 2) - Number(a.recoveryOption === 2)
  );
  const { from, to, recoveryMode } = ordered[0];
  // A paid choice names its line only when the slide completes several (R112).
  const severalLines = ordered.some((c) => c.recoveryOption === 1 && c.collapsePositions?.length);
  const all = eachSpaceOnce(ordered.map((c) => c.collapsePositions));

  return (
    <Dialog
      isOpen
      onClose={() => onChoose(null)}
      labelledBy="recovery-choice-title"
      describedBy="recovery-choice-description"
      initialFocusRef={firstRef}
      onKeyDown={preventRepeatedChoice}
      className="mx-4 max-h-[calc(100dvh-2rem)] w-full max-w-lg space-y-4 overflow-y-auto rounded-2xl bg-raised p-6 text-ink"
      overlayTestId="recovery-choice-overlay"
    >
      <div className="space-y-1">
        <h2 id="recovery-choice-title" className="font-display text-xl font-bold">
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
              onClick={() => onChoose(choice)}
              ref={index === 0 ? firstRef : undefined}
              className="flex items-center gap-4 rounded-xl border-2 border-line px-4 py-3 text-left hover:border-accent"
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
        onClick={() => onChoose(null)}
      >
        Back to the board
      </Button>
    </Dialog>
  );
}
