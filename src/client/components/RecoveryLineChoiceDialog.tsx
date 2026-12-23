import React, { useRef } from 'react';
import { formatPosition } from '../../shared/engine/notation';
import {
  stringToPosition,
  type Position,
  type Move,
  type BoardType,
} from '../../shared/types/game';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';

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
  const firstRef = useRef<HTMLButtonElement | null>(null);
  if (!choices?.length) return null;
  const coord = (pos: Position) => formatPosition(pos, { boardType, squareRankFromBottom: true });
  const ordered = [...choices].sort(
    (a, b) => Number(b.recoveryOption === 2) - Number(a.recoveryOption === 2)
  );
  const { from, to } = ordered[0];
  // A paid choice names its line only when the slide completes several (R112).
  const severalLines = ordered.some((c) => c.recoveryOption === 1 && c.collapsePositions?.length);

  return (
    <Dialog
      isOpen
      onClose={() => onChoose(null)}
      labelledBy="recovery-choice-title"
      describedBy="recovery-choice-description"
      initialFocusRef={firstRef}
      className="bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl w-full max-w-lg p-5 space-y-4 max-h-[90dvh] overflow-y-auto"
      overlayTestId="recovery-choice-overlay"
    >
      <div className="space-y-2">
        <h2 id="recovery-choice-title" className="text-lg font-bold text-slate-100">
          Choose a recovery{from && ' · ' + coord(from) + ' → ' + coord(to)}
        </h2>
        <p id="recovery-choice-description" className="text-sm text-slate-300">
          {severalLines &&
            'This slide completes more than one line. Choose which one to collapse. '}
          {ordered[0].recoveryOption === 2
            ? 'Choose which markers to collapse or extract a buried ring to collapse the entire line.'
            : 'Choose the stack that will give up one of your buried rings.'}
        </p>
      </div>
      <div className="grid gap-3">
        {ordered.map((choice, index) => {
          const free = choice.recoveryOption === 2;
          const stack = choice.extractionStacks?.[0];
          const effect =
            choice.recoveryMode === 'stack_strike'
              ? 'Remove your marker and eliminate the top ring at ' + coord(choice.to) + '.'
              : choice.recoveryMode === 'fallback'
                ? 'Slide your marker without collapsing a line.'
                : choice.collapsePositions?.length
                  ? 'Collapse the line ' + choice.collapsePositions.map(coord).join(', ') + '.'
                  : 'Collapse the entire line.';
          return (
            <button
              key={choice.id}
              type="button"
              onClick={() => onChoose(choice)}
              ref={index === 0 ? firstRef : undefined}
              className={
                'rounded-xl border px-4 py-3 text-left text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 ' +
                (free
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-100 hover:bg-emerald-500/20'
                  : 'border-amber-500/40 bg-amber-500/10 text-amber-100 hover:bg-amber-500/20')
              }
            >
              <span className="block font-semibold">
                {free
                  ? 'Free · Collapse ' + choice.collapsePositions?.map(coord).join(', ')
                  : 'Extract one buried ring' +
                    (stack ? ' at ' + coord(stringToPosition(stack)) : '')}
              </span>
              <span className="block text-xs mt-1">
                {free ? 'Keep all your buried rings.' : effect}
              </span>
            </button>
          );
        })}
      </div>
      <div className="flex justify-end pt-1">
        <Button type="button" variant="secondary" size="sm" onClick={() => onChoose(null)}>
          Cancel
        </Button>
      </div>
    </Dialog>
  );
}
