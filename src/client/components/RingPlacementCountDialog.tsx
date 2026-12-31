import React, { useEffect, useRef, useState } from 'react';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';

export interface RingPlacementCountDialogProps {
  isOpen: boolean;
  maxCount: number;
  legalCounts?: number[] | undefined;
  defaultCount?: number;
  isStackPlacement?: boolean;
  onDismissPress?: (event?: React.MouseEvent) => void;
  onClose: () => void;
  onConfirm: (count: number) => void;
}

export function RingPlacementCountDialog({
  isOpen,
  maxCount,
  legalCounts,
  defaultCount,
  isStackPlacement,
  onDismissPress,
  onClose,
  onConfirm,
}: RingPlacementCountDialogProps) {
  const titleRef = useRef<HTMLHeadingElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [value, setValue] = useState('');
  const [error, setError] = useState<string | null>(null);

  // The order of server moves is arbitrary. Native number validation runs
  // before onSubmit, so its bounds must agree with the offered choices.
  const limit = isStackPlacement ? Math.min(1, maxCount) : maxCount;
  const counts =
    legalCounts &&
    [...new Set(legalCounts.filter((n) => Number.isInteger(n) && n >= 1 && n <= limit))].sort(
      (a, b) => a - b
    );
  const min = counts?.[0] ?? 1;
  const max = counts?.length ? counts[counts.length - 1] : limit;
  const unavailable = counts?.length === 0 || max < min;
  const allows = (n: number) =>
    Number.isInteger(n) && n >= min && n <= max && (!counts || counts.includes(n));
  const requested = defaultCount !== undefined && Number.isFinite(defaultCount) ? defaultCount : 2;
  const initial = Math.min(max, Math.max(min, Math.floor(requested)));
  const initialValue = unavailable ? '' : String(allows(initial) ? initial : min);

  useEffect(() => {
    if (!isOpen) return;
    setValue(initialValue);
    setError(null);
  }, [isOpen, initialValue]);

  const choices = counts && counts.join(' or ') + (max === 1 ? ' ring' : ' rings');
  const hint = unavailable
    ? 'No legal placement on this cell.'
    : isStackPlacement
      ? 'Place one ring on this stack.'
      : choices
        ? `Place ${choices} on this cell.`
        : `Place 1–${max} rings on this cell.`;

  const dismiss = (event?: React.MouseEvent) => {
    onDismissPress?.(event);
    onClose();
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLFormElement>) => {
    // Focus can move here while Enter is still held or committing an IME edit.
    if (
      event.key === 'Enter' &&
      (event.repeat || event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229)
    ) {
      event.preventDefault();
    }
  };

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (unavailable) return;
    setError(null);

    const parsed = Number(value);
    if (!allows(parsed)) {
      setError(choices ? `Choose ${choices}.` : `Enter a number from 1 to ${max}.`);
      return;
    }

    onConfirm(parsed);
  };

  const parsedValue = Number(value);
  const canSubmit = allows(parsedValue) && !error;

  // Focusing the field brings up the phone keyboard before the player can
  // see the options. Tapping the field still lets them type a count.
  const touch =
    isOpen && typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)')?.matches;
  const edit = (next: string) => {
    setValue(next);
    setError(null);
  };
  const step = (more: boolean) => {
    if (!touch || !counts || counts.length < 2) return null;
    // A placement can allow one or three rings but not two.
    const next = more
      ? counts.find((n) => n > parsedValue)
      : [...counts].reverse().find((n) => n < parsedValue);
    return (
      <button
        type="button"
        aria-label={more ? 'More rings' : 'Fewer rings'}
        aria-controls="ring-placement-count-input"
        disabled={next === undefined}
        onClick={() => next !== undefined && edit(String(next))}
        className="min-h-[44px] min-w-[44px] touch-manipulation rounded-lg bg-slate-700 text-lg font-bold text-slate-100 disabled:opacity-50"
      >
        {more ? '+' : '−'}
      </button>
    );
  };

  return (
    <Dialog
      isOpen={isOpen}
      onClose={dismiss}
      labelledBy="ring-placement-count-title"
      describedBy="ring-placement-count-description"
      initialFocusRef={touch || unavailable ? titleRef : inputRef}
      className="bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl w-full max-w-sm max-h-full overflow-y-auto overscroll-contain p-[16px] sm:p-6 space-y-4"
      overlayTestId="ring-placement-count-overlay"
    >
      <div className="space-y-1">
        <h2
          ref={titleRef}
          tabIndex={-1}
          id="ring-placement-count-title"
          className="text-lg font-bold text-slate-100"
        >
          Place Rings
        </h2>
        <p id="ring-placement-count-description" className="text-sm text-slate-300">
          {hint}
        </p>
      </div>

      <form onSubmit={handleSubmit} onKeyDown={handleKeyDown} className="space-y-3">
        <div className="space-y-1">
          <label
            htmlFor="ring-placement-count-input"
            className="text-sm font-medium text-slate-200"
          >
            Number of rings
          </label>
          <div className="flex gap-2">
            {step(false)}
            <input
              ref={inputRef}
              id="ring-placement-count-input"
              type="number"
              disabled={unavailable}
              min={min}
              max={max}
              step={counts?.length === 2 ? counts[1] - counts[0] : 1}
              inputMode="numeric"
              value={value}
              onChange={(e) => edit(e.target.value)}
              className="w-full min-w-0 px-3 py-2 text-center rounded-lg bg-slate-800 border border-slate-600 text-ink placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
            />
            {step(true)}
          </div>
          {error && (
            <p className="text-sm text-red-300" role="alert">
              {error}
            </p>
          )}
        </div>

        <div className="flex flex-wrap justify-end gap-2 pt-2">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="min-h-[44px]!"
            onClick={dismiss}
          >
            Cancel
          </Button>
          {/* Only the click has coordinates. Keep confirmation on the form for Enter. */}
          <Button
            type="submit"
            size="sm"
            className="min-h-[44px]!"
            disabled={!canSubmit}
            onClick={onDismissPress}
          >
            Place
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
