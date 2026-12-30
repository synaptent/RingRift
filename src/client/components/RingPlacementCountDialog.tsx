import React, { useEffect, useRef, useState } from 'react';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';

export interface RingPlacementCountDialogProps {
  isOpen: boolean;
  maxCount: number;
  legalCounts?: number[] | undefined;
  defaultCount?: number;
  isStackPlacement?: boolean;
  onClose: () => void;
  onConfirm: (count: number) => void;
}

export function RingPlacementCountDialog({
  isOpen,
  maxCount,
  legalCounts,
  defaultCount,
  isStackPlacement,
  onClose,
  onConfirm,
}: RingPlacementCountDialogProps) {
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

  return (
    <Dialog
      isOpen={isOpen}
      onClose={onClose}
      labelledBy="ring-placement-count-title"
      describedBy="ring-placement-count-description"
      initialFocusRef={inputRef}
      className="bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl w-full max-w-sm p-6 space-y-4"
      overlayTestId="ring-placement-count-overlay"
    >
      <div className="space-y-1">
        <h2 id="ring-placement-count-title" className="text-lg font-bold text-slate-100">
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
            onChange={(e) => {
              setValue(e.target.value);
              setError(null);
            }}
            className="w-full px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-ink placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
          />
          {error && (
            <p className="text-sm text-red-300" role="alert">
              {error}
            </p>
          )}
        </div>

        <div className="flex justify-end gap-3 pt-2">
          <Button type="button" variant="secondary" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" size="sm" disabled={!canSubmit}>
            Place
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
