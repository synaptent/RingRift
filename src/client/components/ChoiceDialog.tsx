import React, { useState, useRef, useEffect, useCallback } from 'react';
import type { BoardType, PlayerChoice, Position } from '../../shared/types/game';
import { formatPosition } from '../../shared/engine/notation';
import { getChoiceViewModel, type ChoiceViewModel } from '../adapters/choiceViewModels';
import { useChoiceRevision } from '../hooks/useChoiceRevision';
import { getCountdownSeverity } from '../utils/countdown';
import { describeChoiceTimeout } from '../utils/choiceTimeout';
import { SpacesPicture, eachSpaceOnce } from './SpacesPicture';
import { Button } from './ui/Button';
import { Dialog } from './ui/Dialog';

const OPTION_BUTTON_SELECTOR = '[data-choice-option]';

export interface ChoiceDialogProps {
  choice: PlayerChoice | null;
  /**
   * Optional precomputed view model. When omitted, the dialog derives its own
   * view model from the PlayerChoice type via getChoiceViewModel.
   */
  choiceViewModel?: ChoiceViewModel | undefined;
  /** Optional absolute deadline (ms since epoch) when this choice expires. */
  deadline?: number | null;
  /** Live countdown supplied by the parent (ms). */
  timeRemainingMs?: number | null;
  /**
   * When true, indicates that the effective countdown has been shortened by a
   * server-emitted timeout warning relative to the client-local baseline. This
   * is a presentation-only hint used to adjust copy and styling; reconciliation
   * semantics remain in useDecisionCountdown.
   */
  isServerCapped?: boolean;
  onSelectOption: <TChoice extends PlayerChoice>(
    choice: TChoice,
    option: TChoice['options'][number]
  ) => void;
  onCancel?: () => void;
  /** Board type, so positions read as the board's own labels (e.g. d5). */
  boardType?: BoardType | undefined;
}

interface OptionText {
  value: PlayerChoice['options'][number];
  label: string;
  detail?: string;
  /** Spaces to draw next to the option. */
  spaces?: Position[];
}

const count = (n: number, thing: string) => `${n} ${thing}${n === 1 ? '' : 's'}`;

/** What each option does, in the player's words. */
function describeOptions(choice: PlayerChoice, name: (pos: Position) => string): OptionText[] {
  switch (choice.type) {
    case 'line_order':
      return choice.options.map((value) => ({
        value,
        label: `Line of ${value.markerPositions.length}`,
        detail: value.markerPositions.map(name).join(', '),
        spaces: value.markerPositions,
      }));
    case 'line_reward_option':
      return choice.options.map((value) =>
        value === 'option_1_collapse_all_and_eliminate'
          ? {
              value,
              label: 'Claim the whole line',
              detail: 'It costs one of your rings if you control a stack.',
            }
          : { value, label: 'Claim part of it for free', detail: 'You keep all your rings.' }
      );
    case 'ring_elimination':
      return choice.options.map((value) => ({
        value,
        label: `Take ${count(value.ringsToEliminate ?? value.capHeight, 'ring')} from ${name(value.stackPosition)}`,
        detail: `The stack is ${count(value.totalHeight, 'ring')} high.`,
      }));
    case 'region_order':
      return choice.options.map((value) =>
        value.regionId === 'skip' || value.size <= 0
          ? { value, label: 'Leave it for now' }
          : {
              value,
              label: `Claim ${count(value.size, 'space')} at ${name(value.representativePosition)}`,
            }
      );
    case 'capture_direction':
      return choice.options.map((value) => ({
        value,
        label: `Jump ${name(value.targetPosition)} and land on ${name(value.landingPosition)}`,
      }));
    default: {
      // Keeps a new kind of choice answerable before it has its own words.
      const { options } = choice as { options?: PlayerChoice['options'] };
      return Array.isArray(options)
        ? options.map((value, index) => ({ value, label: `Option ${index + 1}` }))
        : [];
    }
  }
}

export const ChoiceDialog: React.FC<ChoiceDialogProps> = ({
  choice,
  choiceViewModel,
  deadline,
  timeRemainingMs,
  isServerCapped,
  onSelectOption,
  onCancel,
  boardType,
}) => {
  // The same names the board uses, such as d5.
  const posLabel = (pos: Position): string =>
    formatPosition(pos, {
      boardType: boardType ?? (pos.z === undefined ? 'square8' : 'hex8'),
      squareRankFromBottom: true,
    });

  const revision = useChoiceRevision(choice);

  const [submittedChoice, setSubmittedChoice] = useState<PlayerChoice | null>(null);
  const isSubmitting = !!choice && submittedChoice === choice;
  const [focusedOptionIndex, setFocusedOptionIndex] = useState(0);
  const dialogRef = useRef<HTMLDivElement | null>(null);

  // Get all option buttons for arrow key navigation
  const getOptionButtons = useCallback((): HTMLButtonElement[] => {
    const dialogEl = dialogRef.current;
    if (!dialogEl) return [];
    return Array.from(dialogEl.querySelectorAll<HTMLButtonElement>(OPTION_BUTTON_SELECTOR));
  }, []);

  // Reset focused option when choice changes
  useEffect(() => {
    setSubmittedChoice(null);
    setFocusedOptionIndex(0);
    if (!choice?.id) return;
    const optionButtons = getOptionButtons();
    optionButtons[0]?.focus();
  }, [choice, getOptionButtons]);

  const handleDialogKeyDown = useCallback(
    (event: React.KeyboardEvent) => {
      if (event.defaultPrevented) return;

      // Focus moves to the next prompt while the previous key can still be down.
      if (event.repeat && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        return;
      }

      // Arrow key navigation between option buttons
      const optionButtons = getOptionButtons();
      if (optionButtons.length > 0 && (event.key === 'ArrowUp' || event.key === 'ArrowDown')) {
        event.preventDefault();

        // Calculate new index
        let newIndex = focusedOptionIndex;
        if (event.key === 'ArrowUp') {
          newIndex = focusedOptionIndex <= 0 ? optionButtons.length - 1 : focusedOptionIndex - 1;
        } else {
          newIndex = focusedOptionIndex >= optionButtons.length - 1 ? 0 : focusedOptionIndex + 1;
        }

        setFocusedOptionIndex(newIndex);
        optionButtons[newIndex]?.focus();
      }
    },
    [focusedOptionIndex, getOptionButtons]
  );

  // Update focused option index when an option button receives focus
  const handleOptionFocus = useCallback((index: number) => {
    setFocusedOptionIndex(index);
  }, []);

  if (!choice) return null;

  const resolvedChoiceViewModel: ChoiceViewModel = choiceViewModel ?? getChoiceViewModel(choice);

  const totalTimeoutMs =
    typeof choice.timeoutMs === 'number' &&
    Number.isFinite(choice.timeoutMs) &&
    choice.timeoutMs > 0
      ? choice.timeoutMs
      : null;
  const countdownMs =
    typeof timeRemainingMs === 'number' && Number.isFinite(timeRemainingMs)
      ? Math.max(0, timeRemainingMs)
      : null;
  const countdownSeconds = countdownMs !== null ? Math.ceil(countdownMs / 1000) : null;
  const progressPercent =
    totalTimeoutMs && countdownMs !== null
      ? Math.min(100, Math.max(0, (countdownMs / totalTimeoutMs) * 100))
      : null;

  const severity = countdownMs !== null ? getCountdownSeverity(countdownMs) : null;
  const options = describeOptions(choice, posLabel);
  const all = eachSpaceOnce(options.map((option) => option.spaces));

  const canCancel = Boolean(onCancel) && !isSubmitting;
  const describedBy = resolvedChoiceViewModel?.copy.description
    ? 'choice-dialog-description'
    : undefined;

  return (
    <Dialog
      isOpen
      onClose={() => onCancel?.()}
      closeOnEscape={canCancel}
      closeOnBackdropClick={false}
      labelledBy="choice-dialog-title"
      describedBy={describedBy}
      // Docked at the bottom right over a light, unblurred backdrop so the
      // board the choice is about stays readable.
      overlayClassName="z-40 items-end justify-end p-3 sm:p-4"
      backdropClassName="bg-black/20"
      className="w-full max-w-md"
      onKeyDown={handleDialogKeyDown}
    >
      <div
        key={revision}
        ref={dialogRef}
        className="space-y-4 rounded-2xl bg-raised p-5 text-ink shadow-xl"
      >
        <div className="space-y-1">
          <h2 id="choice-dialog-title" className="font-display text-xl font-bold">
            {resolvedChoiceViewModel.copy.title}
          </h2>
          {resolvedChoiceViewModel.copy.description && (
            <p id="choice-dialog-description" className="text-soft">
              {resolvedChoiceViewModel.copy.description}
            </p>
          )}
        </div>

        {options.length > 0 ? (
          <div
            className="max-h-64 space-y-2 overflow-auto p-1"
            role="listbox"
            aria-labelledby="choice-dialog-title"
          >
            {options.map((option, index) => (
              <button
                key={index}
                type="button"
                data-choice-option
                disabled={isSubmitting}
                onClick={() => {
                  if (isSubmitting) return;
                  setSubmittedChoice(choice);
                  onSelectOption(choice, option.value);
                }}
                onFocus={() => handleOptionFocus(index)}
                className="flex min-h-11 w-full touch-manipulation items-center gap-4 rounded-xl border-2 border-line px-4 py-3 text-left hover:border-accent disabled:cursor-not-allowed disabled:opacity-60"
                role="option"
                aria-selected={index === focusedOptionIndex}
              >
                {option.spaces && <SpacesPicture spaces={option.spaces} all={all} />}
                <span>
                  <span className="block font-bold">{option.label}</span>
                  {option.detail && (
                    <span className="block text-sm text-soft">{option.detail}</span>
                  )}
                </span>
              </button>
            ))}
          </div>
        ) : (
          <p>There is nothing to choose here. Reload the page to carry on with the game.</p>
        )}

        {choice.timeoutAction && (
          <p className="text-sm text-soft">
            When time runs out, the game will {describeChoiceTimeout(choice, boardType)}.
          </p>
        )}

        {deadline && countdownSeconds !== null && (
          <div
            data-testid="choice-countdown"
            data-severity={severity ?? undefined}
            data-server-capped={isServerCapped ? 'true' : undefined}
            aria-live="polite"
            aria-atomic="true"
            role="timer"
          >
            <div className="mb-1 flex items-center justify-between text-sm">
              <span className="text-soft">Time left</span>
              <span className="font-bold tabular-nums">{countdownSeconds}s</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-track">
              <div
                className="h-full rounded-full bg-accent transition-all duration-200"
                data-testid="choice-countdown-bar"
                style={{ width: `${progressPercent ?? 100}%` }}
              />
            </div>
          </div>
        )}

        {onCancel && (
          <Button type="button" variant="secondary" disabled={isSubmitting} onClick={onCancel}>
            Cancel
          </Button>
        )}
      </div>
    </Dialog>
  );
};
