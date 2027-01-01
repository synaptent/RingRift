import { lineRange } from '../../utils/lineRewardDisplay';
import { useLineRewardVisibility } from '../../hooks/useLineRewardVisibility';
import type { BoardType, LineRewardChoice } from '../../../shared/types/game';
import { useChoiceRevision } from '../../hooks/useChoiceRevision';
import { Button } from '../ui/Button';

export interface LineRewardChoicesProps {
  boardType: BoardType;
  choice: LineRewardChoice;
  waived?: boolean;
  guardDismiss?: ((close: () => void) => (event?: React.MouseEvent) => void) | undefined;
  onSelect: (optionId: string) => void;
}

/** Swatches repeat the outline each part of the line has on the board. */
const PART_CLASS = ['line-segment-min-1', 'line-segment-min-2', 'line-segment-min-3'];

function Swatch({ className }: { className: string }) {
  return <span aria-hidden="true" className={`choice-swatch ${className}`} />;
}

const count = (n: number | undefined) => (n ? `${n} ${n === 1 ? 'space' : 'spaces'}` : null);

// Narrow columns keep the count, price, range and colour together. Leave
// the full instruction in the accessible name when the count is known.
const lineButtonClass =
  'justify-start! text-left @max-[10rem]:gap-1! @max-[10rem]:px-1! @max-[10rem]:py-1! @max-[10rem]:leading-tight!';

// Show the price once when a long list would hide the later choices.
// Keep the full cost and coordinates on every button for screen readers.
function freeRangeGrid(
  parts: NonNullable<LineRewardChoice['segments']>,
  boardType: BoardType,
  choose: (id: string) => React.MouseEventHandler<HTMLButtonElement>
) {
  const size = parts[0]?.positions?.length;
  if (parts.length < 3 || !size || !parts.every((p) => p.positions?.length === size)) return null;
  const label = 'Take ' + count(size) + ' for free';
  const columns =
    parts.length === 4
      ? 'grid-cols-2'
      : 'grid-cols-[repeat(auto-fit,minmax(min(100%,4.75rem),1fr))]';
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1 font-medium">{label}</legend>
      <div className={`grid gap-1.5 ${columns}`}>
        {parts.map((part) => {
          const range = lineRange(part.positions, boardType);
          return (
            <Button
              key={part.optionId}
              variant="outline"
              className="min-h-[44px] min-w-0 px-1! [overflow-wrap:anywhere]"
              aria-label={label + ' (' + range + ')'}
              onClick={choose(part.optionId)}
            >
              {range}
            </Button>
          );
        })}
      </div>
    </fieldset>
  );
}

/** The two ways to take a line that is longer than it needs to be. */
export function LineRewardChoices({
  boardType,
  choice,
  waived = false,
  onSelect,
  guardDismiss = (close) => close,
}: LineRewardChoicesProps) {
  const choices = useLineRewardVisibility(choice);
  // Answering can scroll a stack under the button before the next tap.
  const choose = (id: string) => {
    const answer = guardDismiss(() => onSelect(id));
    return (event: React.MouseEvent<HTMLButtonElement>) => {
      // Local play removes the buttons immediately. Return to the board
      // region so the next arrow moves focus without picking a cell.
      const button = event.currentTarget;
      if (event.detail === 0 && button === document.activeElement) {
        button
          .closest('[data-local-game]')
          ?.querySelector<HTMLElement>('.board-container[tabindex="0"]')
          ?.focus();
      }
      answer(event);
    };
  };
  const revision = useChoiceRevision(choice);

  const segments = choice.segments ?? [];
  const whole = segments.find((segment) => segment.isCollapseAll);
  const parts = segments.filter((segment) => !segment.isCollapseAll);
  const wholeCount = count(whole?.positions?.length);

  return (
    <div
      ref={choices}
      data-line-reward=""
      tabIndex={-1}
      aria-description="Choose a button. One marker can belong to several options."
      key={boardType + '-' + revision + '-' + waived}
      className="@container grid w-full scroll-mb-2 gap-2 rounded-xl focus:outline-2 focus:outline-offset-2 focus:outline-current"
      role="group"
      aria-label="Ways to take this line"
    >
      {(whole || !segments.length) && (
        <Button
          variant="outline"
          className={lineButtonClass}
          onClick={choose(whole?.optionId ?? 'option_1_collapse_all_and_eliminate')}
        >
          <Swatch className="line-segment-collapse-all" />
          <span>
            <span className={wholeCount ? '@max-[10rem]:sr-only' : undefined}>Take all </span>
            {(wholeCount ?? 'of it') + ' for ' + (waived ? 'free' : 'a ring')}
          </span>
        </Button>
      )}
      {freeRangeGrid(parts, boardType, choose) ??
        parts.map((part, index) => (
          <Button
            key={`${part.optionId}-${index}`}
            variant="outline"
            className={lineButtonClass}
            onClick={choose(part.optionId)}
          >
            <Swatch className={PART_CLASS[Math.min(index, 2)]} />
            <span>
              <span className={part.positions?.length ? '@max-[10rem]:sr-only' : undefined}>
                Take{' '}
              </span>
              {`${count(part.positions?.length) ?? 'part of it'} for free`}
              {part.positions?.length
                ? ' (' + lineRange(part.positions, boardType) + ')'
                : parts.length > 1 && ` (part ${index + 1})`}
            </span>
          </Button>
        ))}
      {!segments.length && (
        <Button
          variant="outline"
          className={lineButtonClass}
          onClick={choose('option_2_min_collapse_no_elimination')}
        >
          Take part of it for free
        </Button>
      )}
    </div>
  );
}
