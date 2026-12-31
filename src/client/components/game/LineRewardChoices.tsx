import { lineRange } from '../../utils/lineRewardDisplay';
import { useLineRewardVisibility } from '../../hooks/useLineRewardVisibility';
import type { BoardType, LineRewardChoice } from '../../../shared/types/game';
import { useChoiceRevision } from '../../hooks/useChoiceRevision';
import { Button } from '../ui/Button';

export interface LineRewardChoicesProps {
  boardType: BoardType;
  choice: LineRewardChoice;
  waived?: boolean;
  onSelect: (optionId: string) => void;
}

/** Swatches repeat the outline each part of the line has on the board. */
const PART_CLASS = ['line-segment-min-1', 'line-segment-min-2', 'line-segment-min-3'];

function Swatch({ className }: { className: string }) {
  return <span aria-hidden="true" className={`choice-swatch ${className}`} />;
}

const count = (n: number | undefined) => (n ? `${n} ${n === 1 ? 'space' : 'spaces'}` : null);

/** The two ways to take a line that is longer than it needs to be. */
export function LineRewardChoices({
  boardType,
  choice,
  waived = false,
  onSelect,
}: LineRewardChoicesProps) {
  const choices = useLineRewardVisibility(choice);
  const revision = useChoiceRevision(choice);

  const segments = choice.segments ?? [];
  const whole = segments.find((segment) => segment.isCollapseAll);
  const parts = segments.filter((segment) => !segment.isCollapseAll);
  const wholeCount = count(whole?.positions?.length);

  return (
    <div
      ref={choices}
      tabIndex={-1}
      aria-description="Choose a button. One marker can belong to several options."
      key={boardType + '-' + revision + '-' + waived}
      className="grid w-full scroll-mb-2 gap-2 rounded-xl focus:outline-2 focus:outline-offset-2 focus:outline-current"
      role="group"
      aria-label="Ways to take this line"
    >
      {(whole || !segments.length) && (
        <Button
          variant="outline"
          className="justify-start! text-left"
          onClick={() => onSelect(whole?.optionId ?? 'option_1_collapse_all_and_eliminate')}
        >
          <Swatch className="line-segment-collapse-all" />
          {'Take all ' + (wholeCount ?? 'of it') + ' for ' + (waived ? 'free' : 'a ring')}
        </Button>
      )}
      {parts.map((part, index) => (
        <Button
          key={`${part.optionId}-${index}`}
          variant="outline"
          className="justify-start! text-left"
          onClick={() => onSelect(part.optionId)}
        >
          <Swatch className={PART_CLASS[Math.min(index, 2)]} />
          {`Take ${count(part.positions?.length) ?? 'part of it'} for free`}
          {part.positions?.length
            ? ' (' + lineRange(part.positions, boardType) + ')'
            : parts.length > 1 && ` (part ${index + 1})`}
        </Button>
      ))}
      {!segments.length && (
        <Button
          variant="outline"
          className="justify-start! text-left"
          onClick={() => onSelect('option_2_min_collapse_no_elimination')}
        >
          Take part of it for free
        </Button>
      )}
    </div>
  );
}
