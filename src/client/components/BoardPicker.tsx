import { useId } from 'react';
import { useLook } from '../contexts/ThemeContext';
import { isPracticeOnlyBoard } from '../../shared/engine/standardRules';
import { BOARD_CONFIGS, isSquareBoard, type BoardType } from '../../shared/types/game';

/** Board names and one line about each, in the order a new player should meet them. */
export const BOARD_CHOICES: ReadonlyArray<{ value: BoardType; name: string; note: string }> = [
  { value: 'square8', name: 'Small square', note: 'A good first board' },
  { value: 'hex8', name: 'Small hex', note: 'Six directions, quick games' },
  { value: 'square19', name: 'Large square', note: 'A long game' },
  { value: 'hexagonal', name: 'Large hex', note: 'The longest game' },
  {
    value: 'square10',
    name: 'Medium square',
    note: 'Still being tested. Only the simple computer plays it, and games are not saved',
  },
];

function spacesPath(board: BoardType): string {
  if (isSquareBoard(board)) {
    const n = BOARD_CONFIGS[board].size;
    const step = 100 / n;
    const w = step * 0.84;
    let d = '';
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const left = (x + 0.08) * step;
        const top = (y + 0.08) * step;
        d += `M${left.toFixed(1)} ${top.toFixed(1)}h${w.toFixed(1)}v${w.toFixed(1)}h-${w.toFixed(1)}z`;
      }
    }
    return d;
  }
  const radius = (BOARD_CONFIGS[board].size - 1) / 2;
  const width = 100 / (2 * radius + 1);
  const r = (width / Math.sqrt(3)) * 0.9;
  let d = '';
  for (let row = -radius; row <= radius; row++) {
    for (let q = Math.max(-radius, -radius - row); q <= Math.min(radius, radius - row); q++) {
      const x = 50 + (q + row / 2) * width;
      const y = 50 + row * width * (Math.sqrt(3) / 2);
      for (let i = 0; i < 6; i++) {
        const a = (Math.PI / 3) * i + Math.PI / 6;
        d += `${i ? 'L' : 'M'}${(x + r * Math.cos(a)).toFixed(1)} ${(y + r * Math.sin(a)).toFixed(1)}`;
      }
      d += 'z';
    }
  }
  return d;
}

const PATHS = Object.fromEntries(
  BOARD_CHOICES.map(({ value }) => [value, spacesPath(value)])
) as Record<BoardType, string>;

/** The same boards as points on lines, for the look that has no spaces. */
function latticePaths(board: BoardType) {
  const square = isSquareBoard(board);
  const size = BOARD_CONFIGS[board].size;
  const step = 100 / size;
  let points = '';
  let rows = '';
  for (let row = 0; row < size; row++) {
    const off = row - (size - 1) / 2;
    const count = square ? size : size - Math.abs(off);
    const y = 50 + off * step * (square ? 1 : Math.sqrt(3) / 2);
    const left = 50 - ((count - 1) / 2) * step;
    rows += `M${left.toFixed(2)} ${y.toFixed(2)}h${((count - 1) * step).toFixed(2)}`;
    for (let i = 0; i < count; i++) points += `M${(left + i * step).toFixed(2)} ${y.toFixed(2)}h0`;
  }
  return { points, rows, step, turns: square ? [0, 90] : [0, 60, 120] };
}

function LatticeThumb({ board }: { board: BoardType }) {
  const { points, rows, step, turns } = latticePaths(board);
  return (
    <g fill="none" stroke="var(--color-ink)">
      {turns.map((turn) => (
        <path
          key={turn}
          d={rows}
          transform={`rotate(${turn} 50 50)`}
          strokeWidth={0.6}
          opacity={0.45}
        />
      ))}
      <path d={points} strokeWidth={step * 0.34} strokeLinecap="round" />
    </g>
  );
}

export function BoardThumb({ board, className }: { board: BoardType; className?: string }) {
  const lattice = useLook() === 'lattice';
  return (
    <svg viewBox="0 0 100 100" className={className} aria-hidden="true">
      {lattice ? (
        <LatticeThumb board={board} />
      ) : (
        <path d={PATHS[board]} fill="var(--color-plan, var(--color-wood))" />
      )}
    </svg>
  );
}

export function BoardPicker({
  value,
  online = false,
  onChange,
}: {
  value: BoardType;
  /** Online games do not have every board. */
  online?: boolean;
  onChange: (board: BoardType) => void;
}) {
  const name = useId();
  const boards = BOARD_CHOICES.filter(({ value }) => !online || !isPracticeOnlyBoard(value));
  return (
    <fieldset className="@container min-w-0">
      <legend className="mb-3 font-display text-xl font-bold">Board</legend>
      {/* Leave room for the drawing and its label when the player enlarges the text. */}
      <div
        className={`grid grid-cols-1 gap-3 @min-[17rem]:grid-cols-2 ${online ? 'lg:@min-[37rem]:grid-cols-4' : 'lg:@min-[46rem]:grid-cols-5'}`}
      >
        {boards.map((board) => (
          <label key={board.value} className="choice flex flex-col gap-3 p-3">
            <input
              type="radio"
              name={name}
              value={board.value}
              checked={value === board.value}
              onChange={() => onChange(board.value)}
              className="sr-only"
            />
            <BoardThumb
              board={board.value}
              className="h-20 w-20 max-w-full self-center sm:h-24 sm:w-24 @max-[17rem]:size-14"
            />
            <span className="wrap-anywhere">
              <span className="block font-bold">{board.name}</span>
              <span className="block text-sm text-soft">
                {BOARD_CONFIGS[board.value].totalSpaces} spaces. {board.note}.
              </span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
