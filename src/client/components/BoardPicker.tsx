import { useId } from 'react';
import { BOARD_CONFIGS, type BoardType } from '../../shared/types/game';

/** Board names and one line about each, in the order a new player should meet them. */
export const BOARD_CHOICES: ReadonlyArray<{ value: BoardType; name: string; note: string }> = [
  { value: 'square8', name: 'Small square', note: 'A good first board' },
  { value: 'hex8', name: 'Small hex', note: 'Six directions, quick games' },
  { value: 'square19', name: 'Large square', note: 'A long game' },
  { value: 'hexagonal', name: 'Large hex', note: 'The longest game' },
];

function spacesPath(board: BoardType): string {
  if (board === 'square8' || board === 'square19') {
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

export function BoardThumb({ board, className }: { board: BoardType; className?: string }) {
  return (
    <svg viewBox="0 0 100 100" className={className} aria-hidden="true">
      <path d={PATHS[board]} fill="var(--color-plan, var(--color-wood))" />
    </svg>
  );
}

export function BoardPicker({
  value,
  onChange,
}: {
  value: BoardType;
  onChange: (board: BoardType) => void;
}) {
  const name = useId();
  return (
    <fieldset className="min-w-0">
      <legend className="mb-3 font-display text-xl font-bold">Board</legend>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {BOARD_CHOICES.map((board) => (
          <label key={board.value} className="choice flex flex-col gap-3 p-3">
            <input
              type="radio"
              name={name}
              value={board.value}
              checked={value === board.value}
              onChange={() => onChange(board.value)}
              className="sr-only"
            />
            <BoardThumb board={board.value} className="h-20 w-20 self-center sm:h-24 sm:w-24" />
            <span>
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
