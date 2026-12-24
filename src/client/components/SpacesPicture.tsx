import type { Position } from '../../shared/types/game';

const HEX_ROW = Math.sqrt(3) / 2;

/** Where a space is drawn, with one space being one unit wide. */
const place = ({ x, y, z }: Position) =>
  z === undefined ? { left: x, top: y } : { left: y + x / 2, top: x * HEX_ROW };

export const samePlace = (a: Position, b: Position) => a.x === b.x && a.y === b.y;

/** The spaces of one area or line, among those of all the ones on offer. */
export function SpacesPicture({ spaces, all }: { spaces: Position[]; all: Position[] }) {
  const places = all.map(place);
  const left = Math.min(...places.map((p) => p.left));
  const top = Math.min(...places.map((p) => p.top));
  const width = Math.max(...places.map((p) => p.left)) - left + 1;
  const height = Math.max(...places.map((p) => p.top)) - top + 1;

  return (
    <svg
      viewBox={`${left} ${top} ${width} ${height}`}
      className="h-14 w-20 shrink-0"
      aria-hidden="true"
      data-testid="spaces-picture"
    >
      {all.map((space) => {
        const at = place(space);
        const marked = spaces.some((s) => samePlace(s, space));
        return (
          <rect
            key={`${space.x},${space.y}`}
            x={at.left + 0.06}
            y={at.top + 0.06}
            width={0.88}
            height={space.z === undefined ? 0.88 : HEX_ROW - 0.06}
            rx={space.z === undefined ? 0.12 : 0.4}
            className={marked ? 'fill-accent' : 'fill-track'}
            data-marked={marked || undefined}
          />
        );
      })}
    </svg>
  );
}

/** Every space once. */
export const eachSpaceOnce = (lists: (Position[] | undefined)[]): Position[] =>
  lists
    .flatMap((list) => list ?? [])
    .filter((space, index, all) => all.findIndex((s) => samePlace(s, space)) === index);
