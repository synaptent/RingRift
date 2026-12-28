import { LastMoveTrace } from '../board/BoardPaths';
import { BoardSurface, viewBoxOf } from '../board/BoardSurface';
import { createBoardLayout } from '../board/geometry';
import { MarkerArt, StackArt } from '../board/pieces';

/** A game for two on the 8×8 board, some way in, drawn by the parts that draw a real one. */
const LAYOUT = createBoardLayout('square8', 8);

/** Stacks list their rings top first. */
const STACKS: ReadonlyArray<[number, number, number[]]> = [
  [3, 0, [2]],
  [1, 2, [2, 2, 1, 1]],
  [0, 4, [1]],
  [5, 4, [1, 1, 2]],
  [4, 6, [1, 2]],
  [6, 6, [2, 2]],
];
const MARKERS: ReadonlyArray<[number, number, number]> = [
  [2, 1, 1],
  [4, 1, 2],
  [5, 2, 2],
  [2, 3, 2],
  [6, 3, 2],
  [5, 7, 1],
  [7, 5, 1],
];
const GROUND: ReadonlyMap<string, number> = new Map([
  ...['0,7', '1,6', '2,5', '3,4'].map((key): [string, number] => [key, 1]),
  ...['5,0', '6,0', '7,0', '6,1', '7,1', '7,2'].map((key): [string, number] => [key, 2]),
]);
/** The stack of three has just moved three spaces, and left its marker where it stood. */
const LAST_MOVE = [
  { x: 2, y: 1 },
  { x: 5, y: 4 },
];

export function HeroBoardIllustration({ className }: { className?: string }) {
  const { view } = LAYOUT;
  return (
    <div className={className} aria-hidden="true">
      <div className="relative" style={{ aspectRatio: `${view.width} / ${view.height}` }}>
        <BoardSurface layout={LAYOUT} owners={GROUND} mode="normal" showLines={false} />
        <LastMoveTrace layout={LAYOUT} path={LAST_MOVE} />
        <svg viewBox={viewBoxOf(LAYOUT)} className="absolute inset-0 h-full w-full">
          {MARKERS.map(([x, y, player]) => (
            <MarkerArt key={`${x},${y}`} x={x * 100} y={y * 100} player={player} />
          ))}
          {STACKS.map(([x, y, rings]) => (
            <StackArt key={`${x},${y}`} x={x * 100} y={y * 100} rings={rings} />
          ))}
        </svg>
      </div>
    </div>
  );
}
