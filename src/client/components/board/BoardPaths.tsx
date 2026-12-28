import React, { useEffect, useRef } from 'react';
import { positionToString } from '../../../shared/types/game';
import { isFlatLook, useLook } from '../../contexts/ThemeContext';
import type { ColorVisionMode } from '../../utils/playerTheme';
import { legLines, type BoardLayout, type PathStep, type Point } from './geometry';
import { viewBoxOf } from './BoardSurface';
import { MarkerArt, StackArt } from './pieces';

const OVERLAY = 'pointer-events-none absolute inset-0 h-full w-full overflow-visible';

const placesOf = (layout: BoardLayout, path: readonly PathStep[]) =>
  path.flatMap((step) => {
    const place = layout.byKey.get(positionToString(step));
    return place ? [{ ...place, by: step.by }] : [];
  });

/** Each leg of a path as the lines it is drawn with. */
const legsOf = (layout: BoardLayout, places: ReturnType<typeof placesOf>) =>
  places.slice(1).map((to, i) => legLines(layout, places[i], to, to.by));

/** Lines that touch joined up: one stroke, and one more for every edge crossed. */
const strokesOf = (legs: Array<Array<[Point, Point]>>) =>
  legs.flat().reduce<Point[][]>((strokes, [from, to]) => {
    const last = strokes[strokes.length - 1];
    const end = last?.[last.length - 1];
    if (end && end.x === from.x && end.y === from.y) last.push(to);
    else strokes.push([from, to]);
    return strokes;
  }, []);

const lengthOf = ([from, to]: [Point, Point]) => Math.hypot(to.x - from.x, to.y - from.y);

/** The point a share of the way along a leg. */
function pointOn(leg: Array<[Point, Point]>, share: number): Point {
  let left = share * leg.reduce((sum, line) => sum + lengthOf(line), 0);
  for (const line of leg) {
    const length = lengthOf(line);
    const [from, to] = line;
    if (left <= length && length > 0) {
      const t = left / length;
      return { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t };
    }
    left -= length;
  }
  return leg[leg.length - 1][1];
}

/** Where the last move came from and went, left on the board until the next one. */
export function LastMoveTrace({
  layout,
  path,
}: {
  layout: BoardLayout;
  path: readonly PathStep[];
}) {
  const flat = isFlatLook(useLook());
  const places = placesOf(layout, path);
  const end = places[places.length - 1];
  if (!end) return null;
  return (
    <svg
      viewBox={viewBoxOf(layout)}
      className={OVERLAY}
      aria-hidden="true"
      data-testid="last-move-trace"
    >
      <g fill="none" stroke="var(--color-mark)" opacity={0.62}>
        {places.length > 1 && (
          <>
            {strokesOf(legsOf(layout, places)).map((stroke, i) => (
              <polyline
                key={i}
                points={stroke.map(({ x, y }) => `${x},${y}`).join(' ')}
                strokeWidth={7}
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeDasharray="2 20"
              />
            ))}
            <circle cx={places[0].x} cy={places[0].y} r={24} strokeWidth={5} />
          </>
        )}
        {flat ? (
          <circle cx={end.x} cy={end.y} r={48} strokeWidth={5} />
        ) : (
          <ellipse cx={end.x} cy={end.y + 20} rx={45} ry={25} strokeWidth={5} />
        )}
      </g>
    </svg>
  );
}

/** Arrows for the jumps already made in a chain. */
export function ChainPath({ layout, path }: { layout: BoardLayout; path: readonly PathStep[] }) {
  const places = placesOf(layout, path);
  if (places.length < 2) return null;
  const current = places[places.length - 1];
  return (
    <svg
      viewBox={viewBoxOf(layout)}
      className={OVERLAY}
      aria-hidden="true"
      data-testid="chain-capture-path"
    >
      <defs>
        <marker
          id="chain-capture-arrow"
          markerWidth={30}
          markerHeight={30}
          refX={26}
          refY={15}
          orient="auto"
          markerUnits="userSpaceOnUse"
        >
          <path d="M2 3L28 15L2 27z" fill="var(--color-mark)" />
        </marker>
      </defs>
      {legsOf(layout, places).flatMap((leg, i) =>
        leg.map(([from, to], part) => {
          const arrives = part === leg.length - 1;
          const stop = arrives ? 1 - 30 / (lengthOf([from, to]) || 1) : 1;
          // A chain may cross the same spaces twice, so the hop number keeps keys apart.
          return (
            <line
              key={`${i}.${part}`}
              x1={from.x}
              y1={from.y}
              x2={from.x + (to.x - from.x) * stop}
              y2={from.y + (to.y - from.y) * stop}
              stroke="var(--color-mark)"
              strokeWidth={8}
              strokeLinecap="round"
              opacity={0.55 + ((i + 1) / places.length) * 0.45}
              markerEnd={arrives ? 'url(#chain-capture-arrow)' : undefined}
            />
          );
        })
      )}
      {places.slice(0, -1).map((place, i) => (
        <circle
          key={i}
          cx={place.x}
          cy={place.y}
          r={24}
          fill="none"
          stroke="var(--color-mark)"
          strokeWidth={5}
          opacity={0.6}
        />
      ))}
      <circle
        cx={current.x}
        cy={current.y}
        r={46}
        fill="none"
        stroke="var(--color-mark)"
        strokeWidth={7}
      />
    </svg>
  );
}

export const HOP_MS = 420;
/** How long after its due time a stack is put in place without the slide. */
const LATE_MS = 200;

/** The stack that just moved, carried along its path before it settles. A marker can move too. */
export function MovingStack({
  layout,
  path,
  rings,
  marker,
  hopMs = HOP_MS,
  mode,
  onArrive,
}: {
  layout: BoardLayout;
  path: readonly PathStep[];
  rings: readonly number[];
  /** The player whose marker moves, when it is not a stack. */
  marker?: number | undefined;
  /** Time for each leg of the path. */
  hopMs?: number | undefined;
  mode: ColorVisionMode;
  onArrive: () => void;
}) {
  const carried = useRef<SVGGElement>(null);
  const arrive = useRef(onArrive);
  arrive.current = onArrive;
  // The path belongs to one move. The parent mounts a new carrier for the next one.
  const places = useRef(placesOf(layout, path)).current;
  const legs = useRef(legsOf(layout, places)).current;
  const hop = useRef(hopMs).current;

  useEffect(() => {
    if (places.length < 2) {
      arrive.current();
      return;
    }
    let frame = 0;
    let began: number | undefined;
    const step = (now: number) => {
      began ??= now;
      const travelled = Math.min((now - began) / hop, places.length - 1);
      const leg = Math.min(Math.floor(travelled), places.length - 2);
      const t = travelled - leg;
      // Slow at both ends, so the eye can find the stack before it is on its way.
      const eased = t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) ** 2;
      const { x, y } = pointOn(legs[leg], eased);
      const lift = Math.sin(Math.PI * eased) * 22;
      carried.current?.setAttribute('transform', `translate(${x} ${y - lift})`);
      if (travelled < places.length - 1) frame = requestAnimationFrame(step);
      else arrive.current();
    };
    frame = requestAnimationFrame(step);
    // A browser may stop drawing frames for a page it thinks nobody is looking at.
    // Until the stack arrives the board shows it where it no longer is, so it always does.
    const late = setTimeout(() => arrive.current(), (places.length - 1) * hop + LATE_MS);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(late);
    };
  }, [places, legs, hop]);

  if (places.length < 2) return null;
  return (
    <svg
      viewBox={viewBoxOf(layout)}
      className={OVERLAY}
      aria-hidden="true"
      data-testid="moving-stack"
    >
      <g ref={carried} transform={`translate(${places[0].x} ${places[0].y})`}>
        {marker === undefined ? (
          <StackArt rings={rings} mode={mode} />
        ) : (
          <MarkerArt player={marker} mode={mode} />
        )}
      </g>
    </svg>
  );
}
