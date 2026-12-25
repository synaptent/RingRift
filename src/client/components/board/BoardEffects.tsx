import { useLayoutEffect, useEffect, useRef, useState, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { positionToString } from '../../../shared/types/game';
import type { BoardClaim, BoardDeparture } from '../../utils/boardPlayback';
import type { ColorVisionMode } from '../../utils/playerTheme';
import { viewBoxOf } from './BoardSurface';
import { hexPoints } from './pieceShapes';
import type { BoardLayout } from './geometry';
import { HexSpaceArt, SquareSpaceArt, StackArt } from './pieces';

/** When a space of a claim starts to fill, counted from the start of the claim. */
export const fillDelay = (claim: BoardClaim, index: number) =>
  claim.highlightMs + claim.cellMs * index;

/** An area being claimed: first the whole of it is marked, then it fills space by space. */
export function ClaimFill({
  layout,
  claim,
  mode,
}: {
  layout: BoardLayout;
  claim: BoardClaim;
  mode: ColorVisionMode;
}) {
  const Space = layout.hex ? HexSpaceArt : SquareSpaceArt;
  const cells = claim.cells.flatMap((cell) => layout.byKey.get(positionToString(cell)) ?? []);
  return (
    <svg
      viewBox={viewBoxOf(layout)}
      className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
      aria-hidden="true"
      data-testid="claim-fill"
    >
      <g className="claim-area" style={{ animationDuration: `${claim.highlightMs}ms` }}>
        {cells.map(({ key, x, y }) =>
          layout.hex ? (
            <polygon key={key} points={hexPoints(x, y, 53)} />
          ) : (
            <rect key={key} x={x - 47} y={y - 47} width={94} height={94} rx={7} />
          )
        )}
      </g>
      {cells.map(({ key, x, y }, i) => (
        <g
          key={key}
          className="claim-space"
          style={{
            animationDelay: `${fillDelay(claim, i)}ms`,
            transformOrigin: `${x}px ${y}px`,
          }}
        >
          <Space x={x} y={y} owner={claim.player} mode={mode} dark={false} />
        </g>
      ))}
    </svg>
  );
}

interface Flight {
  color: number;
  size: number;
  from: { x: number; y: number };
  /** The total it adds to, or nowhere in particular when that is not on the page. */
  to: { x: number; y: number } | null;
}

const middleOf = (element: Element) => {
  const { left, top, width, height } = element.getBoundingClientRect();
  return { x: left + width / 2, y: top + height / 2, size: width };
};

/** Rings that are out: each lifts off its space and travels to its player's total. */
export function LeavingRings({
  board,
  departure,
  mode,
}: {
  board: RefObject<HTMLElement | null>;
  departure: BoardDeparture;
  mode: ColorVisionMode;
}) {
  const [flights, setFlights] = useState<Flight[]>([]);
  const pieces = useRef<(HTMLDivElement | null)[]>([]);
  // One departure per mount: the parent gives each its own key.
  const { rings, staggerMs, flightMs } = useRef(departure).current;

  useLayoutEffect(() => {
    setFlights(
      rings.flatMap(({ from, color, creditedTo }) => {
        const space = board.current?.querySelector(
          `[data-x="${from.x}"][data-y="${from.y}"]${from.z === undefined ? '' : `[data-z="${from.z}"]`}`
        );
        if (!space) return [];
        const { size, ...start } = middleOf(space);
        const total = document.querySelector(`[data-rings-out="${creditedTo}"]`);
        return { color, size, from: start, to: total && middleOf(total) };
      })
    );
  }, [board, rings]);

  useEffect(() => {
    if (flights.length === 0) return;
    let frame = 0;
    let began: number | undefined;
    const step = (now: number) => {
      began ??= now;
      const elapsed = now - began;
      flights.forEach(({ from, to, size }, i) => {
        const t = Math.min(1, Math.max(0, (elapsed - i * staggerMs) / flightMs));
        // Up off the board first, so it is clear which ring goes, then across.
        const lift = Math.min(1, t / 0.25);
        const across = Math.max(0, (t - 0.25) / 0.75);
        const eased = across * across * (3 - 2 * across);
        const x = to ? from.x + (to.x - from.x) * eased : from.x;
        const y =
          (to ? from.y + (to.y - from.y) * eased : from.y - size * 1.5 * eased) -
          size * 0.3 * lift * (1 - eased);
        const scale = 1 + 0.25 * lift - (to ? 0.75 : 0) * eased;
        const piece = pieces.current[i];
        if (!piece) return;
        piece.style.transform = `translate(${x - size / 2}px, ${y - size / 2}px) scale(${scale})`;
        piece.style.opacity = String(t < 0.9 ? 1 : (1 - t) * 10);
      });
      if (elapsed < staggerMs * (flights.length - 1) + flightMs) {
        frame = requestAnimationFrame(step);
      }
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [flights, staggerMs, flightMs]);

  return createPortal(
    <div className="leaving-rings" aria-hidden="true" data-testid="leaving-rings">
      {flights.map(({ color, size, from }, i) => (
        <div
          key={i}
          ref={(piece) => {
            pieces.current[i] = piece;
          }}
          style={{
            width: size,
            height: size,
            // The first ring to go lies on top.
            zIndex: flights.length - i,
            transform: `translate(${from.x - size / 2}px, ${from.y - size / 2}px)`,
          }}
        >
          <svg viewBox="-50 -50 100 100" className="board-space-art">
            <StackArt rings={[color]} mode={mode} showHeight={false} />
          </svg>
        </div>
      ))}
    </div>,
    document.body
  );
}
