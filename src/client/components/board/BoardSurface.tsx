import React, { useId, useMemo } from 'react';
import { isFlatLook, useLook, type Look } from '../../contexts/ThemeContext';
import type { ColorVisionMode } from '../../utils/playerTheme';
import { HEX_ROW, SLAB_EDGE, neighbourLines, type BoardLayout } from './geometry';
import { HexSpaceArt, SquareSpaceArt } from './pieces';

export const viewBoxOf = ({ view }: BoardLayout): string =>
  `${view.x} ${view.y} ${view.width} ${view.height}`;

const SLAB_CORNERS: Record<Look, number> = {
  tabletop: 26,
  approachable: 40,
  poster: 0,
  chart: 0,
  notebook: 16,
  lattice: 0,
  original: 12,
};

/** The slab the spaces are cut into, lying on the table. */
function Slab({ layout }: { layout: BoardLayout }) {
  const look = useLook();
  const flat = isFlatLook(look);
  const wood = `wood-${useId()}`;
  const face = `url(#${CSS_SAFE(wood)})`;
  const shape = (dy: number, fill: string, opacity = 1) => {
    if (layout.hex) {
      const rx = layout.extent * 100 + 112;
      const ry = (layout.extent * HEX_ROW + 62) / Math.sin(Math.PI / 3);
      const points = Array.from({ length: 6 }, (_, i) => {
        const a = (Math.PI / 3) * i;
        return `${(Math.cos(a) * rx).toFixed(1)},${(Math.sin(a) * ry + dy).toFixed(1)}`;
      }).join(' ');
      return (
        <polygon
          points={points}
          fill={fill}
          stroke={fill}
          strokeWidth={30}
          strokeLinejoin="round"
          opacity={opacity}
        />
      );
    }
    const { frame, extent } = layout;
    const side = extent * 100 + frame * 2;
    return (
      <rect
        x={-50 - frame}
        y={-50 - frame + dy}
        width={side}
        height={side}
        rx={SLAB_CORNERS[look]}
        fill={fill}
        opacity={opacity}
      />
    );
  };
  return (
    <>
      <defs>
        <linearGradient id={CSS_SAFE(wood)} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--color-wood-light)" />
          <stop offset="1" stopColor="var(--color-wood-deep)" />
        </linearGradient>
      </defs>
      {!flat && shape(SLAB_EDGE + 12, '#1a0d16', look === 'approachable' ? 0.22 : 0.45)}
      {!flat && shape(SLAB_EDGE, 'var(--color-wood-edge)')}
      {shape(0, face)}
    </>
  );
}

/** useId puts characters in its result that a url(#…) reference cannot hold. */
const CSS_SAFE = (id: string) => id.replace(/[^\w-]/g, '');

/** The heavier points that help the eye count, as on a Go board. */
function isStarPoint({ hex, extent }: BoardLayout, { x, y }: { x: number; y: number }): boolean {
  if (hex) return x === 0 && y === 0;
  const near = extent > 10 ? 3 : 2;
  const middle = (extent - 1) / 2;
  return [x, y].every((n) => n === near || n === middle || n === extent - 1 - near);
}

export interface EdgeLabels {
  files: string[];
  ranks: string[];
}

export interface BoardSurfaceProps {
  layout: BoardLayout;
  /** Claimed spaces and who holds them. */
  owners: ReadonlyMap<string, number>;
  mode: ColorVisionMode;
  showLines: boolean;
  edgeLabels?: EdgeLabels | undefined;
  /** Left joins right and top joins bottom: the frame shows it with arrows. */
  joined?: boolean | undefined;
}

/** Arrows on the frame, out over every edge: what leaves here comes in on the other side. */
function JoinedEdges({ layout: { extent, frame } }: { layout: BoardLayout }) {
  const middle = (extent - 1) * 50;
  const out = extent * 50 + frame / 2;
  const size = frame * 0.3;
  return (
    <g
      data-testid="joined-edges"
      fill="none"
      stroke="var(--color-on-wood)"
      strokeWidth={5}
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {[0, 90, 180, 270].flatMap((turn) =>
        Array.from({ length: extent - 1 }, (_, i) => {
          const along = (i + 1 - extent / 2) * 100;
          return (
            <path
              key={`${turn}.${i}`}
              d={`M${along - size} ${size / 2 - out}l${size} ${-size}l${size} ${size}`}
              transform={`translate(${middle} ${middle}) rotate(${turn})`}
            />
          );
        })
      )}
    </g>
  );
}

/** Everything under the pieces: the slab, the spaces, claimed ground and labels. */
export const BoardSurface = React.memo(
  function BoardSurface({
    layout,
    owners,
    mode,
    showLines,
    edgeLabels,
    joined,
  }: BoardSurfaceProps) {
    // Lattice has no spaces to see, only points, so it always shows the ways between them.
    // Asking for the lines makes them stronger there.
    const lattice = useLook() === 'lattice';
    const lines = useMemo(
      () => (showLines || lattice ? neighbourLines(layout) : []),
      [showLines, lattice, layout]
    );
    const Space = layout.hex ? HexSpaceArt : SquareSpaceArt;
    const last = (layout.extent - 1) * 100;
    const labelSize = layout.extent > 10 ? 46 : 27;

    return (
      <svg
        viewBox={viewBoxOf(layout)}
        className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
        aria-hidden="true"
        data-testid="board-surface"
      >
        {lattice ? (
          <g stroke="var(--color-ink)" data-testid="lattice-lines">
            {lines.map(({ key, from, to }) => {
              const slanting = !layout.hex && from.x !== to.x && from.y !== to.y;
              const rim =
                !layout.hex &&
                ((from.x === to.x && (from.x === 0 || from.x === last)) ||
                  (from.y === to.y && (from.y === 0 || from.y === last)));
              return (
                <line
                  key={key}
                  x1={from.x}
                  y1={from.y}
                  x2={to.x}
                  y2={to.y}
                  strokeWidth={rim ? 4 : slanting && !showLines ? 1.5 : 2}
                  opacity={rim ? 0.75 : showLines ? 0.6 : slanting ? 0.14 : 0.4}
                />
              );
            })}
            {layout.spaces
              .filter(({ key, position }) => isStarPoint(layout, position) && !owners.has(key))
              .map(({ key, x, y }) => (
                <circle key={key} cx={x} cy={y} r={8} fill="var(--color-ink)" stroke="none" />
              ))}
          </g>
        ) : (
          <Slab layout={layout} />
        )}
        {layout.spaces.map(({ key, position, x, y }) => (
          <Space
            key={key}
            x={x}
            y={y}
            owner={owners.get(key)}
            mode={mode}
            dark={!layout.hex && (position.x + position.y) % 2 === 0}
          />
        ))}
        {edgeLabels && !layout.hex && (
          <g
            fill="var(--color-on-wood)"
            fontFamily="var(--font-display)"
            fontSize={labelSize}
            fontWeight={600}
            textAnchor="middle"
          >
            {edgeLabels.files.map((file, i) => (
              <text
                key={file}
                data-coordinate="file"
                x={i * 100}
                y={last + 50 + layout.frame / 2 + labelSize * 0.34}
              >
                {file}
              </text>
            ))}
            {edgeLabels.ranks.map((rank, i) => (
              <text
                key={rank}
                data-coordinate="rank"
                x={-50 - layout.frame / 2}
                y={i * 100 + labelSize * 0.34}
              >
                {rank}
              </text>
            ))}
          </g>
        )}
        {joined && <JoinedEdges layout={layout} />}
        {showLines && !lattice && (
          <g
            data-testid="movement-grid"
            stroke="var(--color-grid, var(--color-on-wood))"
            opacity={0.38}
          >
            {lines.map(({ key, from, to }) => (
              <line key={key} x1={from.x} y1={from.y} x2={to.x} y2={to.y} strokeWidth={3} />
            ))}
            {layout.spaces.map(({ key, x, y }) => (
              <circle
                key={key}
                cx={x}
                cy={y}
                r={5}
                fill="var(--color-grid, var(--color-on-wood))"
                stroke="none"
              />
            ))}
          </g>
        )}
      </svg>
    );
  },
  // Hosts copy the board on every update, so compare what is actually drawn.
  (a, b) =>
    a.layout === b.layout &&
    a.mode === b.mode &&
    a.showLines === b.showLines &&
    a.edgeLabels === b.edgeLabels &&
    a.joined === b.joined &&
    a.owners.size === b.owners.size &&
    Array.from(a.owners).every(([key, player]) => b.owners.get(key) === player)
);
