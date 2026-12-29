import type { ColorVisionMode } from '../../utils/playerTheme';
import { FOOT, pieceColors } from './pieceShapes';

/**
 * Lattice: the game as points joined by lines, with nothing under them. Rings are circles
 * round a point, a marker is one square pixel on it, and claimed ground is a field of them.
 * The page is gray, as wood is in a photograph of a Go board, so that black and white are
 * both solid on it. Units are those of pieces.tsx.
 */

interface LatticeProps {
  x: number;
  y: number;
  mode?: ColorVisionMode | undefined;
}

const INK = 'var(--color-ink)';
const PAGE = 'var(--color-ground)';
/** The thin line round a player's shapes: light on black ones, dark on white ones. */
const edge = (player: number) => `var(--color-edge-${player}, ${INK})`;
const MAX_BANDS = 8;
const OUTER = 41;

/** One ring: its edge, then the player's shade, so that a thin line runs along both sides. */
function Band({
  x,
  y,
  r,
  width,
  player,
  mode,
}: LatticeProps & { r: number; width: number; player: number }) {
  const line = Math.min(2, width / 5);
  return (
    <g fill="none">
      <circle cx={x} cy={y} r={r} stroke={edge(player)} strokeWidth={width} />
      <circle
        cx={x}
        cy={y}
        r={r}
        stroke={pieceColors(player, mode).face}
        strokeWidth={width - 2 * line}
      />
      {player === 4 && (
        <circle
          cx={x}
          cy={y}
          r={r}
          stroke={edge(player)}
          strokeWidth={width - line}
          strokeDasharray="2.5 7"
        />
      )}
    </g>
  );
}

export function LatticeStack({
  x,
  y,
  mode,
  rings,
  showHeight,
}: LatticeProps & { rings: readonly number[]; showHeight: boolean }) {
  const bands = rings.slice(0, MAX_BANDS);
  const top = pieceColors(rings[0], mode);
  const tall = showHeight && rings.length > 1;
  const pitch = Math.min(19, (OUTER - 15) / bands.length);
  return (
    <g>
      <circle cx={x} cy={y} r={OUTER + 4} fill={PAGE} />
      {bands.map((player, i) => (
        <Band
          key={i}
          x={x}
          y={y}
          r={OUTER - i * pitch - pitch / 2}
          width={pitch - 1.5}
          player={player}
          mode={mode}
        />
      ))}
      {tall ? (
        <>
          <circle
            cx={x}
            cy={y}
            r={15}
            fill={top.face}
            stroke={edge(rings[0] ?? 1)}
            strokeWidth={2}
          />
          <text
            x={x}
            y={y + 7}
            textAnchor="middle"
            fontFamily="var(--font-display)"
            fontWeight={700}
            fontSize={rings.length > 9 ? 17 : 21}
            fill={top.on}
          >
            {rings.length}
          </text>
        </>
      ) : (
        <circle cx={x} cy={y} r={4} fill={INK} />
      )}
    </g>
  );
}

/** Square pixels round their centers, as one shape: a large board can hold thousands. */
function Pixels({
  at,
  mode,
  player,
  size,
  line,
}: {
  at: ReadonlyArray<readonly [number, number]>;
  mode?: ColorVisionMode | undefined;
  player: number;
  size: number;
  line: number;
}) {
  const corners = at.map(([x, y]) => `M${x - size / 2} ${y - size / 2}`);
  return (
    <g stroke={edge(player)} strokeWidth={line}>
      <path
        d={corners.map((corner) => `${corner}h${size}v${size}h${-size}z`).join('')}
        fill={pieceColors(player, mode).face}
      />
      {player === 4 && (
        <path
          d={corners
            .map((corner) => `${corner}l${size} ${size}m0 ${-size}l${-size} ${size}`)
            .join('')}
        />
      )}
    </g>
  );
}

export function LatticeMarker({ x, y, mode, player }: LatticeProps & { player: number }) {
  return (
    <g>
      <circle cx={x} cy={y} r={20} fill={PAGE} />
      <Pixels at={[[x, y]]} mode={mode} player={player} size={22} line={3} />
    </g>
  );
}

/** Where the pixels of a claimed point lie. Neighbouring points continue the same field. */
const SQUARE_FIELD = [-37.5, -12.5, 12.5, 37.5].flatMap((dy) =>
  [-37.5, -12.5, 12.5, 37.5].map((dx): [number, number] => [dx, dy])
);
const HEX_FIELD = [-2, -1, 0, 1, 2].flatMap((row) =>
  Array.from({ length: 5 - Math.abs(row) }, (_, i): [number, number] => [
    (i - (4 - Math.abs(row)) / 2) * 21,
    row * 18.2,
  ])
);

export function LatticeSpace({
  x,
  y,
  mode,
  owner,
  hex,
}: LatticeProps & { owner?: number | undefined; hex: boolean }) {
  if (!owner) return <circle cx={x} cy={y} r={4.5} fill={INK} opacity={0.55} />;
  return (
    <Pixels
      at={(hex ? HEX_FIELD : SQUARE_FIELD).map(([dx, dy]) => [x + dx, y + dy])}
      mode={mode}
      player={owner}
      size={hex ? 13 : 16}
      line={1.5}
    />
  );
}

/** Dotted circles say where to go: small for an empty point, wide round a marker or a stack. */
export function LatticeTarget({
  kind,
  solid,
}: {
  kind: 'open' | 'free' | 'marker' | 'stack';
  solid: boolean;
}) {
  if (kind === 'open') return <circle r={9} fill={INK} />;
  if (kind === 'stack' && solid) {
    return (
      <ellipse
        {...FOOT}
        fill="none"
        stroke={INK}
        strokeWidth={4.5}
        strokeLinecap="round"
        strokeDasharray="0.1 10"
      />
    );
  }
  const r = { free: 19, marker: 30, stack: 48 }[kind];
  return (
    <circle
      r={r}
      fill={kind === 'stack' ? 'none' : PAGE}
      stroke={INK}
      strokeWidth={4.5}
      strokeLinecap="round"
      strokeDasharray={`0.1 ${((2 * Math.PI * r) / Math.round((2 * Math.PI * r) / 10)).toFixed(3)}`}
    />
  );
}

export function LatticeSelected({ onStack, solid }: { onStack: boolean; solid: boolean }) {
  if (onStack && solid) return <ellipse {...FOOT} fill="none" stroke={INK} strokeWidth={5} />;
  return <circle r={onStack ? 49 : 38} fill="none" stroke={INK} strokeWidth={5} />;
}
