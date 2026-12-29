import type { FlatLook } from '../../contexts/ThemeContext';
import type { ColorVisionMode } from '../../utils/playerTheme';
import {
  LatticeMarker,
  LatticeSelected,
  LatticeSpace,
  LatticeStack,
  LatticeTarget,
} from './latticePieces';
import { bandsOf, FOOT, hexPoints, pieceColors, shore, stripes } from './pieceShapes';

/**
 * The pieces seen from straight above. The looks that show the board as a plan use them
 * unless told otherwise, and Tabletop can. A stack is a set of nested bands with its lowest
 * ring outermost, and the top ring's colour fills the middle. Units are those of pieces.tsx.
 */

interface PieceProps {
  x: number;
  y: number;
  look: FlatLook;
  mode?: ColorVisionMode | undefined;
}

const OUTER = 42;
const MIDDLE = 14;

const FIRST_OUTER = 37;

/** RingRift's first rings: bright bands with a pale edge around a dark centre. Tabletop's too. */
function BrightStack({
  x,
  y,
  mode,
  rings,
  showHeight,
  middle,
  shadow,
}: Omit<PieceProps, 'look'> & {
  rings: readonly number[];
  showHeight: boolean;
  middle: string;
  shadow: string;
}) {
  const bands = bandsOf(rings);
  const room = FIRST_OUTER - 14;
  const width = Math.min(18, room / bands.length);
  // The middle is dark, so in a tall stack the top ring keeps enough width to show its owner.
  const topWidth = Math.max(width, 6);
  const lower = topWidth > width ? (room - topWidth) / (bands.length - 1) : width;
  return (
    <g>
      <circle cx={x} cy={y + 2.5} r={FIRST_OUTER + 1} fill={shadow} opacity={0.35} />
      <circle cx={x} cy={y} r={FIRST_OUTER} fill={middle} />
      {bands.map((player, i) => {
        const c = pieceColors(player, mode);
        const own = i === bands.length - 1 ? topWidth : lower;
        const r = FIRST_OUTER - 1 - i * lower - own / 2;
        return (
          <g key={i} fill="none">
            <circle cx={x} cy={y} r={r} stroke={c.face} strokeWidth={own - 1.5} />
            <circle cx={x} cy={y} r={r + own / 2 - 1.5} stroke={c.shine} strokeWidth={1.5} />
          </g>
        );
      })}
      {showHeight && rings.length > 1 && (
        <text
          x={x}
          y={y + 7}
          textAnchor="middle"
          fontFamily="var(--font-display)"
          fontWeight={700}
          fontSize={rings.length > 9 ? 17 : 21}
          fill="#f8fafc"
        >
          {rings.length}
        </text>
      )}
    </g>
  );
}

export function FlatStack({
  x,
  y,
  look,
  mode,
  rings,
  showHeight,
}: Omit<PieceProps, 'look'> & {
  look: FlatLook | 'tabletop';
  rings: readonly number[];
  showHeight: boolean;
}) {
  if (look === 'lattice') {
    return <LatticeStack x={x} y={y} mode={mode} rings={rings} showHeight={showHeight} />;
  }
  if (look === 'original' || look === 'tabletop') {
    const [middle, shadow] = look === 'original' ? ['#0f172a', '#020617'] : ['#33202f', '#4a230e'];
    return (
      <BrightStack
        x={x}
        y={y}
        mode={mode}
        rings={rings}
        showHeight={showHeight}
        middle={middle}
        shadow={shadow}
      />
    );
  }
  const bands = bandsOf(rings);
  const pitch = Math.min(look === 'poster' ? 10 : 7.5, (OUTER - MIDDLE) / bands.length);
  const top = pieceColors(rings[0], mode);
  const middle = Math.max(MIDDLE, OUTER - bands.length * pitch - 3);
  const chart = look === 'chart';
  const notebook = look === 'notebook';
  return (
    <g>
      {chart ? (
        <path d={shore(x, y, 45)} fill="var(--color-land)" />
      ) : (
        <circle
          cx={x}
          cy={y}
          r={44}
          fill={notebook ? 'var(--color-paper)' : '#fff'}
          stroke={notebook ? 'none' : 'var(--color-on-wood)'}
          strokeWidth={2.5}
        />
      )}
      {bands.map((player, i) => {
        const width = pitch * (chart ? 0.62 : notebook ? 0.76 : 0.8);
        const band = {
          fill: 'none',
          stroke: pieceColors(player, mode).face,
          strokeWidth: width,
        };
        const r = OUTER - 2 - i * pitch - width / 2;
        return chart ? (
          <path key={i} d={shore(x, y, r)} {...band} />
        ) : (
          <circle key={i} cx={x} cy={y} r={r} {...band} />
        );
      })}
      <circle cx={x} cy={y} r={middle} fill={top.face} />
      {showHeight && rings.length > 1 ? (
        <text
          x={x}
          y={y + 8}
          textAnchor="middle"
          fontFamily="var(--font-display)"
          fontWeight={800}
          fontSize={rings.length > 9 ? 20 : 25}
          fill={top.on}
        >
          {rings.length}
        </text>
      ) : (
        <circle cx={x} cy={y} r={middle * 0.45} fill={chart ? 'var(--color-land)' : '#fff'} />
      )}
    </g>
  );
}

/** A dot, or a beacon on the chart. */
export function FlatMarker({ x, y, look, mode, player }: PieceProps & { player: number }) {
  const { face } = pieceColors(player, mode);
  if (look === 'lattice') return <LatticeMarker x={x} y={y} mode={mode} player={player} />;
  if (look === 'original') {
    return (
      <g>
        <circle cx={x} cy={y} r={15} fill="#0f172a" />
        <circle cx={x} cy={y} r={14} fill="none" stroke={face} strokeWidth={7} />
      </g>
    );
  }
  return look === 'chart' ? (
    <g>
      <path d={`M${x} ${y - 19}L${x + 17} ${y + 12}H${x - 17}z`} fill={face} />
      <circle cx={x} cy={y + 2} r={4.5} fill="#fff" />
    </g>
  ) : (
    <circle
      cx={x}
      cy={y}
      r={14}
      fill={face}
      stroke={look === 'notebook' ? 'var(--color-paper)' : 'var(--color-on-wood)'}
      strokeWidth={2.5}
    />
  );
}

export function FlatSpace({
  x,
  y,
  look,
  mode,
  owner,
  dark,
  hex,
}: PieceProps & { owner?: number | undefined; dark?: boolean | undefined; hex: boolean }) {
  if (look === 'lattice') return <LatticeSpace x={x} y={y} mode={mode} owner={owner} hex={hex} />;
  const chart = look === 'chart';
  const ground = (fill: string, stroke = 'none') =>
    hex ? (
      <polygon
        points={hexPoints(x, y, chart ? 57.7 : 54.5)}
        fill={fill}
        stroke={stroke}
        strokeWidth={2}
      />
    ) : (
      <rect
        x={x - (chart ? 50 : 47.5)}
        y={y - (chart ? 50 : 47.5)}
        width={chart ? 100 : 95}
        height={chart ? 100 : 95}
        rx={look === 'notebook' ? 4 : 0}
        fill={fill}
        stroke={stroke}
        strokeWidth={2}
      />
    );
  if (owner) {
    const { face, side } = pieceColors(owner, mode);
    if (look === 'original') return ground(side, face);
    if (look === 'notebook') {
      return (
        <g>
          {ground(`color-mix(in oklab, ${face} 38%, var(--color-paper))`)}
          <path
            d={stripes(x, y, hex, owner)}
            stroke="var(--color-paper)"
            strokeWidth={3}
            opacity={0.55}
          />
        </g>
      );
    }
    return chart ? (
      <g>
        {ground('var(--color-land)', 'var(--color-cell-edge)')}
        <path d={shore(x, y, 43)} fill={face} />
        <path d={shore(x, y, 30)} fill="none" stroke="#fff" strokeWidth={3} opacity={0.75} />
      </g>
    ) : (
      ground(face, '#fff')
    );
  }
  if (chart) {
    return (
      <g>
        {ground('var(--color-cell)', 'var(--color-cell-edge)')}
        <circle cx={x} cy={y} r={3} fill="var(--color-cell-shade)" />
      </g>
    );
  }
  if (look === 'original') {
    // The ways out of a space, drawn from its centre, as on the first board.
    const ways = hex ? [0, 60, 120] : [0, 45, 90, 135];
    return (
      <g stroke="#64748b" strokeWidth={1.5}>
        {ground(dark ? 'var(--color-cell-shade)' : 'var(--color-cell)')}
        <path
          opacity={0.55}
          d={ways
            .map((way) => {
              const a = (way * Math.PI) / 180;
              const reach = hex ? 47 : way % 90 ? 66 : 47;
              const [dx, dy] = [Math.cos(a) * reach, Math.sin(a) * reach];
              return `M${(x - dx).toFixed(1)} ${(y - dy).toFixed(1)}L${(x + dx).toFixed(1)} ${(y + dy).toFixed(1)}`;
            })
            .join('')}
        />
        <circle cx={x} cy={y} r={4} fill="#64748b" stroke="none" />
      </g>
    );
  }
  return ground(dark ? 'var(--color-cell-shade)' : 'var(--color-cell)');
}

const INK = 'var(--color-mark)';

export function FlatTarget({
  look,
  kind,
  solid,
}: {
  look: FlatLook;
  kind: 'open' | 'free' | 'marker' | 'stack';
  /** Stacks are piles here, so a mark for one lies round its foot. */
  solid: boolean;
}) {
  if (look === 'lattice') return <LatticeTarget kind={kind} solid={solid} />;
  if (kind === 'open') return <circle r={8} fill={INK} opacity={0.6} />;
  if (kind === 'stack' && solid) {
    return (
      <ellipse
        {...FOOT}
        fill="none"
        stroke={INK}
        strokeWidth={look === 'poster' ? 6 : 4}
        strokeDasharray={look === 'chart' ? '9 6' : undefined}
      />
    );
  }
  const r = { free: 20, marker: 36, stack: 48 }[kind];
  return (
    <circle
      r={r}
      fill={kind === 'stack' ? 'none' : '#fff'}
      stroke={INK}
      strokeWidth={look === 'poster' ? 6 : 4}
      strokeDasharray={look === 'chart' ? '9 6' : undefined}
    />
  );
}

/** A look can give the picked piece a colour of its own. */
const PICKED = `var(--color-pick, ${INK})`;

export function FlatSelected({
  look,
  onStack,
  solid,
}: {
  look: FlatLook;
  onStack: boolean;
  solid: boolean;
}) {
  if (look === 'lattice') return <LatticeSelected onStack={onStack} solid={solid} />;
  if (onStack && solid) {
    return <ellipse {...FOOT} fill={PICKED} stroke="var(--color-pick, none)" strokeWidth={5} />;
  }
  return onStack ? (
    <circle r={51} fill={PICKED} stroke="var(--color-pick, none)" strokeWidth={7} />
  ) : (
    <circle r={38} fill="none" stroke={PICKED} strokeWidth={7} />
  );
}
