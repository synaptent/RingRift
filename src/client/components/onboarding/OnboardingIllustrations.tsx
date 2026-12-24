/**
 * Small inline SVG illustrations for the onboarding modal steps.
 * Uses the game's visual language: hex cells, colored ring stacks, territory fills.
 * Colours come from the current look (styles/looks.css).
 */

const HEX_R = 18;

function hexPoints(cx: number, cy: number, r = HEX_R, flatTop = false) {
  // flatTop=false (default): pointy-top, vertex at top (legacy illustrations)
  // flatTop=true: flat-top, flat edge at top (matches game board)
  const offset = flatTop ? 0 : -30;
  return Array.from({ length: 6 }, (_, i) => {
    const angle = (Math.PI / 180) * (60 * i + offset);
    return `${cx + r * Math.cos(angle)},${cy + r * Math.sin(angle)}`;
  }).join(' ');
}

function HexCell({
  cx,
  cy,
  highlight,
  flatTop,
}: {
  cx: number;
  cy: number;
  highlight?: boolean;
  flatTop?: boolean;
}) {
  return (
    <polygon
      points={hexPoints(cx, cy, HEX_R, flatTop)}
      fill={highlight ? 'var(--color-wood-light)' : 'var(--color-cell)'}
      stroke={highlight ? 'var(--color-p1)' : 'var(--color-cell-edge)'}
      strokeWidth="1.2"
    />
  );
}

function Ring({ cx, cy, color, r = 7 }: { cx: number; cy: number; color: string; r?: number }) {
  return <circle cx={cx} cy={cy} r={r} fill="none" stroke={color} strokeWidth="3" />;
}

/** Welcome step: mini hex board with colorful ring stacks.
 *
 * Flat-top hex tiling: for radius r, adjacent centers are r*sqrt(3) apart.
 *   column step  = r * 3/2    = 27   (HEX_R=18)
 *   row step     = r * sqrt3  ≈ 31.2
 *   half-row off = r * sqrt3/2 ≈ 15.6  (odd-column vertical offset)
 */
export function WelcomeIllustration() {
  const r = HEX_R;
  const dx = r * 1.5; // 27
  const dy = r * Math.sqrt(3) * 0.5; // ~15.6 (half-row offset for adjacent columns)

  // 5-cell diamond: center + 4 neighbors (axial coords → pixel)
  const cx = 80;
  const cy = 50;

  return (
    <svg viewBox="0 0 160 100" className="w-40 h-24 mx-auto" aria-hidden="true">
      {/* Flat-top hex cluster matching game board orientation */}
      <HexCell cx={cx} cy={cy} flatTop />
      <HexCell cx={cx + dx} cy={cy - dy} flatTop />
      <HexCell cx={cx + dx} cy={cy + dy} flatTop highlight />
      <HexCell cx={cx - dx} cy={cy - dy} flatTop />
      <HexCell cx={cx - dx} cy={cy + dy} flatTop />

      {/* Ring stacks on cells */}
      <Ring cx={cx} cy={cy} color="var(--color-p2)" />
      <Ring cx={cx + dx} cy={cy - dy} color="var(--color-p1)" />
      <Ring cx={cx + dx} cy={cy + dy - 4} color="var(--color-p3)" />
      <Ring cx={cx + dx} cy={cy + dy + 4} color="var(--color-p1)" />
      <Ring cx={cx - dx} cy={cy - dy} color="var(--color-p4-shine)" />
      <Ring cx={cx - dx} cy={cy + dy - 4} color="var(--color-p2)" />
      <Ring cx={cx - dx} cy={cy + dy + 4} color="var(--color-p1)" />
    </svg>
  );
}

/** Phase illustrations: placement, movement, capture as compact vignettes */
export function PlacementIllustration() {
  return (
    <svg viewBox="0 0 48 48" className="w-10 h-10 flex-shrink-0" aria-hidden="true">
      <rect
        x="4"
        y="4"
        width="40"
        height="40"
        rx="4"
        fill="var(--color-cell)"
        stroke="var(--color-cell-edge)"
        strokeWidth="1"
      />
      {/* Target cell highlight */}
      <rect
        x="15"
        y="15"
        width="18"
        height="18"
        rx="2"
        fill="var(--color-wood-light)"
        stroke="var(--color-p1)"
        strokeWidth="1"
        strokeDasharray="3 2"
      />
      {/* Ring being placed */}
      <Ring cx={24} cy={24} color="var(--color-p1)" r={6} />
      {/* Down arrow */}
      <line
        x1="24"
        y1="6"
        x2="24"
        y2="14"
        stroke="var(--color-p1)"
        strokeWidth="1.2"
        opacity={0.6}
      />
      <polyline
        points="21,12 24,15 27,12"
        fill="none"
        stroke="var(--color-p1)"
        strokeWidth="1.2"
        opacity={0.6}
      />
    </svg>
  );
}

export function MovementIllustration() {
  return (
    <svg viewBox="0 0 48 48" className="w-10 h-10 flex-shrink-0" aria-hidden="true">
      <rect
        x="4"
        y="4"
        width="40"
        height="40"
        rx="4"
        fill="var(--color-cell)"
        stroke="var(--color-cell-edge)"
        strokeWidth="1"
      />
      {/* Start position */}
      <Ring cx={14} cy={24} color="var(--color-p2)" r={5} />
      {/* Movement arrow */}
      <line
        x1="21"
        y1="24"
        x2="31"
        y2="24"
        stroke="var(--color-p2)"
        strokeWidth="1.5"
        strokeDasharray="3 2"
      />
      <polyline points="29,21 33,24 29,27" fill="none" stroke="var(--color-p2)" strokeWidth="1.5" />
      {/* End position (ghost) */}
      <circle
        cx="36"
        cy="24"
        r="5"
        fill="none"
        stroke="var(--color-p2)"
        strokeWidth="2"
        opacity={0.4}
        strokeDasharray="2 2"
      />
    </svg>
  );
}

export function CaptureIllustration() {
  return (
    <svg viewBox="0 0 48 48" className="w-10 h-10 flex-shrink-0" aria-hidden="true">
      <rect
        x="4"
        y="4"
        width="40"
        height="40"
        rx="4"
        fill="var(--color-cell)"
        stroke="var(--color-cell-edge)"
        strokeWidth="1"
      />
      {/* Attacker */}
      <Ring cx={12} cy={24} color="var(--color-p1)" r={5} />
      {/* Target (opponent) */}
      <Ring cx={24} cy={24} color="var(--color-p3)" r={5} />
      {/* Jump arrow over target */}
      <path d="M18,20 Q24,12 30,20" fill="none" stroke="var(--color-p1)" strokeWidth="1.5" />
      <polyline points="28,18 31,20 28,22" fill="none" stroke="var(--color-p1)" strokeWidth="1.2" />
      {/* Landing spot */}
      <circle
        cx="36"
        cy="24"
        r="5"
        fill="none"
        stroke="var(--color-p1)"
        strokeWidth="2"
        opacity={0.4}
        strokeDasharray="2 2"
      />
    </svg>
  );
}

/** Victory condition icons */
export function EliminationIcon() {
  return (
    <svg viewBox="0 0 40 40" className="w-8 h-8 flex-shrink-0" aria-hidden="true">
      {/* Broken ring */}
      <path
        d="M20,8 A12,12 0 1,1 12,28"
        fill="none"
        stroke="var(--color-p3)"
        strokeWidth="3"
        strokeLinecap="round"
      />
      {/* Scatter fragments */}
      <line
        x1="10"
        y1="28"
        x2="6"
        y2="33"
        stroke="var(--color-p3)"
        strokeWidth="2"
        opacity={0.5}
        strokeLinecap="round"
      />
      <line
        x1="13"
        y1="30"
        x2="11"
        y2="35"
        stroke="var(--color-p3)"
        strokeWidth="1.5"
        opacity={0.4}
        strokeLinecap="round"
      />
    </svg>
  );
}

export function TerritoryIcon() {
  return (
    <svg viewBox="0 0 40 40" className="w-8 h-8 flex-shrink-0" aria-hidden="true">
      {/* Filled territory cells */}
      <rect
        x="4"
        y="4"
        width="14"
        height="14"
        rx="2"
        fill="var(--color-p1-shine)"
        stroke="var(--color-p1-side)"
        strokeWidth="1.2"
      />
      <rect
        x="20"
        y="4"
        width="14"
        height="14"
        rx="2"
        fill="var(--color-p1-shine)"
        stroke="var(--color-p1-side)"
        strokeWidth="1.2"
      />
      <rect
        x="4"
        y="20"
        width="14"
        height="14"
        rx="2"
        fill="var(--color-p1-shine)"
        stroke="var(--color-p1-side)"
        strokeWidth="1.2"
      />
      <rect
        x="20"
        y="20"
        width="14"
        height="14"
        rx="2"
        fill="var(--color-cell)"
        stroke="var(--color-cell-edge)"
        strokeWidth="1.2"
      />
      {/* Ownership ring */}
      <Ring cx={11} cy={11} color="var(--color-p1)" r={4} />
    </svg>
  );
}

export function LastStandingIcon() {
  return (
    <svg viewBox="0 0 40 40" className="w-8 h-8 flex-shrink-0" aria-hidden="true">
      {/* Single standing ring */}
      <Ring cx={20} cy={20} color="var(--color-p1)" r={8} />
      {/* Faded eliminated rings */}
      <Ring cx={8} cy={12} color="var(--color-slate-500)" r={4} />
      <Ring cx={32} cy={12} color="var(--color-slate-500)" r={4} />
      <Ring cx={8} cy={32} color="var(--color-slate-500)" r={4} />
    </svg>
  );
}

/** Ready to play: board with highlighted "your turn" cell */
export function ReadyToPlayIllustration() {
  const r = HEX_R;
  const dx = r * 1.5; // 27 — column step for flat-top hex
  const dy = r * Math.sqrt(3) * 0.5; // ~15.6 — half-row offset
  const cx = 60;
  const cy = 40;

  // Flat-top hex neighbors are ALWAYS at (±dx, ±dy), never at (±dx, 0).
  // 4-cell diamond: center + upper-right + lower-right + upper-left
  return (
    <svg viewBox="0 0 120 80" className="w-32 h-20 mx-auto" aria-hidden="true">
      <HexCell cx={cx} cy={cy} flatTop />
      <HexCell cx={cx + dx} cy={cy - dy} flatTop highlight />
      <HexCell cx={cx + dx} cy={cy + dy} flatTop />
      <HexCell cx={cx - dx} cy={cy - dy} flatTop />

      {/* Rings on cells */}
      <Ring cx={cx - dx} cy={cy - dy} color="var(--color-p2)" />
      <Ring cx={cx + dx} cy={cy + dy} color="var(--color-p3)" />
      <Ring cx={cx} cy={cy} color="var(--color-p1)" />

      {/* "Your turn" cursor on highlighted cell */}
      <Ring cx={cx + dx} cy={cy - dy} color="var(--color-p1)" r={5} />
      <circle
        cx={cx + dx}
        cy={cy - dy}
        r={10}
        fill="none"
        stroke="var(--color-p1)"
        strokeWidth="1"
        opacity={0.4}
        strokeDasharray="3 2"
      />
    </svg>
  );
}
