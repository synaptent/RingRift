import { useId, type ReactNode } from 'react';
import clsx from 'clsx';
import { LOOKS, useTheme, type Look, type Theme } from '../contexts/ThemeContext';

/** A small sample of each look, in its own colours whatever look is in use. */
const SAMPLES: Record<Look, ReactNode> = {
  tabletop: (
    <>
      <rect width="96" height="56" fill="#33202f" />
      <rect x="8" y="9" width="80" height="38" rx="6" fill="#dca568" />
      {[20, 48, 76].map((x) => (
        <rect key={x} x={x - 12} y="16" width="24" height="24" rx="2" fill="#bf8243" />
      ))}
      {[32, 27].map((y) => (
        <g key={y}>
          <path d={`M10 ${y}v4a10 5 0 0 0 20 0v-4z`} fill="#b83c1c" />
          <ellipse cx="20" cy={y} rx="10" ry="5" fill="#f0603a" />
          <ellipse cx="20" cy={y} rx="4.5" ry="2.2" fill="#8a2a12" />
        </g>
      ))}
      <path d="M66 29v4a10 5 0 0 0 20 0v-4z" fill="#1b6f6b" />
      <ellipse cx="76" cy="29" rx="10" ry="5" fill="#2fa7a0" />
      <ellipse cx="76" cy="29" rx="4.5" ry="2.2" fill="#125250" />
    </>
  ),
  approachable: (
    <>
      <rect width="96" height="56" fill="#2a1d29" />
      <rect x="6" y="6" width="84" height="46" rx="5" fill="#8a5d31" />
      <rect x="6" y="5" width="84" height="44" rx="5" fill="#dcb07a" />
      {[0, 1, 2, 3].map((x) =>
        [0, 1].map((y) => (
          <rect
            key={`${x}${y}`}
            x={10 + x * 19}
            y={8 + y * 19}
            width="19"
            height="19"
            fill={(x + y) % 2 ? '#b88650' : '#dbb07b'}
          />
        ))
      )}
      <path d="M48 27h19v19H48z" fill="#2f8576" />
      <path d="M48 33l6-6M48 43L64 27M53 46l14-14M63 46l4-4" stroke="#23685c" strokeWidth="2.5" />
      {[22, 18, 14].map((y) => (
        <ellipse
          key={y}
          cx="38.5"
          cy={y}
          rx="8"
          ry="3.6"
          fill="#e4623f"
          stroke="#54200f"
          strokeWidth="1"
        />
      ))}
      <ellipse cx="38.5" cy="14" rx="3" ry="1.4" fill="#54200f" />
      <ellipse cx="76.5" cy="38" rx="8" ry="3.6" fill="#4db6a4" stroke="#12463d" />
      <ellipse cx="76.5" cy="38" rx="3" ry="1.4" fill="#12463d" />
    </>
  ),
  poster: (
    <>
      <rect width="96" height="56" fill="#24408e" />
      <path d="M6 9h84v38H6z" fill="#fff" />
      {[20, 48, 76].map((x) => (
        <rect key={x} x={x - 13} y="15" width="26" height="26" fill="#ece9e4" />
      ))}
      <circle cx="20" cy="28" r="12" fill="#fff" />
      <circle cx="20" cy="28" r="10" fill="none" stroke="#24408e" strokeWidth="3" />
      <circle cx="20" cy="28" r="5" fill="#24408e" />
      <circle cx="76" cy="28" r="12" fill="#fff" stroke="#15120e" />
      <circle cx="76" cy="28" r="9.5" fill="none" stroke="#ffb400" strokeWidth="3" />
      <circle cx="76" cy="28" r="5" fill="#ffb400" />
    </>
  ),
  chart: (
    <>
      <rect width="96" height="56" fill="#8fd0cf" />
      {[20, 48, 76].map((x) => (
        <rect key={x} x={x - 14} y="14" width="28" height="28" fill="#b9e3e0" stroke="#5fb0b0" />
      ))}
      <circle cx="48" cy="28" r="1.5" fill="#4a9a9c" />
      {[
        { x: 20, color: '#972767' },
        { x: 76, color: '#193ba1' },
      ].map(({ x, color }) => (
        <g key={x} fill="none" stroke={color} strokeWidth="1.8">
          <circle cx={x} cy="28" r="12.5" fill="#f8df7c" stroke="none" />
          <circle cx={x} cy="28" r="10" />
          <circle cx={x} cy="28" r="7" />
          <circle cx={x} cy="28" r="3.5" fill={color} />
        </g>
      ))}
    </>
  ),
  notebook: (
    <>
      <rect width="96" height="56" fill="#f6f4ed" />
      <rect x="5" y="9" width="86" height="38" rx="5" fill="#fffef9" stroke="#cccfc3" />
      {[20, 48, 76].map((x) => (
        <rect key={x} x={x - 13} y="15" width="26" height="26" rx="1.5" fill="#e6e9de" />
      ))}
      <rect x="35" y="15" width="26" height="26" rx="1.5" fill="#c3d2da" />
      <path d="M35 27L47 15M35 39L59 15M45 41L61 25M57 41L61 37" stroke="#fffef9" />
      {[
        { x: 20, color: '#155b8c' },
        { x: 76, color: '#a03818' },
      ].map(({ x, color }) => (
        <g key={x} fill={color}>
          <circle cx={x} cy="28" r="10" />
          <circle cx={x} cy="28" r="6" stroke="#fffef9" />
        </g>
      ))}
    </>
  ),
  lattice: (
    <>
      <rect width="96" height="56" fill="#f4f4f4" />
      <path
        d="M12 10h72M12 28h72M12 46h72M12 10v36M30 10v36M48 10v36M66 10v36M84 10v36"
        stroke="#bdbdbd"
      />
      {[12, 30, 48, 66, 84].map((x) =>
        [10, 28, 46].map((y) => <circle key={`${x}${y}`} cx={x} cy={y} r="1.4" fill="#777" />)
      )}
      <circle cx="30" cy="28" r="7" fill="#f4f4f4" stroke="#111" strokeWidth="4.5" />
      <circle cx="66" cy="28" r="9" fill="#fff" stroke="#111" strokeWidth="1.2" />
      <circle cx="66" cy="28" r="4.8" fill="#f4f4f4" stroke="#111" strokeWidth="1.2" />
      <path d="M46 8h4v4h-4zM82 44h4v4h-4z" fill="#111" />
      <path
        d="M41 39h4v4h-4zM47 39h4v4h-4zM53 39h4v4h-4zM41 45h4v4h-4zM47 45h4v4h-4zM53 45h4v4h-4z"
        fill="#111"
      />
    </>
  ),
  original: (
    <>
      <rect width="96" height="56" fill="#020617" />
      <rect x="5" y="6" width="86" height="44" rx="3" fill="#1e293b" stroke="#334155" />
      {[20, 48, 76].map((x, i) => (
        <g key={x} stroke="#94a3b8" strokeWidth="0.7">
          <rect x={x - 13} y="15" width="26" height="26" fill={i % 2 ? '#cbd5e1' : '#f1f5f9'} />
          <path d={`M${x - 13} 15l26 26M${x + 13} 15l-26 26M${x} 15v26M${x - 13} 28h26`} />
        </g>
      ))}
      {[
        { x: 20, color: '#34d399' },
        { x: 76, color: '#0ea5e9' },
      ].map(({ x, color }) => (
        <circle key={x} cx={x} cy="28" r="7" fill="#0f172a" stroke={color} strokeWidth="4.5" />
      ))}
    </>
  ),
};

const LOOK_NAMES: Record<Look, string> = {
  tabletop: 'Tabletop',
  approachable: 'Approachable',
  poster: 'Poster',
  chart: 'Chart',
  notebook: 'Notebook',
  lattice: 'Lattice',
  original: 'Original',
};

const THEME_NAMES: Record<Theme, string> = { dark: 'Dark', light: 'Light' };

// The choices answer to a click, not a change, so that choosing the one already
// shown still saves it over a different choice made in another tab.

/** Every look as a small picture. The page changes as soon as one is chosen. */
export function LookPicker({
  legend,
  legendClassName = 'mb-2 text-soft',
  className = 'grid-cols-2 sm:grid-cols-3',
}: {
  legend: string;
  legendClassName?: string;
  className?: string;
}) {
  const { look, setLook } = useTheme();
  const name = useId();
  return (
    <fieldset className="min-w-0">
      <legend className={legendClassName}>{legend}</legend>
      <div className={clsx('grid gap-2', className)}>
        {LOOKS.map((option) => (
          <label key={option} className="choice grid gap-1.5 p-1.5 pb-2 text-center">
            <input
              type="radio"
              name={name}
              className="sr-only"
              checked={look === option}
              readOnly
              onClick={() => setLook(option)}
            />
            <svg viewBox="0 0 96 56" className="w-full rounded-lg" aria-hidden="true">
              {SAMPLES[option]}
            </svg>
            <span className="font-display font-bold">{LOOK_NAMES[option]}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** The same look by night or by day. */
export function BackgroundPicker({ legendClassName = 'mb-2 text-soft' }) {
  const { theme, setTheme } = useTheme();
  const name = useId();
  return (
    <fieldset>
      <legend className={legendClassName}>Background</legend>
      <div className="grid grid-cols-2 gap-2">
        {(Object.keys(THEME_NAMES) as Theme[]).map((option) => (
          <label
            key={option}
            className="choice grid min-h-11 place-items-center px-4 font-display font-bold"
          >
            <input
              type="radio"
              name={name}
              className="sr-only"
              checked={theme === option}
              readOnly
              onClick={() => setTheme(option)}
            />
            {THEME_NAMES[option]}
          </label>
        ))}
      </div>
    </fieldset>
  );
}
