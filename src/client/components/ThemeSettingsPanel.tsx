import type { ReactNode } from 'react';
import { useTheme, type Look, type Theme } from '../contexts/ThemeContext';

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
};

const LOOK_NAMES: Record<Look, string> = {
  tabletop: 'Tabletop',
  poster: 'Poster',
  chart: 'Chart',
  notebook: 'Notebook',
};

const THEME_NAMES: Record<Theme, string> = { dark: 'Dark', light: 'Light' };

// The choices answer to a click, not a change, so that choosing the one already
// shown still saves it over a different choice made in another tab.
export function ThemeSettingsPanel() {
  const { theme, setTheme, look, setLook } = useTheme();

  return (
    <div className="grid gap-4">
      <h3 className="text-lg font-bold">Appearance</h3>
      <fieldset>
        <legend className="mb-2 text-soft">Look</legend>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {(Object.keys(LOOK_NAMES) as Look[]).map((option) => (
            <label key={option} className="choice grid gap-1.5 p-1.5 pb-2 text-center">
              <input
                type="radio"
                name="look"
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
      <fieldset>
        <legend className="mb-2 text-soft">Background</legend>
        <div className="grid grid-cols-2 gap-2">
          {(Object.keys(THEME_NAMES) as Theme[]).map((option) => (
            <label
              key={option}
              className="choice grid min-h-11 place-items-center font-display font-bold"
            >
              <input
                type="radio"
                name="theme"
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
    </div>
  );
}
