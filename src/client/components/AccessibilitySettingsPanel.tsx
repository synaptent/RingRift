/**
 * AccessibilitySettingsPanel - UI for configuring accessibility preferences
 *
 * Provides toggle controls for:
 * - High contrast mode
 * - Colorblind-friendly palettes (deuteranopia, protanopia, tritanopia)
 * - Reduced motion
 * - Large text mode
 */

import { useAccessibility, type ColorVisionMode } from '../contexts/AccessibilityContext';
import { StackArt } from './board/pieces';
import { Select } from './ui/Select';
import { Switch } from './ui/Switch';

const COLOR_VISION_OPTIONS: ReadonlyArray<{ value: ColorVisionMode; label: string }> = [
  { value: 'normal', label: 'Standard colors' },
  { value: 'deuteranopia', label: 'Red and green look alike (deuteranopia)' },
  { value: 'protanopia', label: 'Red and green look alike (protanopia)' },
  { value: 'tritanopia', label: 'Blue and yellow look alike (tritanopia)' },
];

/** The four players' pieces in the chosen colours. */
function ColorPreview({ mode }: { mode: ColorVisionMode }) {
  return (
    <div className="mt-2 flex gap-2">
      {[1, 2, 3, 4].map((player) => (
        <svg
          key={player}
          viewBox="-50 -50 100 100"
          className="h-12 rounded-lg"
          style={{ background: 'var(--color-cell)' }}
          role="img"
          aria-label={`Player ${player}`}
        >
          <StackArt rings={[player]} mode={mode} />
        </svg>
      ))}
    </div>
  );
}

interface AccessibilitySettingsPanelProps {
  /** Optional callback when settings change */
  onSettingsChange?: () => void;
}

export function AccessibilitySettingsPanel({ onSettingsChange }: AccessibilitySettingsPanelProps) {
  const {
    highContrastMode,
    colorVisionMode,
    reducedMotion,
    largeText,
    systemPrefersReducedMotion,
    setPreference,
    resetPreferences,
  } = useAccessibility();

  const handleChange = <
    K extends 'highContrastMode' | 'colorVisionMode' | 'reducedMotion' | 'largeText',
  >(
    key: K,
    value: K extends 'colorVisionMode' ? ColorVisionMode : boolean
  ) => {
    setPreference(key, value as never);
    onSettingsChange?.();
  };

  return (
    <div className="grid gap-3">
      <div className="flex items-center justify-between gap-4">
        <h3 className="text-lg font-bold">Accessibility</h3>
        <button
          type="button"
          onClick={() => {
            resetPreferences();
            onSettingsChange?.();
          }}
          className="min-h-11 font-bold underline underline-offset-4"
        >
          Reset to defaults
        </button>
      </div>
      <Switch
        id="high-contrast"
        label="High contrast"
        description="Stronger borders and colors"
        checked={highContrastMode}
        onChange={(checked) => handleChange('highContrastMode', checked)}
      />
      <Switch
        id="reduced-motion"
        label="Reduce motion"
        description={
          systemPrefersReducedMotion
            ? 'On, because your device asks for less motion'
            : 'Pieces change place without moving across the board'
        }
        checked={reducedMotion || systemPrefersReducedMotion}
        onChange={(checked) => handleChange('reducedMotion', checked)}
      />
      <Switch
        id="large-text"
        label="Large text"
        description="About a quarter larger"
        checked={largeText}
        onChange={(checked) => handleChange('largeText', checked)}
      />
      <div>
        <label htmlFor="color-vision" className="font-medium">
          Color vision
        </label>
        <p className="mb-2 text-sm text-soft">
          Piece colors that stay apart if you see some colors alike
        </p>
        <Select
          id="color-vision"
          value={colorVisionMode}
          onChange={(e) => {
            const mode = COLOR_VISION_OPTIONS.find(({ value }) => value === e.target.value);
            if (mode) handleChange('colorVisionMode', mode.value);
          }}
        >
          {COLOR_VISION_OPTIONS.map(({ value, label }) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </Select>
        <ColorPreview mode={colorVisionMode} />
      </div>
    </div>
  );
}

export default AccessibilitySettingsPanel;
