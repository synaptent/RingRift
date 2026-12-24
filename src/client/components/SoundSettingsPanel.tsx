import { useSound } from '../contexts/SoundContext';
import { Switch } from './ui/Switch';

export function SoundSettingsPanel() {
  const { muted, volume, turnStartSound, toggleMute, setVolume, setPreference, audioAvailable } =
    useSound();

  if (!audioAvailable) {
    return (
      <div className="grid gap-2">
        <h3 className="text-lg font-bold">Sound</h3>
        <p className="text-soft">
          Sound is not available yet. Press anywhere on the page, then open Settings again.
        </p>
      </div>
    );
  }

  const percent = Math.round(volume * 100);
  return (
    <div className="grid gap-3">
      <h3 className="text-lg font-bold">Sound</h3>
      <Switch id="sounds-on" label="Play sounds" checked={!muted} onChange={toggleMute} />
      <div>
        <div className="flex items-center justify-between">
          <label htmlFor="volume-slider" className="font-medium">
            Volume
          </label>
          <span className="text-soft tabular-nums">{percent}%</span>
        </div>
        <input
          id="volume-slider"
          type="range"
          min={0}
          max={100}
          step={1}
          value={percent}
          onChange={(e) => setVolume(Number(e.target.value) / 100)}
          disabled={muted}
          className="volume-slider"
        />
      </div>
      <Switch
        id="turn-sound"
        label="Tell me when it's my turn"
        description="A short chime"
        checked={turnStartSound && !muted}
        disabled={muted}
        onChange={() => setPreference('turnStartSound', !turnStartSound)}
      />
    </div>
  );
}
