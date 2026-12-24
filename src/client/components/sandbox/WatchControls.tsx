import { Button } from '../ui/Button';

/** How long each move stays up before the next one, in milliseconds. */
export const WATCH_SPEEDS = { Slow: 2500, Normal: 1000, Fast: 0 } as const;
export type WatchSpeed = keyof typeof WATCH_SPEEDS;

export interface WatchControlsProps {
  paused: boolean;
  onPausedChange: (paused: boolean) => void;
  /** Play a single move while paused. */
  onStep: () => void;
  /** That single move is still being worked out. */
  stepping: boolean;
  speed: WatchSpeed;
  onSpeedChange: (speed: WatchSpeed) => void;
}

/** What a person can do while only computers play. */
export function WatchControls({
  paused,
  onPausedChange,
  onStep,
  stepping,
  speed,
  onSpeedChange,
}: WatchControlsProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
      <div className="flex gap-2">
        <Button className="min-w-24" onClick={() => onPausedChange(!paused)}>
          {paused ? 'Play' : 'Pause'}
        </Button>
        <Button variant="secondary" disabled={!paused || stepping} onClick={onStep}>
          Next move
        </Button>
      </div>
      <div role="group" aria-label="Speed" className="flex gap-1.5">
        {(Object.keys(WATCH_SPEEDS) as WatchSpeed[]).map((option) => (
          <Button
            key={option}
            size="sm"
            className="min-h-11!"
            variant={option === speed ? 'secondary' : 'ghost'}
            aria-pressed={option === speed}
            onClick={() => onSpeedChange(option)}
          >
            {option}
          </Button>
        ))}
      </div>
    </div>
  );
}
