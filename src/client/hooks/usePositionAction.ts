import { useLayoutEffect, useRef, type DOMAttributes } from 'react';
import type { GameState } from '../../shared/types/game';
import { preventHeldEnter } from '../utils/playbackShortcuts';

// History snapshots can be rebuilt on every render. Record their index instead.
// A recording supplies a stable snapshot, even if it reuses another game's ID.
type Frame = GameState | number | 'live';

export function usePositionAction(
  frame: Frame | null,
  pause: () => void,
  activate: () => void
): DOMAttributes<HTMLButtonElement> {
  const pressed = useRef<{ pointer?: Frame; keyboard?: Frame }>({});
  useLayoutEffect(() => {
    if (frame === null) pressed.current = {};
  }, [frame]);

  function hold(input: 'pointer' | 'keyboard') {
    if (frame === null) return;
    pressed.current[input] = frame;
    if (frame !== 'live') pause();
  }

  return {
    onPointerDown(event) {
      if (event.button === 0) hold('pointer');
    },
    onPointerCancel() {
      delete pressed.current.pointer;
    },
    onBlur() {
      // A pointer can still click after keyboard focus leaves the button.
      delete pressed.current.keyboard;
    },
    onKeyDown(event) {
      preventHeldEnter(event);
      if (!event.repeat && (event.key === ' ' || event.key === 'Enter')) hold('keyboard');
    },
    onClick(event) {
      // A seek during a press cancels it. Keep clicks without a preceding press
      // available to assistive technology.
      const input = event.detail ? 'pointer' : 'keyboard';
      const start = pressed.current[input];
      delete pressed.current[input];
      if (start === undefined || start === frame) activate();
    },
  };
}
