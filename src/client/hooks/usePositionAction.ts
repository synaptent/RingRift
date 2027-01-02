import { useLayoutEffect, useRef, type DOMAttributes, type MouseEvent } from 'react';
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
  return usePlaybackPress(
    frame,
    () => {
      if (frame !== 'live') pause();
    },
    () => activate()
  );
}

// Pause on press. A delayed release must not perform a different action,
// such as restarting playback or saving a different position.
export function usePlaybackPress<T>(
  action: T | null,
  onPress: () => void,
  activate: (event: MouseEvent<HTMLButtonElement>) => void
): DOMAttributes<HTMLButtonElement> {
  const pressed = useRef<{ pointer?: T; keyboard?: T }>({});
  useLayoutEffect(() => {
    if (action === null) pressed.current = {};
  }, [action]);

  function hold(input: 'pointer' | 'keyboard') {
    if (action === null) return;
    pressed.current[input] = action;
    onPress();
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
      // Assistive technology can click without a preceding press.
      const input = event.detail ? 'pointer' : 'keyboard';
      const start = pressed.current[input];
      delete pressed.current[input];
      if (start === undefined || start === action) activate(event);
    },
  };
}
