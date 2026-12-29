import type { KeyboardEvent as ReactKeyboardEvent } from 'react';

/** A held Enter can retry a cancelled read or reverse a toggle as focus moves. */
export function preventHeldEnter(event: ReactKeyboardEvent<HTMLButtonElement>) {
  if (event.key === 'Enter' && event.repeat) event.preventDefault();
}

const PLAYBACK_KEYS = new Set(['ArrowLeft', 'ArrowRight', ' ', 'Home', 'End', 'Escape']);
const CONTROL_SELECTOR = [
  'input',
  'textarea',
  'select',
  '[contenteditable]:not([contenteditable="false"])',
  '[role="slider"]',
  '[role="grid"]',
  '[role="combobox"]',
  '[role="listbox"]',
  '[role="textbox"]',
].join(', ');

/** A modal takes over both keyboard input and timed playback from the sidebar. */
export function isSidebarPlaybackBlocked(): boolean {
  return document.querySelector('[aria-modal="true"], dialog[open]') !== null;
}

/** A dialog may own a review timeline. Any background timelines must yield to it. */
export function shouldHandlePlaybackKey(
  event: KeyboardEvent,
  surface: 'sidebar' | 'review',
  scrubber?: HTMLInputElement | null
): boolean {
  if (
    !PLAYBACK_KEYS.has(event.key) ||
    event.defaultPrevented ||
    event.isComposing ||
    event.altKey ||
    event.ctrlKey ||
    event.metaKey ||
    event.shiftKey
  )
    return false;
  if (surface === 'sidebar' && isSidebarPlaybackBlocked()) return false;

  const target = event.target;
  if (target instanceof Element) {
    // Escape can remove an in-page opponent dialog before this reaches window.
    // Its button is still inside the detached panel. Leave review controls active.
    if (surface === 'sidebar' && target.closest('[role="dialog"]')) return false;
    // Leave navigation to the native range. Only its own timeline can take Escape.
    const exitFromScrubber = surface === 'sidebar' && event.key === 'Escape' && target === scrubber;
    if (!exitFromScrubber && target.closest(CONTROL_SELECTOR)) return false;
    // Preserve native Space activation, including when the target is an icon.
    if (event.key === ' ' && target.closest('button, summary, [role="button"]')) return false;
  }
  // A held Escape may have just closed a dialog above this timeline.
  // Only a fresh press may exit or toggle playback. Arrow steps still repeat.
  if (event.repeat && (event.key === ' ' || event.key === 'Escape')) {
    event.preventDefault();
    return false;
  }
  return true;
}
