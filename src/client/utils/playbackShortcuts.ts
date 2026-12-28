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
  surface: 'sidebar' | 'review'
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
    if (target.closest(CONTROL_SELECTOR)) return false;
    // Preserve native Space activation, including when the target is an icon.
    if (event.key === ' ' && target.closest('button, summary, [role="button"]')) return false;
  }
  // A held Space still belongs to the timeline, but only the first press toggles play.
  if (event.key === ' ' && event.repeat) {
    event.preventDefault();
    return false;
  }
  return true;
}
