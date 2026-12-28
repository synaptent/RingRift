/** Pause a user-controlled replay on leaving the page. Returning must not skip a move. */
export function schedulePlaybackStep(delay: number, advance: () => void, pause: () => void) {
  const timer = window.setTimeout(() => {
    // The browser can update visibility before delivering visibilitychange.
    if (document.hidden) stop();
    else advance();
  }, delay);

  function cancel() {
    window.clearTimeout(timer);
    document.removeEventListener('visibilitychange', checkVisibility);
    window.removeEventListener('pagehide', stop);
  }

  function stop() {
    cancel();
    pause();
  }

  function checkVisibility() {
    if (document.hidden) stop();
  }

  document.addEventListener('visibilitychange', checkVisibility);
  window.addEventListener('pagehide', stop);
  checkVisibility();
  return cancel;
}
