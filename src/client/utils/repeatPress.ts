type Press = Pick<MouseEvent, 'clientX' | 'clientY' | 'timeStamp'>;

export function remember(event: Press & { detail: number }, radius = 6) {
  const { clientX, clientY, timeStamp } = event;
  return event.detail ? { clientX, clientY, timeStamp, radius } : null;
}

// Match the board's double-tap interval and drag tolerance. Decide at press
// time so a slow release cannot turn a repeat into a fresh action.
export function repeats(tap: ReturnType<typeof remember>, event: Press) {
  return (
    !!tap &&
    event.timeStamp - tap.timeStamp < 300 &&
    Math.hypot(event.clientX - tap.clientX, event.clientY - tap.clientY) < tap.radius
  );
}
