// A numbered refusal may wrap an arbitrary processTurn exception. Show the
// move and the known recording problem without copying engine diagnostics.
const reviewReasons = new Set([
  'Invalid actor.',
  'Recorded winner disagrees with the board.',
  'Recorded score disagrees with the board.',
  'Recorded outcome reason disagrees with the board.',
  'The recorded actions disagree.',
  'The stack payment differs from the board.',
  'The forced elimination differs from the board.',
  'The two saved action lists disagree.',
]);

export function replayMoveMessage(error: unknown): string | undefined {
  if (!(error instanceof Error) || typeof error.message !== 'string') return;
  const match = /^Cannot replay move (\d{1,10})\./.exec(error.message);
  if (!match) return;
  const prefix = match[0];
  const detail = error.message.slice(prefix.length).trim();
  if (!detail) return prefix;
  if (reviewReasons.has(detail)) return prefix + ' ' + detail;
  if (detail === 'Inconsistent length.')
    return prefix + ' The recorded move count is inconsistent.';
  if (detail === 'Unexpected number, actor or game status.') {
    return prefix + ' The move order, player or game status is inconsistent.';
  }
  const coordinates =
    /^\[FSM\] Invalid move: Invalid (placement|movement|capture): (?:Invalid placement coordinates|Position off board)(?: |$)/.exec(
      detail
    );
  if (coordinates) return prefix + ' The recorded ' + coordinates[1] + ' has invalid coordinates.';
  return prefix + ' This action could not be verified.';
}
