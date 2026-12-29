import type { GameResult, GameState } from '../../shared/types/game';

const REPLAY_READ_TIMEOUT_MS = 15_000;

// The replay panels use the message to decide whether to show recovery controls.
export function replayReadMessage(error: unknown, fallback: string): string {
  const message = error instanceof Error ? error.message : null;
  return typeof message === 'string' && message.trim() ? message : fallback;
}

// Match the statuses for which the host can return a final result in replayMetadata.
export function isTerminalReplayStatus(status: string): boolean {
  return ['completed', 'abandoned', 'finished'].includes(status);
}

// Register before starting the transport. A stalled adapter may ignore abort.
export async function readWithDeadline<T>(
  controller: AbortController,
  message: string,
  read: (signal: AbortSignal) => Promise<T>
): Promise<T> {
  const { signal } = controller;
  if (signal.aborted) {
    throw new Error(message);
  }
  const timer = setTimeout(() => controller.abort(), REPLAY_READ_TIMEOUT_MS);
  let onAbort: (() => void) | undefined;
  const stopped = new Promise<never>((_, reject) => {
    onAbort = () => {
      // Dispose of the timer during unmount, before the next promise turn.
      clearTimeout(timer);
      reject(new Error(message));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([read(signal), stopped]);
  } finally {
    clearTimeout(timer);
    if (onAbort) {
      signal.removeEventListener('abort', onAbort);
    }
  }
}

// A rejoin can correct the result or seats without adding a move. Include the
// replay inputs, but ignore ticking clocks, connection state and roster order.
export function liveHistoryRevision(game: GameState, result: GameResult | null): string {
  const { moveHistory, players, rulesOptions } = game;
  const seats = [...players].sort((a, b) => a.playerNumber - b.playerNumber);
  return JSON.stringify([
    moveHistory.length,
    moveHistory[moveHistory.length - 1]?.id,
    game.gameStatus,
    // A result announcement can arrive without a new board.
    result?.reason,
    result?.winner,
    result?.finalScore?.ringsEliminated,
    result?.finalScore?.ringsRemaining,
    result?.finalScore?.territorySpaces,
    game.winner,
    game.boardType,
    game.rngSeed,
    Object.entries(rulesOptions ?? {}).sort(([a], [b]) => a.localeCompare(b)),
    seats.map((p) => [
      p.playerNumber,
      p.id,
      p.username,
      p.type,
      p.eliminatedRings,
      p.territorySpaces,
    ]),
    game.turnPoints?.points,
  ]);
}
