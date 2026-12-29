import {
  BOARD_CONFIGS,
  positionToString,
  stringToPosition,
  type BoardType,
} from '../../shared/types/game';
import {
  deserializeGameState,
  type SerializedGameState,
} from '../../shared/engine/contracts/serialization';
import { validateSerializedGameState } from '../../shared/engine/contracts/validators';
import { calculateCapHeight } from '../../shared/engine/core';
import { isValidPosition } from '../../shared/engine/validators/utils';

function cellKey({ x, y, z }: { x: number; y: number; z?: number | undefined }) {
  return positionToString(z === undefined ? { x, y } : { x, y, z });
}

/** Validate a saved position's structure. Teaching positions may start
 * mid-turn or have custom material, so this makes no claim of reachability. */
export function scenarioPositionError(
  state: unknown,
  boardType: BoardType,
  playerCount: number
): string | undefined {
  const parsed = validateSerializedGameState(state);
  if (!parsed.success) return 'Invalid saved position. ' + parsed.error.split(';', 1)[0];
  const { board, players, currentPlayer, winner, moveHistory } = parsed.data;
  if (board.type !== boardType || board.size !== BOARD_CONFIGS[board.type].size)
    return 'Board type or size does not match the scenario.';
  if (
    players.length !== playerCount ||
    players.length > 4 ||
    players.some((p, i) => p.playerNumber !== i + 1) ||
    currentPlayer > playerCount ||
    (winner !== undefined && winner > playerCount)
  )
    return 'Player numbers do not match the scenario.';
  // Scoring indexes totals by seat. A missing total becomes NaN and an
  // extra total can award victory to a player who does not exist.
  const { turnPoints, rulesOptions } = parsed.data;
  if (turnPoints && turnPoints.points.length !== playerCount)
    return 'Saved points must include one total per player.';
  const keys = new Set<string>();
  for (const cells of [board.stacks, board.markers, board.collapsedSpaces]) {
    for (const key of Object.keys(cells)) {
      const position = stringToPosition(key);
      if (
        keys.has(key) ||
        positionToString(position) !== key ||
        !Object.values(position).every(Number.isSafeInteger) ||
        board.type.startsWith('hex') !== (position.z !== undefined) ||
        !isValidPosition(position, board.type, board.size)
      )
        return 'Invalid or overlapping board cells.';
      keys.add(key);
    }
  }
  for (const [key, stack] of Object.entries(board.stacks)) {
    if (
      cellKey(stack.position) !== key ||
      stack.stackHeight !== stack.rings.length ||
      !stack.rings.length ||
      stack.controllingPlayer !== stack.rings[0] ||
      stack.capHeight !== calculateCapHeight(stack.rings) ||
      stack.rings.some((p) => p > playerCount)
    )
      return 'Stack data is inconsistent with its cell.';
  }
  // An explicit origin limits the legal actions for this phase. A missing
  // chain origin can still be inferred from the previous landing.
  if (parsed.data.gameStatus === 'active') {
    const { currentPhase, mustMoveFromStackKey, chainCapturePosition } = parsed.data;
    // At placement the turn has earned nothing yet. Later payments can
    // increase the count. A terminal position may name a different winner.
    if (rulesOptions?.scoring === 'multiplier' && turnPoints) {
      const start = turnPoints.ringsAtTurnStart;
      const now = players[currentPlayer - 1].eliminatedRings;
      if (start > now || (currentPhase === 'ring_placement' && start !== now)) {
        return "The saved elimination count does not match the current player's turn.";
      }
    }
    let origin: string | undefined;
    if (currentPhase === 'movement') origin = mustMoveFromStackKey;
    if (currentPhase === 'chain_capture' && chainCapturePosition) {
      origin = cellKey(chainCapturePosition);
    }
    if (origin !== undefined && board.stacks[origin]?.controllingPlayer !== currentPlayer) {
      return "The saved turn must start from the current player's stack.";
    }
  }
  for (const [key, marker] of Object.entries(board.markers)) {
    if (cellKey(marker.position) !== key || marker.player > playerCount)
      return 'Marker data is inconsistent with its cell.';
  }
  if (Object.values(board.collapsedSpaces).some((p) => p > playerCount))
    return 'Invalid territory owner.';
  if (
    moveHistory.some(
      (m) => m.player > playerCount || !Number.isFinite(new Date(m.timestamp).getTime())
    )
  )
    return 'Invalid move history.';
  // The schema strips protocol fields. Let the same reader used on load
  // check the original evidence before the importer saves the position.
  const snapshot = state as SerializedGameState;
  if (snapshot.turnEvidence !== undefined || snapshot.rulesOptions !== undefined) {
    try {
      deserializeGameState(snapshot);
    } catch {
      return 'Cannot load the saved turn evidence. Check the position and rules settings.';
    }
  }
  return undefined;
}
