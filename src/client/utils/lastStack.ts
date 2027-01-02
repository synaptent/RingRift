import {
  applyCaptureSegment,
  applyPlacementOnBoardAggregate as withRingsPlaced,
  applySimpleMovement,
  applyTerritoryRegion,
  enumerateAllCaptureMoves,
  enumerateSimpleMovesForPlayer,
  evaluateVictory,
  findLinesForPlayer,
  getEffectiveLineLengthThreshold,
  getPathPositions,
} from '../../shared/engine';
import {
  positionToString,
  positionsEqual,
  type BoardState,
  type GameState,
  type Move,
  type Position,
} from '../../shared/types/game';

export interface LastStackLoss {
  /** What takes the stack: landing on a marker, or paying for a line. */
  by: 'marker' | 'line';
  /** The player still has rings on the board, all of them inside other players' stacks. */
  buried: boolean;
}

const ownStacks = (board: BoardState, player: number) =>
  [...board.stacks.values()].filter((stack) => stack.controllingPlayer === player);

const hasRings = (stacks: Iterable<{ rings: number[] }>, player: number) =>
  [...stacks].some((stack) => stack.rings.includes(player));

/** The same position once `rings` more of the player's rings are out and `spaces` are theirs. */
const afterPaying = (state: GameState, rings: number, spaces: readonly Position[]): GameState => {
  const player = state.currentPlayer;
  const collapsedSpaces = new Map(state.board.collapsedSpaces);
  spaces.forEach((space) => collapsedSpaces.set(positionToString(space), player));
  return {
    ...state,
    board: { ...state.board, collapsedSpaces },
    players: state.players.map((p) =>
      p.playerNumber === player ? { ...p, eliminatedRings: p.eliminatedRings + rings } : p
    ),
  };
};

/**
 * Whether a move leaves the acting player without a stack, and how.
 *
 * The shared engine plays the step out; nothing here decides a rule. A step
 * that wins the game costs nothing worth a warning.
 */
export function moveCostsLastStack(
  state: GameState,
  from: Position,
  to: Position,
  /** Rings put down at `from` that the board does not hold yet. */
  ringsAdded = 0,
  /** The ring that stays at `from` instead of a marker. */
  leaving: Pick<Move, 'leaves'> = {}
): LastStackLoss | null {
  const player = state.currentPlayer;
  const board =
    ringsAdded > 0 ? withRingsPlaced(state.board, from, player, ringsAdded) : state.board;
  const own = ownStacks(board, player);
  if (own.length !== 1 || own[0] !== board.stacks.get(positionToString(from))) return null;

  const before = { ...state, board };
  if (board.edges) {
    // Two ways can lead there. One that costs the stack is worth the warning.
    const ways = [
      ...enumerateSimpleMovesForPlayer(before, player),
      ...enumerateAllCaptureMoves(before, player),
    ].filter((move) => move.from && positionsEqual(move.from, from) && positionsEqual(move.to, to));
    for (const { captureTarget: target, direction } of ways) {
      const step = { from, direction, player, ...leaving };
      const loss = lossAfter(
        target
          ? applyCaptureSegment(before, { ...step, target, landing: to }).nextState
          : applySimpleMovement(before, { ...step, to }).nextState
      );
      if (loss) return loss;
    }
    return null;
  }
  const target = getPathPositions(from, to)
    .slice(1, -1)
    .find((space) => board.stacks.has(positionToString(space)));
  return lossAfter(
    target
      ? applyCaptureSegment(before, { from, target, landing: to, player, ...leaving }).nextState
      : applySimpleMovement(before, { from, to, player, ...leaving }).nextState
  );
}

/** What the player to move has lost once a move of their only stack is made. */
function lossAfter(after: GameState): LastStackLoss | null {
  const { currentPlayer: player, players } = after;
  if (evaluateVictory(after).isGameOver) return null;
  const left = ownStacks(after.board, player);
  if (left.length === 0) {
    return { by: 'marker', buried: hasRings(after.board.stacks.values(), player) };
  }

  // A line of exactly the needed length has to be paid for with a top ring.
  // While there is still a stack to jump, the turn has not come to that yet.
  if (left.length > 1 || left[0].capHeight > 1) return null;
  const line = findLinesForPlayer(after.board, player, players.length).find(
    ({ positions }) =>
      positions.length === getEffectiveLineLengthThreshold(after.board.type, players.length)
  );
  if (!line || enumerateAllCaptureMoves(after, player).length > 0) return null;
  if (evaluateVictory(afterPaying(after, 1, line.positions)).isGameOver) return null;
  const others = [...after.board.stacks.values()].filter((stack) => stack !== left[0]);
  return {
    by: 'line',
    buried: hasRings([...others, { rings: left[0].rings.slice(1) }], player),
  };
}

/** Whether claiming this area, and paying for it, leaves the acting player without a stack. */
export function claimCostsLastStack(state: GameState, area: readonly Position[]): boolean {
  const player = state.currentPlayer;
  const outcome = applyTerritoryRegion(
    state.board,
    { spaces: [...area], controllingPlayer: player, isDisconnected: true },
    { player }
  );
  // The payment is every top ring of one stack outside the area.
  const left = ownStacks(outcome.board, player);
  if (left.length !== 1) return false;
  const paid = (outcome.eliminatedRingsByPlayer[player] ?? 0) + left[0].capHeight;
  return !evaluateVictory(afterPaying({ ...state, board: outcome.board }, paid, [])).isGameOver;
}
