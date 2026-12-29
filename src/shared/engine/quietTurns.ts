/**
 * RR-CANON-R174: a round without a real move ends the game, and last player
 * standing counts real moves that were played. Only games with
 * `rulesOptions.quietRound` use it. No new game has that yet.
 * Python twin: ai-service/app/rules/quiet_turns.py.
 */
import type { GameState, Move, QuietTurnKind, QuietTurns, RulesOptions } from '../types/game';
import { positionToString } from '../types/game';
import { evaluateQuietRound, type VictoryResult } from './aggregates/VictoryAggregate';
import { enumerateCaptureMoves } from './aggregates/CaptureAggregate';
import { enumeratePlacementOptions } from './aggregates/PlacementAggregate';
import { hasAnyLegalMoveOrCaptureFromOnBoard, type MovementBoardView } from './core';
import { LPS_DEFAULT_REQUIRED_ROUNDS } from './lpsTracking';
import { enumerateSimpleMoveTargetsFromStack } from './movementLogic';
import { startsNextTurn } from './turnStartLps';
import { isValidPosition } from './validators/utils';

export function usesQuietRound(state: { rulesOptions?: RulesOptions | undefined }): boolean {
  return state.rulesOptions?.quietRound === 'ends-game';
}

type BoardView = MovementBoardView & Required<Pick<MovementBoardView, 'getMarkerOwner'>>;

function boardView(state: GameState): BoardView {
  const { board } = state;
  return {
    edges: board.edges,
    isValidPosition: (pos) => isValidPosition(pos, board.type, board.size),
    isCollapsedSpace: (pos) => board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos) => board.stacks.get(positionToString(pos)),
    getMarkerOwner: (pos) => board.markers.get(positionToString(pos))?.player,
  };
}

/**
 * Could `player` make a real move at the start of this turn? A single ring on an
 * empty space counts only if it could then go somewhere else than onto a marker.
 * Lines and claims that a move would bring are not looked at.
 */
export function hasRealMoveAvailable(state: GameState, player: number): boolean {
  const { type } = state.board;
  const view = boardView(state);
  for (const stack of state.board.stacks.values()) {
    if (
      stack.controllingPlayer === player &&
      hasAnyLegalMoveOrCaptureFromOnBoard(type, stack.position, player, view)
    )
      return true;
  }
  return enumeratePlacementOptions(state, player).some(({ position, counts }) => {
    const key = positionToString(position);
    if (state.board.stacks.has(key) || counts.some((count) => count > 1)) return true;
    const placed: BoardView = {
      ...view,
      getStackAt: (pos) =>
        positionToString(pos) === key
          ? { controllingPlayer: player, capHeight: 1, stackHeight: 1 }
          : view.getStackAt(pos),
    };
    return (
      enumerateSimpleMoveTargetsFromStack(type, position, player, placed).some(
        ({ to }) => view.getMarkerOwner(to) === undefined
      ) || enumerateCaptureMoves(type, position, player, placed, 0).length > 0
    );
  });
}

/** The position before the mover placed the single ring that now stands on `key`. */
function beforePlacing(state: GameState, player: number, key: string): GameState {
  const stacks = new Map(state.board.stacks);
  stacks.delete(key);
  return {
    ...state,
    currentPhase: 'ring_placement',
    mustMoveFromStackKey: undefined,
    board: { ...state.board, stacks },
    players: state.players.map((p) =>
      p.playerNumber === player ? { ...p, ringsInHand: p.ringsInHand + 1 } : p
    ),
  };
}

/** What the turn is after `move`, played in `before`, when it was `turn` until then. */
function kindOfTurn(
  before: GameState,
  move: Move,
  turn: QuietTurnKind | undefined
): QuietTurnKind | undefined {
  switch (move.type) {
    case 'place_ring':
    case 'overtaking_capture':
    case 'continue_capture_segment':
      return 'real';
    case 'move_stack': {
      // A turn that is already a real one before its movement began with a placement,
      // and the placed stack is the one that has to move. A single ring that lands on
      // a marker is eliminated there (RR-CANON-R091).
      const from = move.from && positionToString(move.from);
      const lost =
        turn === 'real' &&
        from !== undefined &&
        before.board.stacks.get(from)?.stackHeight === 1 &&
        before.board.markers.has(positionToString(move.to));
      if (!lost) return 'real';
      const start = beforePlacing(before, move.player, from);
      return hasRealMoveAvailable(start, move.player) ? 'declined' : 'lost';
    }
    case 'recovery_slide':
      return 'recovery';
    case 'forced_elimination':
      return turn === 'real' ? turn : 'forced';
    case 'process_line':
    case 'choose_line_option':
      return turn === 'lost' || turn === 'declined' ? 'real' : turn;
    case 'choose_territory_option':
      return turn === 'recovery' || turn === 'forced' ? turn : 'real';
    default:
      return turn;
  }
}

function afterTurn({ idle, solo }: QuietTurns, player: number, turn?: QuietTurnKind): QuietTurns {
  if (turn === 'real') {
    return { idle: [], solo: { player, turns: solo?.player === player ? solo.turns + 1 : 1 } };
  }
  return {
    idle:
      turn === 'forced' || turn === 'declined' ? [] : [...idle.filter((p) => p !== player), player],
    ...(solo && solo.player !== player && { solo }),
  };
}

/** The state after `move`, played in `before`, with its count of quiet turns. */
export function withQuietTurns(before: GameState, move: Move, after: GameState): GameState {
  if (!usesQuietRound(before)) return after;
  // A finished game keeps no count: only a quiet round itself ends one with a full count.
  if (move.type === 'swap_sides' || after.gameStatus !== 'active')
    return { ...after, quietTurns: { idle: [] } };
  const { turn: soFar, ...count } = before.quietTurns ?? { idle: [] };
  const turn = kindOfTurn(before, move, soFar);
  return {
    ...after,
    quietTurns: startsNextTurn(after, move)
      ? afterTurn(count, move.player, turn)
      : { ...count, ...(turn && { turn }) },
  };
}

/**
 * The end of the game by RR-CANON-R174 when a turn has just ended, if it is one.
 * Points and territory are checked before.
 */
export function quietTurnsVictory(state: GameState): VictoryResult | undefined {
  if (!usesQuietRound(state) || state.gameStatus !== 'active' || state.quietTurns?.turn) return;
  const quiet = evaluateQuietRound(state);
  if (quiet.isGameOver) return quiet;
  const { currentPlayer, currentPhase, quietTurns } = state;
  const solo = quietTurns?.solo;
  const needed =
    state.lpsRoundsRequired ?? state.rulesOptions?.lpsRoundsRequired ?? LPS_DEFAULT_REQUIRED_ROUNDS;
  if (
    currentPhase === 'ring_placement' &&
    solo?.player === currentPlayer &&
    solo.turns >= needed &&
    hasRealMoveAvailable(state, currentPlayer)
  )
    return { isGameOver: true, winner: currentPlayer, reason: 'last_player_standing' };
  return undefined;
}
