import { deserializeGameState } from '../../shared/engine/contracts/serialization';
import { reverseStackOrder } from '../../shared/engine/contracts/ringOrder';
import { getValidMoves, processTurn } from '../../shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../shared/engine/serviceMove';
import type { GameState, Move, Position } from '../../shared/types/game';

import { scenarioPositionError } from '../sandbox/scenarioValidation';
import type {
  ChainPuzzle,
  PuzzleBundleV1,
  PuzzleSolutionV1,
} from '../../shared/puzzles/compactChainBank';
export type {
  ChainPuzzle,
  PuzzleBundleV1,
  PuzzleSolutionV1,
  PuzzleV1,
} from '../../shared/puzzles/compactChainBank';

function startingPosition(puzzle: ChainPuzzle) {
  const { board } = puzzle.state;
  return {
    ...puzzle.state,
    moveHistory: [],
    board: { ...board, stacks: reverseStackOrder(board.stacks) },
  };
}

export function puzzleState(puzzle: ChainPuzzle): GameState {
  return deserializeGameState(startingPosition(puzzle));
}

/** Only check the index up front. An invalid position should not hide all
 * the other puzzles. Validate that position and the route when selected. */
export function readPuzzleBank(value: unknown): ChainPuzzle[] {
  const bank = value as Partial<PuzzleBundleV1> | null;
  if (
    bank?.schema_version !== 1 ||
    bank.theme !== 'chain_capture' ||
    !Array.isArray(bank.puzzles) ||
    !bank.puzzles.length ||
    bank.count !== bank.puzzles.length ||
    bank.puzzles.some((p) => typeof p?.id !== 'string' || !/^[\w-]+$/.test(p.id)) ||
    new Set(bank.puzzles.map((p) => p.id)).size !== bank.count
  )
    throw Error('Invalid chain puzzle index');
  return bank.puzzles;
}

export function puzzleIndex(bank: readonly ChainPuzzle[], id: string | null): number {
  if (id === null) return bank.length === 0 ? -1 : 0;
  return bank.findIndex((puzzle) => puzzle.id === id);
}

/** Match just the stored choice against a canonical capture. Generated IDs,
 * timing and effects are not puzzle data. The phase still matters in v1. */
export function matchesCapture(move: Move, step: PuzzleSolutionV1['moves'][number]): boolean {
  if (!step?.from || !step.to || !step.captureTarget || move.type !== step.type) return false;
  const { player, from, to, captureTarget } = step;
  return moveMatchKey(move) === moveMatchKey({ ...move, player, from, to, captureTarget });
}

/** Check a target for the puzzle list without replaying every solution.
 * Legality is still checked when the player opens a puzzle. */
export function puzzleRingTarget(puzzle: ChainPuzzle): number | null {
  if (!puzzle.solution) return null;
  const { score, moves, second_best_score: second, margin } = puzzle.solution;
  if (
    !Number.isSafeInteger(score) ||
    score < 1 ||
    score >= 36 ||
    !Number.isSafeInteger(second) ||
    second < 0 ||
    margin !== score - second ||
    margin < 1 ||
    !Array.isArray(moves) ||
    moves.length !== score
  )
    return null;
  return score;
}

export function playablePuzzle(puzzle: ChainPuzzle): GameState | null {
  try {
    // The browser projection starts at action zero. Do not silently discard a
    // malformed history when converting the stored stack order.
    const { turnNumber, moveHistory } = puzzle.state;
    if (turnNumber !== 1 || !Array.isArray(moveHistory) || moveHistory.length !== 0) return null;
    const position = startingPosition(puzzle);
    if (
      position.currentPhase !== 'movement' ||
      position.gameStatus !== 'active' ||
      position.winner != null ||
      puzzleRingTarget(puzzle) === null ||
      scenarioPositionError(position, 'hex8', 2)
    )
      return null;
    const start = deserializeGameState(position);
    let state = start;
    for (const step of puzzle.solution.moves) {
      const legal = captures(state).find((move) => matchesCapture(move, step));
      if (!legal) return null;
      state = takeSegment(state, legal);
    }
    return state.currentPhase === 'chain_capture' ? null : start;
  } catch {
    return null;
  }
}

export const sameCell = (a?: Position, b?: Position) =>
  !!a && !!b && a.x === b.x && a.y === b.y && a.z === b.z;

export function captures(state: GameState): Move[] {
  if (state.gameStatus !== 'active' || !['movement', 'chain_capture'].includes(state.currentPhase))
    return [];
  return getValidMoves(state).filter(
    (m) => m.type === 'overtaking_capture' || m.type === 'continue_capture_segment'
  );
}

export function takeSegment(state: GameState, move: Move): GameState {
  const { nextState } = processTurn(state, move, {
    skipSingleTerritoryAutoProcess: true,
    skipAutoLineProcessing: true,
  });
  return { ...nextState, moveHistory: [...state.moveHistory, move] };
}

/** The first capture is unique. Later choices can tie for the longest chain. */
export function winningMove(state: GameState, remaining: number): Move | undefined {
  if (!Number.isSafeInteger(remaining) || remaining < 1) return undefined;
  return captures(state).find((move) => {
    const next = takeSegment(state, move);
    if (remaining === 1) return next.currentPhase !== 'chain_capture';
    return next.currentPhase === 'chain_capture' && !!winningMove(next, remaining - 1);
  });
}
