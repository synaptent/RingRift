/**
 * @fileoverview useBackendBoardSelection Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for backend game UI state.
 * It manages board selection state, not rules logic.
 *
 * Canonical SSoT:
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 * - Movement logic: `src/shared/engine/aggregates/Movement.ts`
 *
 * This adapter:
 * - Tracks currently selected cell (e.g., clicked stack for movement)
 * - Tracks highlighted cells (valid move targets)
 * - Computes mustMoveFrom position (when all moves originate from same stack)
 * - Computes chainCapturePath for visualisation during chain_capture phase
 * - Auto-highlights placement targets during ring_placement phase
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useState, useMemo, useEffect, useLayoutEffect, useCallback } from 'react';
import type { Position, GameState, Move } from '../../shared/types/game';
import { positionsEqual, positionToString } from '../../shared/types/game';
import { onlineBoardCell } from '../utils/onlineChoice';

/**
 * Board selection state managed by the hook.
 */
export interface BackendBoardSelectionState {
  /** Currently selected cell position (e.g., clicked stack) */
  selected: Position | undefined;
  /** Cells highlighted as valid targets for the current selection */
  validTargets: Position[];
  /** When all moves originate from a single stack, this is that position */
  mustMoveFrom: Position | undefined;
  /** Chain capture path for visualisation during chain_capture phase */
  chainCapturePath: Position[] | undefined;
}

/**
 * Actions for managing board selection.
 */
export interface BackendBoardSelectionActions {
  /** Set the currently selected cell */
  setSelected: (cell: Position | undefined) => void;
  /** Set the highlighted target cells */
  setValidTargets: (cells: Position[]) => void;
  /** Clear all selection state */
  clearSelection: () => void;
}

/**
 * Return type for useBackendBoardSelection hook.
 */
export interface UseBackendBoardSelectionReturn extends BackendBoardSelectionState {
  setSelected: (cell: Position | undefined) => void;
  setValidTargets: (cells: Position[]) => void;
  clearSelection: () => void;
}

function parseStackKey(key: string): Position | undefined {
  const parts = key.split(',');
  if (parts.length !== 2 && parts.length !== 3) {
    return undefined;
  }
  const nums: number[] = [];
  for (const part of parts) {
    const trimmed = part.trim();
    if (!/^-?\d+$/.test(trimmed)) {
      return undefined;
    }
    const value = Number(trimmed);
    if (!Number.isSafeInteger(value)) {
      return undefined;
    }
    nums.push(value);
  }
  return nums.length === 3 ? { x: nums[0], y: nums[1], z: nums[2] } : { x: nums[0], y: nums[1] };
}

/**
 * Custom hook for managing backend game board selection state.
 *
 * Handles:
 * - Currently selected cell (e.g., clicked stack for movement)
 * - Highlighted cells (valid move targets)
 * - MustMoveFrom derivation (when all moves from same source)
 * - Chain capture path for visualisation
 * - Auto-highlighting placement targets during ring_placement
 *
 * Extracted from BackendGameHost to reduce component complexity.
 *
 * @param gameState - Current game state from backend
 * @param validMoves - Array of valid moves from backend (can be null)
 * @param isSendingMove - A move has left and the server has yet to answer
 * @returns Object with selection state and actions
 */
export function useBackendBoardSelection(
  gameState: GameState | null,
  validMoves: Move[] | null,
  isSendingMove = false
): UseBackendBoardSelectionReturn {
  // Currently selected cell on the board
  const [selected, setSelected] = useState<Position | undefined>(undefined);

  // Valid target positions for the current selection
  const [validTargets, setValidTargets] = useState<Position[]>([]);

  // A press on an already selected stack can spend a ring. Reset before
  // committing handlers for a new decision, even if a missed round brings
  // the same player back to the same phase. Clock updates keep the selection.
  const decision = gameState
    ? [
        gameState.id,
        gameState.gameStatus,
        gameState.currentPlayer,
        gameState.currentPhase,
        gameState.moveHistory?.length,
      ].join(':')
    : null;
  const [selectionDecision, setSelectionDecision] = useState(decision);
  if (selectionDecision !== decision) {
    setSelectionDecision(decision);
    setSelected(undefined);
    setValidTargets([]);
  }

  // Clear all selection state
  const clearSelection = useCallback(() => {
    setSelected(undefined);
    setValidTargets([]);
  }, []);

  // A reconnect can mix axial and cube cells in one list. Compare and draw
  // board cells here, keeping the original moves for submission.
  const movementCells = useMemo(() => {
    if (
      !gameState ||
      !Array.isArray(validMoves) ||
      (gameState.currentPhase !== 'movement' && gameState.currentPhase !== 'capture')
    )
      return [];
    return validMoves.flatMap((move) => {
      if (
        move.player !== gameState.currentPlayer ||
        !move.from ||
        !move.to ||
        (move.type !== 'move_stack' && move.type !== 'overtaking_capture')
      )
        return [];
      return [
        {
          from: onlineBoardCell(move.from, gameState.boardType),
          to: onlineBoardCell(move.to, gameState.boardType),
        },
      ];
    });
  }, [gameState, validMoves]);

  // Must-move stack highlighting: prioritize server-provided mustMoveFromStackKey
  // (set after ring placement), otherwise infer from validMoves when all moves
  // originate from the same stack.
  const mustMoveFrom: Position | undefined = useMemo(() => {
    if (!gameState) return undefined;

    // Priority 1: Use server-provided mustMoveFromStackKey (set after ring placement)
    if (gameState.mustMoveFromStackKey) {
      const parsed = parseStackKey(gameState.mustMoveFromStackKey);
      if (parsed) {
        return onlineBoardCell(parsed, gameState.boardType);
      }
    }

    const first = movementCells[0]?.from;
    return first && movementCells.every(({ from }) => positionsEqual(from, first))
      ? first
      : undefined;
  }, [gameState, movementCells]);

  // Extract chain capture path for visualisation during chain_capture phase.
  // The path includes the starting position and all landing positions visited
  // in order, mirroring the sandbox host semantics so overlays remain
  // consistent between backend and local games.
  const chainCapturePath: Position[] | undefined = useMemo(() => {
    if (!gameState || gameState.currentPhase !== 'chain_capture') {
      return undefined;
    }

    const moveHistory = gameState.moveHistory;
    if (!moveHistory || moveHistory.length === 0) {
      return undefined;
    }

    const currentPlayerNumber = gameState.currentPlayer;
    const path: Position[] = [];

    for (let i = moveHistory.length - 1; i >= 0; i--) {
      const move = moveHistory[i];
      if (!move) continue;

      if (
        move.player !== currentPlayerNumber ||
        (move.type !== 'overtaking_capture' && move.type !== 'continue_capture_segment')
      ) {
        break;
      }

      if (move.to) {
        path.unshift(move.to);
      }

      if (move.type === 'overtaking_capture') {
        if (move.from) {
          path.unshift(move.from);
        }
        break;
      }
    }

    return path.length >= 2 ? path : undefined;
  }, [gameState]);

  // Auto-highlight valid placement targets during ring_placement
  // Extract currentPhase to avoid optional chaining in dependency array
  const currentPhase = gameState?.currentPhase;

  useEffect(() => {
    // A picked stack or pending placement owns its landing cells. Replacing
    // those with placement cells can turn a missed drag into a ring placement.
    if (!gameState || currentPhase !== 'ring_placement' || selected) return;

    if (Array.isArray(validMoves) && validMoves.length > 0) {
      const placementTargets = validMoves
        .filter((m) => m.type === 'place_ring' && m.to !== undefined)
        .map((m) => m.to as Position);

      setValidTargets((prev) => {
        if (prev.length !== placementTargets.length) return placementTargets;
        const allMatch = prev.every((p) => placementTargets.some((pt) => positionsEqual(p, pt)));
        return allMatch ? prev : placementTargets;
      });
    } else {
      // Only clear if not already empty, avoiding unnecessary re-renders
      setValidTargets((prev) => (prev.length === 0 ? prev : []));
    }
  }, [currentPhase, validMoves, gameState, selected]);

  // Auto-select mustMoveFrom stack and highlight valid targets during movement phase.
  // This provides the same UX as the sandbox where the player can immediately
  // click a landing position after ring placement.
  const isMovementPhase = currentPhase === 'movement';
  const hasMustMoveFrom = !!mustMoveFrom;

  // Before the browser paints, or the page would briefly show a stack that has
  // to move and nowhere to go. A refused move picks the stack again.
  useLayoutEffect(() => {
    // Only auto-select during movement phase when mustMoveFrom is set
    if (isSendingMove || !isMovementPhase || !hasMustMoveFrom || !mustMoveFrom) return;
    if (!Array.isArray(validMoves) || validMoves.length === 0) return;

    // Auto-select the mustMoveFrom position
    setSelected((prev) => {
      if (prev && positionsEqual(prev, mustMoveFrom)) return prev;
      return mustMoveFrom;
    });

    const targets = new Map<string, Position>();
    for (const { from, to } of movementCells) {
      if (positionsEqual(from, mustMoveFrom)) targets.set(positionToString(to), to);
    }
    const landings = [...targets.values()];

    setValidTargets((prev) => {
      if (prev.length === landings.length && prev.every((p) => targets.has(positionToString(p)))) {
        return prev;
      }
      return landings;
    });
  }, [
    decision,
    isMovementPhase,
    hasMustMoveFrom,
    mustMoveFrom,
    movementCells,
    validMoves,
    isSendingMove,
  ]);

  return {
    selected,
    // A refresh may briefly withdraw the move list. Hide the marks while
    // waiting without discarding the selection's landing distances.
    validTargets:
      currentPhase === 'ring_placement' && selected && !validMoves?.length ? [] : validTargets,
    mustMoveFrom,
    chainCapturePath,
    setSelected,
    setValidTargets,
    clearSelection,
  };
}

export default useBackendBoardSelection;
