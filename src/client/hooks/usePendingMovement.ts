/**
 * @fileoverview usePendingMovement Hook - Pending Movement Handler
 *
 * Handles the skip_placement + movement shortcut pattern where:
 * 1. User clicks a valid landing during placement phase
 * 2. We submit skip_placement and store the intended movement
 * 3. After phase changes to movement, we auto-submit the movement
 *
 * This hook encapsulates the retry logic for when validMoves might be stale
 * after a phase change.
 *
 * @see useBackendBoardHandlers.ts
 */

import { useEffect, useRef, MutableRefObject } from 'react';
import type { BoardType, Position, Move } from '../../shared/types/game';
import { moveLeaving } from '../../shared/engine/leaveRing';
import { onlineCellMatch } from '../utils/onlineChoice';
import type { PartialMove } from './useGameActions';

interface MovementOwner {
  gameId: string;
  boardType: BoardType;
  playerNumber: number;
  /** Number of recorded actions immediately after the placement or skip. */
  movementIndex: number;
}

/**
 * Pending movement state stored in ref for cross-effect access.
 */
export interface PendingMovement {
  owner: MovementOwner;
  /** Placement option submitted before the intended landing. */
  placement: Move;
  from: Position;
  to: Position;
  /** The ring to leave on `from` instead of a marker. */
  leaves?: Move['leaves'];
  timestamp: number;
}

/**
 * Dependencies for usePendingMovement hook.
 */
export interface UsePendingMovementDeps {
  /** Null when this player cannot make or complete a shortcut. */
  owner: MovementOwner | null;
  /** Latest action recorded by the server, independent of the legal options. */
  lastMove: Move | undefined;
  /** Current game phase */
  currentPhase: string | undefined;
  /** Valid moves from the server */
  validMoves: Move[] | null;
  /** Function to submit a move to the backend */
  submitMove: (move: PartialMove) => void;
  /** Function to clear the selected position */
  setSelected: (pos: Position | undefined) => void;
  /** Function to clear valid targets */
  setValidTargets: (targets: Position[]) => void;
}

/**
 * Configuration options for pending movement behavior.
 */
export interface UsePendingMovementOptions {
  /** Timeout in ms before clearing stale pending movements (default: 10000) */
  staleTimeout?: number;
  /** Maximum retry attempts before giving up (default: 5) */
  maxRetries?: number;
}

// Different tabs can submit different placements at the same history index.
// Move ids and the sentinel coordinates used for skips can change on the server.
function matchesPlacement(pending: PendingMovement, recorded: Move | undefined): boolean {
  const { placement, owner } = pending;
  if (!recorded || recorded.player !== owner.playerNumber || recorded.type !== placement.type) {
    return false;
  }
  if (recorded.type !== 'place_ring') {
    return recorded.type === 'skip_placement' || recorded.type === 'no_placement_action';
  }
  return (
    !!recorded.to &&
    onlineCellMatch(owner.boardType)(recorded.to, placement.to) &&
    (recorded.placementCount ?? 1) === (placement.placementCount ?? 1)
  );
}

/**
 * Extract captureTarget from a move object if it's a capture move.
 */
function extractCaptureTarget(move: Move | PartialMove): Position | undefined {
  if ('captureTarget' in move && move.captureTarget) {
    return move.captureTarget as Position;
  }
  return undefined;
}

/**
 * Hook for managing pending movement state after skip_placement.
 *
 * When user clicks a valid landing during placement phase, the parent hook
 * can set the pendingMovementRef to store the intended movement. This hook
 * then watches for phase changes to 'movement' and auto-submits the move.
 *
 * @param deps - Dependencies including game phase, valid moves, and actions
 * @param options - Optional configuration for timeout and retry behavior
 * @returns Ref for setting pending movement from parent hook
 */
export function usePendingMovement(
  deps: UsePendingMovementDeps,
  options: UsePendingMovementOptions = {}
): MutableRefObject<PendingMovement | null> {
  const { owner, lastMove, currentPhase, validMoves, submitMove, setSelected, setValidTargets } =
    deps;
  const { staleTimeout = 10000, maxRetries = 5 } = options;

  // Pending movement target for skip_placement + movement shortcut
  const pendingMovementRef = useRef<PendingMovement | null>(null);
  const prevPhaseRef = useRef<string | null>(null);
  const retryCountRef = useRef<number>(0);

  // Effect to handle pending movement after skip_placement
  // Includes retry logic for when validMoves might be stale after phase change
  useEffect(() => {
    const _prevPhase = prevPhaseRef.current;
    prevPhaseRef.current = currentPhase ?? null;

    // Clear stale pending movements (older than configured timeout)
    if (pendingMovementRef.current) {
      const queued = pendingMovementRef.current.owner;
      if (
        !owner ||
        queued.gameId !== owner.gameId ||
        queued.boardType !== owner.boardType ||
        queued.playerNumber !== owner.playerNumber ||
        queued.movementIndex !== owner.movementIndex ||
        (currentPhase === 'movement' && !matchesPlacement(pendingMovementRef.current, lastMove))
      ) {
        pendingMovementRef.current = null;
        retryCountRef.current = 0;
        return;
      }
      const age = Date.now() - pendingMovementRef.current.timestamp;
      if (age > staleTimeout) {
        console.warn(
          `[PendingMovement] Clearing stale pending movement after ${staleTimeout}ms timeout`
        );
        pendingMovementRef.current = null;
        retryCountRef.current = 0;
        return;
      }
    }

    // If phase changed to movement and we have a pending target
    const shouldTryPendingMovement =
      currentPhase === 'movement' && pendingMovementRef.current && validMoves;

    if (!shouldTryPendingMovement) {
      // Reset retry count if we're no longer in movement phase or no pending movement
      if (currentPhase !== 'movement' || !pendingMovementRef.current) {
        retryCountRef.current = 0;
      }
      return;
    }

    const pending = pendingMovementRef.current;
    if (!pending) {
      return;
    }

    // Match axial offers to cube clicks, but send the server's original coordinates.
    const sameCell = onlineCellMatch(pending.owner.boardType);
    const pendingMove = moveLeaving(
      validMoves.filter(
        (m) =>
          m.player === pending.owner.playerNumber &&
          (m.type === 'move_stack' || m.type === 'overtaking_capture') &&
          m.from &&
          sameCell(m.from, pending.from) &&
          m.to &&
          sameCell(m.to, pending.to)
      ),
      pending.leaves
    );

    if (pendingMove) {
      // Success! Submit the move and clear pending state
      // For capture moves, include captureTarget from the server's move
      const captureTarget = extractCaptureTarget(pendingMove);
      pendingMovementRef.current = null;
      retryCountRef.current = 0;
      submitMove({
        type: pendingMove.type,
        from: pendingMove.from,
        to: pendingMove.to,
        captureTarget,
        ...(pendingMove.leaves && { leaves: pendingMove.leaves }),
      } as PartialMove);
      setSelected(undefined);
      setValidTargets([]);
    } else if (retryCountRef.current < maxRetries) {
      // Move not found in validMoves - this may be because validMoves is stale
      // Schedule a retry after a brief delay to allow state to settle
      retryCountRef.current += 1;
      // The effect will re-run when validMoves updates
    } else {
      // Max retries reached, clear the pending movement
      console.warn('[PendingMovement] Max retries reached, clearing pending movement');
      pendingMovementRef.current = null;
      retryCountRef.current = 0;
    }
  }, [
    owner,
    lastMove,
    currentPhase,
    validMoves,
    submitMove,
    setSelected,
    setValidTargets,
    staleTimeout,
    maxRetries,
  ]);

  return pendingMovementRef;
}
