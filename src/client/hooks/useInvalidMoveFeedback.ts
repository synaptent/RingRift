/**
 * ═══════════════════════════════════════════════════════════════════════════
 * useInvalidMoveFeedback Hook
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Provides enhanced feedback for invalid move attempts, including:
 * - Visual shake animation targeting a specific cell position
 * - Explanatory toast messages explaining WHY a move is invalid
 * - Screen reader announcements for accessibility
 *
 * Usage:
 * ```tsx
 * const { triggerInvalidMove, shakingCellKey, getInvalidMoveReason } = useInvalidMoveFeedback();
 *
 * const handleCellClick = (pos: Position) => {
 *   if (!isValidMove(pos)) {
 *     const reason = getInvalidMoveReason(gameState, pos);
 *     triggerInvalidMove(pos, reason);
 *     return;
 *   }
 *   // ... handle valid move
 * };
 * ```
 */

import { useState, useCallback, useEffect, useRef } from 'react';
import { toast } from 'react-hot-toast';
import type { Position, GameState, MoveType } from '../../shared/types/game';
import { positionToString } from '../../shared/types/game';
import { calculateDistance, getPathPositions } from '../../shared/engine/core';
import { hasJoinedEdges } from '../../shared/engine/standardRules';
import { useSoundOptional } from '../contexts/SoundContext';
import { onlineCellMatch } from '../utils/onlineChoice';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Reason why a move is invalid, used to generate contextual feedback
 */
export type InvalidMoveReason =
  | 'not_your_turn'
  | 'game_not_active'
  | 'spectator'
  | 'disconnected'
  | 'empty_cell_in_movement'
  | 'must_slide_marker'
  | 'opponent_stack'
  | 'jump_landing'
  | 'missed_jump'
  | 'short_landing'
  | 'out_of_range'
  | 'blocked_path'
  | 'invalid_placement_position'
  | 'stack_on_stack_not_allowed'
  | 'no_valid_moves_from_here'
  | 'must_choose_payment_stack'
  | 'must_move_forced_stack'
  | 'chain_capture_must_continue'
  | 'unknown';

/**
 * Configuration for invalid move feedback
 */
export interface InvalidMoveFeedbackConfig {
  /** Duration of shake animation in ms (default: 400) */
  shakeDurationMs?: number;
  /** Whether to show toast notifications (default: true) */
  showToast?: boolean;
  /** Whether to announce to screen readers (default: true) */
  announceToScreenReader?: boolean;
}

/**
 * Result from the useInvalidMoveFeedback hook
 */
export interface InvalidMoveFeedbackResult {
  /** The position key that should be shaking (null if none) */
  shakingCellKey: string | null;
  /** Why the last press did nothing, for a few seconds afterwards */
  invalidMoveMessage: string | null;
  /** Clear the stale reason and its cell animation when the decision changes */
  clearInvalidMoveMessage: () => void;
  /** Trigger invalid move feedback for a position with a reason */
  triggerInvalidMove: (position: Position, reason: InvalidMoveReason) => void;
  /** Clear any active shake animation */
  clearShake: () => void;
  /** Get a user-friendly explanation for an invalid move reason */
  getReasonExplanation: (reason: InvalidMoveReason) => string;
  /** Analyze game state to determine why a move to a position would be invalid */
  analyzeInvalidMove: (
    gameState: GameState | null,
    position: Position,
    options?: AnalyzeInvalidMoveOptions
  ) => InvalidMoveReason;
}

export interface AnalyzeInvalidMoveOptions {
  isPlayer?: boolean;
  isMyTurn?: boolean;
  isConnected?: boolean;
  // Allow undefined explicitly for exactOptionalPropertyTypes compatibility
  selectedPosition?: Position | null | undefined;
  validMoves?:
    | Array<{
        type?: string;
        player?: number;
        from?: Position | undefined;
        captureTarget?: Position | undefined;
        to?: Position | undefined;
      }>
    | undefined;
  mustMoveFrom?: Position | undefined;
}

// ═══════════════════════════════════════════════════════════════════════════
// Helper Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Get a user-friendly explanation for why a move is invalid
 */
export function getReasonExplanation(reason: InvalidMoveReason): string {
  switch (reason) {
    case 'not_your_turn':
      return 'It is not your turn yet.';
    case 'game_not_active':
      return 'The game is over.';
    case 'spectator':
      return 'You are watching this game, so you cannot move.';
    case 'disconnected':
      return 'Your connection dropped. You can move again once it is back.';
    case 'empty_cell_in_movement':
      return 'There is no stack there. Press a stack with your ring on top.';
    case 'must_slide_marker':
      return 'You have no stacks left. Press one of your markers to slide it.';
    case 'opponent_stack':
      return 'You can only move a stack with your ring on top.';
    case 'jump_landing':
      return 'To jump that stack, press a space beyond it.';
    case 'missed_jump':
      return 'Press beyond the stack.';
    case 'short_landing':
      return 'Too close. Try farther along the same line.';
    case 'out_of_range':
      return 'That stack cannot land there.';
    case 'blocked_path':
      return 'Something is in the way.';
    case 'invalid_placement_position':
      return 'You cannot place a ring there. Try another space.';
    case 'stack_on_stack_not_allowed':
      return 'You cannot place a ring on that stack. Try another space.';
    case 'no_valid_moves_from_here':
      return 'That stack cannot move. Pick another one.';
    case 'must_choose_payment_stack':
      return 'No ring removed. Press a marked stack.';
    case 'must_move_forced_stack':
      return 'You have to move the marked stack.';
    case 'chain_capture_must_continue':
      return 'You have to keep jumping. Choose where to land beyond the next stack.';
    case 'unknown':
    default:
      return 'You cannot do that now.';
  }
}

/** Why a stack that was dragged to a space did not land there. */
export function missedDropReason(
  phase: GameState['currentPhase'],
  landings: readonly Position[]
): InvalidMoveReason {
  if (phase === 'chain_capture') return 'chain_capture_must_continue';
  return landings.length > 0 ? 'out_of_range' : 'no_valid_moves_from_here';
}

/** Phases in which pressing a stack picks it up. */
export const canPickStacks = (phase: GameState['currentPhase']): boolean =>
  phase === 'ring_placement' ||
  phase === 'movement' ||
  phase === 'capture' ||
  phase === 'chain_capture';

/**
 * Analyze game state to determine why a position would be an invalid move
 */
export function analyzeInvalidMove(
  gameState: GameState | null,
  position: Position,
  options: AnalyzeInvalidMoveOptions = {}
): InvalidMoveReason {
  const {
    isPlayer = true,
    isMyTurn = true,
    isConnected = true,
    selectedPosition,
    validMoves = [],
    mustMoveFrom,
  } = options;

  // Connection/role checks
  if (!isPlayer) return 'spectator';
  if (!isConnected) return 'disconnected';
  if (!gameState) return 'game_not_active';
  if (gameState.gameStatus !== 'active') return 'game_not_active';
  if (!isMyTurn) return 'not_your_turn';

  const board = gameState.board;
  const phase = gameState.currentPhase;
  const posKey = positionToString(position);
  const hasStack = !!board.stacks.get(posKey);

  // Passes can carry a placeholder destination at (0, 0), also a real board cell.
  const sameCell = onlineCellMatch(board.type);
  const offeredAtCell = (type: MoveType) =>
    validMoves.some(
      (move) =>
        move.type === type &&
        (move.player === undefined || move.player === gameState.currentPlayer) &&
        !!move.to &&
        sameCell(move.to, position)
    );

  // Chain capture phase: must continue the chain
  if (phase === 'chain_capture') {
    if (!offeredAtCell('continue_capture_segment') && !offeredAtCell('overtaking_capture')) {
      return 'chain_capture_must_continue';
    }
  }

  // Forced stack must-move check
  if (mustMoveFrom) {
    const mustMoveKey = positionToString(mustMoveFrom);
    if (
      (selectedPosition && positionToString(selectedPosition) !== mustMoveKey) ||
      (!selectedPosition && posKey !== mustMoveKey)
    ) {
      return 'must_move_forced_stack';
    }
  }

  // Ring placement phase
  if (phase === 'ring_placement') {
    if (!offeredAtCell('place_ring')) {
      if (hasStack) {
        return 'stack_on_stack_not_allowed';
      }
      return 'invalid_placement_position';
    }
  }

  // Movement/capture phases
  if (phase === 'movement' || phase === 'capture') {
    if (selectedPosition || phase === 'capture') {
      const targets = validMoves.flatMap((move) =>
        move.type === 'overtaking_capture' &&
        (move.player === undefined || move.player === gameState.currentPlayer) &&
        move.from &&
        (!selectedPosition || sameCell(move.from, selectedPosition)) &&
        move.captureTarget &&
        move.to &&
        !sameCell(move.to, position)
          ? [move.captureTarget]
          : []
      );
      if (targets.some((target) => sameCell(target, position))) return 'jump_landing';

      // After moving, the player can press a landing directly. A miss on an
      // empty space should not send them back to pick another stack.
      if (
        phase === 'capture' &&
        targets.length &&
        !hasStack &&
        !offeredAtCell('overtaking_capture')
      ) {
        return 'missed_jump';
      }
    }

    // Selecting a source
    if (!selectedPosition) {
      // Recovery slides are legal only for a player who controls no stacks.
      if (validMoves.some((m) => m.type === 'recovery_slide')) {
        return 'must_slide_marker';
      }

      if (!hasStack) {
        return 'empty_cell_in_movement';
      }

      // Check if this stack has any valid moves
      const hasMovesFromHere = validMoves.some(
        (m) => m.from && positionToString(m.from) === posKey
      );
      if (!hasMovesFromHere) {
        // Check if it's an opponent's stack
        const stack = board.stacks.get(posKey);
        if (stack && stack.controllingPlayer !== gameState.currentPlayer) {
          return 'opponent_stack';
        }
        return 'no_valid_moves_from_here';
      }
    } else {
      // Already have a selection, clicking a target
      const selectedKey = positionToString(selectedPosition);
      const isValidTarget = validMoves.some(
        (m) =>
          m.from &&
          m.to &&
          positionToString(m.from) === selectedKey &&
          positionToString(m.to) === posKey
      );
      if (!isValidTarget) {
        // Suggest continuing in this direction only when the engine offers
        // a landing beyond the tap. On joined boards the route can wrap.
        const stack = board.stacks.get(selectedKey);
        if (
          phase === 'movement' &&
          !board.edges &&
          !hasJoinedEdges(gameState.rulesOptions) &&
          !hasStack &&
          stack?.controllingPlayer === gameState.currentPlayer &&
          calculateDistance(board.type, selectedPosition, position) < stack.stackHeight &&
          validMoves.some(
            (move) =>
              move.type === 'move_stack' &&
              (move.player === undefined || move.player === gameState.currentPlayer) &&
              move.from &&
              sameCell(move.from, selectedPosition) &&
              move.to &&
              getPathPositions(move.from, move.to)
                .slice(1, -1)
                .some((cell) => sameCell(cell, position))
          )
        ) {
          return 'short_landing';
        }
        return 'out_of_range';
      }
    }
  }

  return 'unknown';
}

// ═══════════════════════════════════════════════════════════════════════════
// Hook: useInvalidMoveFeedback
// ═══════════════════════════════════════════════════════════════════════════

/** Long enough to read one short sentence. */
const MESSAGE_MS = 4000;

/**
 * Hook for providing enhanced invalid move feedback with animations and toasts
 */
export function useInvalidMoveFeedback(
  config: InvalidMoveFeedbackConfig = {}
): InvalidMoveFeedbackResult {
  const { shakeDurationMs = 400, showToast = true } = config;
  const safeShakeDurationMs =
    Number.isFinite(shakeDurationMs) && shakeDurationMs >= 0 ? shakeDurationMs : 400;

  const [shakingCellKey, setShakingCellKey] = useState<string | null>(null);
  const [invalidMoveMessage, setInvalidMoveMessage] = useState<string | null>(null);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const messageTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sound = useSoundOptional();

  // Clear any existing timeout
  const clearExistingTimeout = useCallback(() => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
  }, []);

  // Ensure pending shake timeout is cleared on unmount
  useEffect(() => clearExistingTimeout, [clearExistingTimeout]);
  useEffect(
    () => () => {
      if (messageTimeoutRef.current) clearTimeout(messageTimeoutRef.current);
    },
    []
  );

  // Clear shake state
  const clearShake = useCallback(() => {
    clearExistingTimeout();
    setShakingCellKey(null);
  }, [clearExistingTimeout]);

  const clearInvalidMoveMessage = useCallback(() => {
    clearShake();
    if (messageTimeoutRef.current) clearTimeout(messageTimeoutRef.current);
    messageTimeoutRef.current = null;
    setInvalidMoveMessage(null);
  }, [clearShake]);

  // Trigger invalid move feedback
  const triggerInvalidMove = useCallback(
    (position: Position, reason: InvalidMoveReason) => {
      const posKey = positionToString(position);
      const explanation = getReasonExplanation(reason);

      // Play invalid move sound
      sound?.playSound('invalid');

      // Set shake animation
      clearExistingTimeout();
      setShakingCellKey(posKey);

      // Clear after animation completes
      timeoutRef.current = setTimeout(() => {
        timeoutRef.current = null;
        setShakingCellKey(null);
      }, safeShakeDurationMs);

      // Show toast notification
      if (!showToast) {
        setInvalidMoveMessage(explanation);
        if (messageTimeoutRef.current) clearTimeout(messageTimeoutRef.current);
        messageTimeoutRef.current = setTimeout(() => setInvalidMoveMessage(null), MESSAGE_MS);
      } else {
        // Use a consistent toast ID to prevent duplicate toasts
        toast.error(explanation, {
          id: 'invalid-move',
          duration: 2000,
          position: 'bottom-center',
          style: {
            background: '#1e293b',
            color: '#f8fafc',
            border: '1px solid rgba(239, 68, 68, 0.5)',
          },
          icon: '⚠️',
        });
      }

      // Screen reader announcement is handled by the toast library's aria-live region
      // and the sr-only announcement in the component if needed
    },
    [safeShakeDurationMs, showToast, clearExistingTimeout, sound]
  );

  return {
    shakingCellKey,
    invalidMoveMessage,
    clearInvalidMoveMessage,
    triggerInvalidMove,
    clearShake,
    getReasonExplanation,
    analyzeInvalidMove,
  };
}

export default useInvalidMoveFeedback;
