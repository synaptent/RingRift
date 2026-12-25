/**
 * @fileoverview useSandboxInteractions Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** over the sandbox engine.
 * It coordinates UI interactions, not rules logic.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 *
 * This adapter:
 * - Composes sub-hooks for AI turns, decisions, placement, movement
 * - Orchestrates main cell click routing logic
 * - Manages selection state and UI feedback
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useEffect, useLayoutEffect, useRef } from 'react';
import type { Position, PlayerChoice, PlayerChoiceResponseFor } from '../../shared/types/game';
import { positionsEqual } from '../../shared/types/game';
import { useSandbox } from '../contexts/SandboxContext';
import { missedDropReason, useInvalidMoveFeedback } from './useInvalidMoveFeedback';
import { useSandboxAILoop } from './useSandboxAILoop';
import { useSandboxDecisionHandlers } from './useSandboxDecisionHandlers';
import { useSandboxRingPlacement } from './useSandboxRingPlacement';
import { useSandboxMoveHandlers } from './useSandboxMoveHandlers';

interface UseSandboxInteractionsOptions {
  selected: Position | undefined;
  setSelected: (pos: Position | undefined) => void;
  validTargets: Position[];
  setValidTargets: (cells: Position[]) => void;
  choiceResolverRef: React.MutableRefObject<
    ((response: PlayerChoiceResponseFor<PlayerChoice>) => void) | null
  >;
  /** Hold the computers, and how long each of their moves stays up. */
  aiPaused?: boolean;
  aiMinMoveMs?: number;
  /** Resolves once the board has shown that many moves. */
  whenShown?: ((moves: number) => Promise<void>) | undefined;
}

export function useSandboxInteractions({
  selected,
  setSelected,
  validTargets,
  setValidTargets,
  choiceResolverRef,
  aiPaused = false,
  aiMinMoveMs = 0,
  whenShown,
}: UseSandboxInteractionsOptions) {
  const { sandboxEngine, setSandboxStateVersion, sandboxPendingChoice, setSandboxPendingChoice } =
    useSandbox();

  const applyingPayment = useRef<PlayerChoice | null>(null);
  const activeEngine = useRef(sandboxEngine);
  useLayoutEffect(() => {
    activeEngine.current = sandboxEngine;
    return () => {
      activeEngine.current = null;
    };
  }, [sandboxEngine]);

  // Invalid move feedback
  const {
    shakingCellKey,
    invalidMoveMessage,
    clearInvalidMoveMessage,
    triggerInvalidMove,
    analyzeInvalidMove,
  } = useInvalidMoveFeedback({ showToast: false });

  // A reason belongs to the position it was given for.
  const position = sandboxEngine?.getGameState();
  const step = position && `${position.moveHistory.length}:${position.currentPhase}`;
  useEffect(clearInvalidMoveMessage, [step, clearInvalidMoveMessage]);

  // AI turn management
  const { bumpSandboxTurn, maybeRunSandboxAiIfNeeded, runSandboxAiTurnLoop } = useSandboxAILoop({
    setSelected,
    setValidTargets,
    paused: aiPaused,
    minMoveMs: aiMinMoveMs,
    whenShown,
  });

  // Decision handlers
  const {
    territoryRegionPrompt,
    closeTerritoryRegionPrompt,
    confirmTerritoryRegionPrompt,
    recoveryChoicePromptOpen,
    recoveryChoices,
    resolveRecoveryChoice,
    requestRecoveryChoice,
    handleDecisionClick,
    scheduleFollowUp,
  } = useSandboxDecisionHandlers({
    choiceResolverRef,
    maybeRunSandboxAiIfNeeded,
    bumpSandboxTurn,
  });

  // Ring placement handlers
  const {
    ringPlacementCountPrompt,
    closeRingPlacementCountPrompt,
    confirmRingPlacementCountPrompt,
    handleCellDoubleClick,
    handleCellContextMenu,
  } = useSandboxRingPlacement({
    setSelected,
    setValidTargets,
    bumpSandboxTurn,
    ringPlacementCountPrompt: null,
    recoveryChoicePromptOpen,
  });

  // Move handlers
  const { handleRingPlacementClick, handleChainCaptureClick, handleFirstClick, handleTargetClick } =
    useSandboxMoveHandlers({
      sandboxEngine,
      selected,
      setSelected,
      validTargets,
      setValidTargets,
      bumpSandboxTurn,
      setSandboxStateVersion,
      maybeRunSandboxAiIfNeeded,
      requestRecoveryChoice,
      analyzeInvalidMove,
      triggerInvalidMove,
    });

  /** Explicit selection clearer for touch-centric controls */
  const clearSelection = () => {
    setSelected(undefined);
    setValidTargets([]);
    sandboxEngine?.clearSelection();
  };

  /** Main cell click handler for sandbox mode */
  const handleCellClick = (pos: Position) => {
    // Block clicks when prompts are open
    if (ringPlacementCountPrompt || recoveryChoicePromptOpen || territoryRegionPrompt) return;

    // Applying a payment can advance the engine before React retires its
    // highlight. Do not turn a double click into the next player's placement.
    if (sandboxPendingChoice && applyingPayment.current === sandboxPendingChoice) return;

    // Check if this is a decision click
    if (handleDecisionClick(pos)) return;

    const engine = sandboxEngine;
    if (!engine) return;

    const stateBefore = engine.getGameState();
    const current = stateBefore.players.find(
      (p: { playerNumber: number; type?: string }) => p.playerNumber === stateBefore.currentPlayer
    );

    // If it's an AI player's turn, run AI instead
    if (stateBefore.gameStatus === 'active' && current?.type === 'ai') {
      maybeRunSandboxAiIfNeeded();
      return;
    }

    const phaseBefore = stateBefore.currentPhase;

    // Ring placement phase
    if (phaseBefore === 'ring_placement') {
      // RR-FIX-2026-01-12: Handle stuck ring_placement phase for human players.
      // When a player has rings in hand but no valid placements (all blocked or violate
      // no-dead-placement) and no stacks to skip to movement, auto-apply no_placement_action.
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);
      const hasOnlyNoPlacementAction =
        validMoves.length === 1 && validMoves[0].type === 'no_placement_action';

      if (hasOnlyNoPlacementAction) {
        // A loaded game may still need the empty placement step. Keep the
        // press for movement only if that step left the same person to play.
        void (async () => {
          await engine.applyCanonicalMove(validMoves[0]);
          if (activeEngine.current !== engine) return;
          const after = engine.getGameState();
          if (
            current?.ringsInHand === 0 &&
            after.id === stateBefore.id &&
            after.gameStatus === 'active' &&
            after.currentPlayer === stateBefore.currentPlayer &&
            after.currentPhase === 'movement' &&
            after.moveHistory.length === stateBefore.moveHistory.length + 1 &&
            after.moveHistory[after.moveHistory.length - 1]?.type === 'no_placement_action'
          ) {
            handleFirstClick(pos);
          }
          bumpSandboxTurn();
          setSandboxStateVersion((v) => v + 1);
          maybeRunSandboxAiIfNeeded();
        })();
        return;
      }

      handleRingPlacementClick(pos);
      return;
    }

    // Chain-capture phase
    if (phaseBefore === 'chain_capture') {
      handleChainCaptureClick(pos);
      return;
    }

    // A repeated click adjusts this turn's single placement before movement.
    if (phaseBefore === 'movement' && engine.canAdjustPlacement?.(pos)) {
      handleRingPlacementClick(pos);
      return;
    }

    // Movement phase - auto-apply no_movement_action when no valid moves exist
    // RR-FIX-2026-01-12: Handle stuck movement phase for human players.
    // When a player has no movements, captures, or recovery options, we must
    // apply a no_movement_action move to progress to line_processing.
    // This eventually leads to forced_elimination if the player has no actions all turn.
    if (phaseBefore === 'movement') {
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);

      // RR-FIX-2026-01-12: Also handle when getValidMoves returns [no_movement_action]
      // instead of an empty array. This happens when the player has no stacks.
      const hasOnlyNoMovementAction =
        validMoves.length === 1 && validMoves[0].type === 'no_movement_action';

      if (validMoves.length === 0 || hasOnlyNoMovementAction) {
        // No valid moves in movement phase - apply no_movement_action
        const noMovementAction = hasOnlyNoMovementAction
          ? validMoves[0]
          : {
              id: `no-movement-${stateBefore.moveHistory.length + 1}`,
              type: 'no_movement_action' as const,
              player: stateBefore.currentPlayer,
              to: { x: 0, y: 0 },
              timestamp: new Date(),
              thinkTime: 0,
              moveNumber: stateBefore.moveHistory.length + 1,
            };
        void (async () => {
          await engine.applyCanonicalMove(noMovementAction);
          bumpSandboxTurn();
          setSandboxStateVersion((v) => v + 1);
          maybeRunSandboxAiIfNeeded();
        })();
        return;
      }

      // Fall through to normal click handling if there are valid moves
    }

    // Territory processing phase - auto-apply no_territory_action when no regions to process
    // RR-FIX-2025-01-10: Handle stuck territory_processing phase for human players
    if (phaseBefore === 'territory_processing') {
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);

      // Check if the only valid move is no_territory_action (no regions to process)
      const hasOnlyNoTerritoryAction =
        validMoves.length === 1 && validMoves[0].type === 'no_territory_action';

      if (hasOnlyNoTerritoryAction) {
        // Auto-apply the no_territory_action move to advance the game
        void (async () => {
          await engine.applyCanonicalMove(validMoves[0]);
          bumpSandboxTurn();
          setSandboxStateVersion((v) => v + 1);
          maybeRunSandboxAiIfNeeded();
        })();
        return;
      }

      // Check for elimination moves - let player click on their stacks
      const eliminationMoves = validMoves.filter((m) => m.type === 'eliminate_rings_from_stack');
      if (eliminationMoves.length > 0) {
        const matchingElim = eliminationMoves.find((m) => m.to && positionsEqual(m.to, pos));
        if (matchingElim) {
          const payment =
            sandboxPendingChoice?.type === 'ring_elimination' ? sandboxPendingChoice : null;
          applyingPayment.current = payment;
          void (async () => {
            try {
              await engine.applyCanonicalMove(matchingElim);
              if (payment) {
                setSandboxPendingChoice((pending) => (pending === payment ? null : pending));
              }
              bumpSandboxTurn();
              setSandboxStateVersion((v) => v + 1);
              maybeRunSandboxAiIfNeeded();
            } finally {
              if (applyingPayment.current === payment) applyingPayment.current = null;
            }
          })();
          return;
        }
        // Click wasn't on an elimination target - don't process further
        return;
      }

      // RR-FIX-2026-01-11: Handle choose_territory_option moves for disconnected regions.
      // When there are disconnected territory regions to process, let the player click
      // anywhere to claim them. Auto-apply if there's only one option.
      const territoryOptionMoves = validMoves.filter((m) => m.type === 'choose_territory_option');
      if (territoryOptionMoves.length > 0) {
        if (territoryOptionMoves.length === 1) {
          // Only one region to claim - auto-apply on any click
          // Clear validTargets so elimination targets can be computed after the move
          setValidTargets([]);
          void (async () => {
            await engine.applyCanonicalMove(territoryOptionMoves[0]);
            bumpSandboxTurn();
            setSandboxStateVersion((v) => v + 1);
            maybeRunSandboxAiIfNeeded();
          })();
          return;
        }

        // Multiple regions - check if click is within any move's disconnected region.
        // RR-FIX-2026-01-12: Use move.disconnectedRegions[0].spaces directly instead of
        // board.territories, which may not accurately represent the disconnected regions
        // being offered for processing. Each choose_territory_option move carries its
        // own region definition in disconnectedRegions[0].
        for (const move of territoryOptionMoves) {
          // Get the region's spaces from the move itself
          const regionSpaces = move.disconnectedRegions?.[0]?.spaces ?? [];
          if (regionSpaces.length === 0) continue;

          // Check if the clicked position is within this move's region
          const clickedInRegion = regionSpaces.some((space) => positionsEqual(space, pos));
          if (clickedInRegion) {
            // Clear validTargets so elimination targets can be computed after the move
            setValidTargets([]);
            void (async () => {
              await engine.applyCanonicalMove(move);
              bumpSandboxTurn();
              setSandboxStateVersion((v) => v + 1);
              maybeRunSandboxAiIfNeeded();
            })();
            return;
          }
        }
        // Click wasn't in any claimable region - don't process further
        return;
      }

      // Fall through to normal handling if there are region choices (handled by handleDecisionClick)
    }

    // Line processing phase - auto-apply no_line_action when no lines to process
    // RR-FIX-2025-01-10: Handle stuck line_processing phase for human players
    if (phaseBefore === 'line_processing') {
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);

      // Check if the only valid move is no_line_action (no lines to process)
      const hasOnlyNoLineAction =
        validMoves.length === 1 && validMoves[0].type === 'no_line_action';

      if (hasOnlyNoLineAction) {
        // Auto-apply the no_line_action move to advance the game
        void (async () => {
          await engine.applyCanonicalMove(validMoves[0]);
          bumpSandboxTurn();
          setSandboxStateVersion((v) => v + 1);
          maybeRunSandboxAiIfNeeded();
        })();
        return;
      }

      // Check for elimination moves - let player click on their stacks
      const eliminationMoves = validMoves.filter((m) => m.type === 'eliminate_rings_from_stack');
      if (eliminationMoves.length > 0) {
        const matchingElim = eliminationMoves.find((m) => m.to && positionsEqual(m.to, pos));
        if (matchingElim) {
          void (async () => {
            await engine.applyCanonicalMove(matchingElim);
            bumpSandboxTurn();
            setSandboxStateVersion((v) => v + 1);
            maybeRunSandboxAiIfNeeded();
          })();
          return;
        }
        // Click wasn't on an elimination target - don't process further
        return;
      }

      // Fall through to normal handling if there are line choices
    }

    const isTarget = validTargets.some((t) => positionsEqual(t, pos));

    // No selection: first click
    if (!selected) {
      handleFirstClick(pos);
      return;
    }

    // Clicking same cell clears selection
    if (positionsEqual(selected, pos)) {
      setSelected(undefined);
      setValidTargets([]);
      engine.clearSelection();
      return;
    }

    // Click on valid target: execute move
    if (isTarget) {
      handleTargetClick(pos);
      return;
    }

    // Invalid click while selection is active
    if (phaseBefore === 'movement' || phaseBefore === 'capture') {
      const validMoves = engine.getValidMoves(stateBefore.currentPlayer);
      const reason = analyzeInvalidMove(stateBefore, pos, {
        isPlayer: true,
        isMyTurn: true,
        isConnected: true,
        selectedPosition: selected,
        validMoves,
      });
      triggerInvalidMove(pos, reason);
    }
  };

  /** A dragged stack was let go over a space it cannot land on. */
  const handleMissedDrop = (pos: Position) => {
    if (position) triggerInvalidMove(pos, missedDropReason(position.currentPhase, validTargets));
  };

  return {
    shakingCellKey,
    invalidMoveMessage,
    handleCellClick,
    handleMissedDrop,
    handleCellDoubleClick,
    handleCellContextMenu,
    maybeRunSandboxAiIfNeeded,
    runSandboxAiTurnLoop,
    clearSelection,
    ringPlacementCountPrompt,
    closeRingPlacementCountPrompt,
    confirmRingPlacementCountPrompt,
    recoveryChoicePromptOpen,
    recoveryChoices,
    resolveRecoveryChoice,
    territoryRegionPrompt,
    closeTerritoryRegionPrompt,
    confirmTerritoryRegionPrompt,
    scheduleFollowUp,
  };
}
