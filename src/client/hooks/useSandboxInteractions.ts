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

import { useEffect, useEffectEvent, useLayoutEffect, useRef } from 'react';
import type {
  Move,
  Position,
  PlayerChoice,
  PlayerChoiceResponseFor,
} from '../../shared/types/game';
import { positionsEqual, positionToString } from '../../shared/types/game';
import { hasJoinedEdges } from '../../shared/engine/standardRules';
import { deriveTerritoryEliminationContext } from '../../shared/engine/turnHistory';
import { useSandbox } from '../contexts/SandboxContext';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { missedDropReason, useInvalidMoveFeedback } from './useInvalidMoveFeedback';
import { useSandboxAILoop } from './useSandboxAILoop';
import { useSandboxDecisionHandlers } from './useSandboxDecisionHandlers';
import { useSandboxRingPlacement } from './useSandboxRingPlacement';
import { useSandboxMoveHandlers } from './useSandboxMoveHandlers';
import { useRingToLeave } from './useRingToLeave';
import { PAYMENT_PREVIEW_MS, solePayment } from './solePayment';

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
  /** The host is showing the live board, not a lesson or a dialog. */
  autoPlay?: boolean;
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
  autoPlay = false,
  aiMinMoveMs = 0,
  whenShown,
}: UseSandboxInteractionsOptions) {
  const { sandboxEngine, setSandboxStateVersion, sandboxPendingChoice, setSandboxPendingChoice } =
    useSandbox();

  const applyingPayment = useRef<PlayerChoice | null>(null);
  const paymentTimer = useRef<number | undefined>(undefined);
  const activeEngine = useRef(sandboxEngine);
  const applyingForced = useRef<typeof sandboxEngine>(null);
  useLayoutEffect(() => {
    activeEngine.current = sandboxEngine;
    return () => {
      activeEngine.current = null;
      // A pending payment must not block the next board's preview timer.
      applyingPayment.current = null;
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
  const step =
    position && `${position.currentPlayer}:${position.moveHistory.length}:${position.currentPhase}`;
  // Changing the ring count replaces the placement without adding a step.
  const placedCount = position?.moveHistory[position.moveHistory.length - 1]?.placementCount;
  useLayoutEffect(clearInvalidMoveMessage, [
    step,
    placedCount,
    selected?.x,
    selected?.y,
    clearInvalidMoveMessage,
  ]);

  const ringToLeave = useRingToLeave(position, selected);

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
    handleCellContextMenu: handlePlacementMenu,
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

  // Undo creates a new engine. Let the player inspect or play the restored
  // step themselves, without disabling assistance for the rest of the game.
  const undone = useRef<{ engine: ClientSandboxEngine; length: number } | null>(null);
  const pauseAtUndo = (engine: ClientSandboxEngine) => {
    undone.current = { engine, length: engine.getGameState().moveHistory.length };
  };
  const liveHuman =
    autoPlay &&
    !aiPaused &&
    !ringPlacementCountPrompt &&
    !recoveryChoicePromptOpen &&
    !territoryRegionPrompt &&
    position?.gameStatus === 'active' &&
    position.players.some((p) => p.playerNumber === position.currentPlayer && p.type === 'human');
  const canAdvance = liveHuman && !sandboxPendingChoice;
  const timer = useRef<number | undefined>(undefined);
  const advance = useEffectEvent(async (engine: ClientSandboxEngine, expected: string) => {
    if (!canAdvance || activeEngine.current !== engine || choiceResolverRef.current) return;
    const state = engine.getGameState();
    if (
      state.gameStatus !== 'active' ||
      expected !== `${state.currentPlayer}:${state.moveHistory.length}:${state.currentPhase}` ||
      (undone.current?.engine === engine && undone.current.length === state.moveHistory.length) ||
      engine.getPlacementChoice?.() ||
      (state.currentPhase === 'ring_placement' && engine.canCurrentPlayerSwapSides())
    ) {
      return;
    }
    const moves = engine.getValidMoves(state.currentPlayer);
    // Count actions, not landing cells: the same landing can leave a marker
    // or one of the stack's rings. The engine lists each choice separately.
    if (moves.length !== 1) return;
    const [move] = moves;
    const ordinaryMovement =
      state.currentPhase === 'movement' &&
      !move.direction &&
      !state.board.edges &&
      !hasJoinedEdges(state.rulesOptions);
    const simple = ordinaryMovement && move.type === 'move_stack';
    // An initial jump can be forced in movement, never in the optional capture phase.
    const jump =
      ((ordinaryMovement && move.type === 'overtaking_capture') ||
        (state.currentPhase === 'chain_capture' && move.type === 'continue_capture_segment')) &&
      move.player === state.currentPlayer &&
      !!move.from &&
      !!move.captureTarget &&
      !!move.to;
    if (!simple && !jump && !move.type.startsWith('no_')) return;
    applyingForced.current = engine;
    try {
      await engine.applyCanonicalMove(move);
      if (activeEngine.current !== engine) return;
      clearSelection();
      bumpSandboxTurn();
      if (jump) maybeRunSandboxAiIfNeeded();
    } catch {
      if (activeEngine.current === engine) triggerInvalidMove(move.to, 'unknown');
    } finally {
      if (applyingForced.current === engine) applyingForced.current = null;
    }
  });

  useEffect(() => {
    if (!canAdvance || !sandboxEngine || !step) return;
    timer.current = window.setTimeout(() => void advance(sandboxEngine, step), 150);
    return () => window.clearTimeout(timer.current);
  }, [canAdvance, sandboxEngine, step]);

  /** Holding down on the chosen stack changes what it leaves, also while a press would add a ring. */
  const handleCellContextMenu = (pos: Position) => {
    if (ringToLeave.canChoose && selected && positionsEqual(selected, pos)) ringToLeave.next();
    else handlePlacementMenu(pos);
  };

  /** Main cell click handler for sandbox mode */
  const handleCellClick = (pos: Position, leaving = ringToLeave.now()) => {
    // Block clicks when prompts are open
    if (ringPlacementCountPrompt || recoveryChoicePromptOpen || territoryRegionPrompt) return;

    // Applying a payment can advance the engine before React retires its
    // highlight. Do not turn a double click into the next player's placement.
    if (sandboxPendingChoice && applyingPayment.current === sandboxPendingChoice) return;

    if (applyingForced.current && applyingForced.current === sandboxEngine) {
      if (choiceResolverRef.current) handleDecisionClick(pos);
      return;
    }

    // Check if this is a decision click
    if (handleDecisionClick(pos)) return;

    const engine = sandboxEngine;
    if (!engine || activeEngine.current !== engine) return;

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
    // A manual landing or pass can start before the timer fires. Do not
    // race it while the adapter is still waiting for a decision.
    if (
      (phaseBefore !== 'movement' && phaseBefore !== 'chain_capture') ||
      validTargets.some((to) => positionsEqual(to, pos))
    ) {
      window.clearTimeout(timer.current);
    }

    // A saved forced elimination has no waiting resolver. Use the engine's
    // explicit move for the chosen cap, never a normal move or a line payment.
    if (phaseBefore === 'forced_elimination') {
      if (sandboxPendingChoice || choiceResolverRef.current || current?.type !== 'human') return;
      const choice = engine
        .getValidMoves(stateBefore.currentPlayer)
        .find(
          (move) => move.type === 'forced_elimination' && move.to && positionsEqual(move.to, pos)
        );
      if (!choice) return;
      window.clearTimeout(paymentTimer.current);
      applyingForced.current = engine;
      void (async () => {
        try {
          await engine.applyCanonicalMove(choice);
        } catch {
          if (activeEngine.current === engine) triggerInvalidMove(pos, 'unknown');
          return;
        } finally {
          if (applyingForced.current === engine) applyingForced.current = null;
        }
        if (activeEngine.current !== engine) return;
        clearSelection();
        bumpSandboxTurn();
        setSandboxStateVersion((v) => v + 1);
        maybeRunSandboxAiIfNeeded();
      })();
      return;
    }

    // Pressing the chosen stack changes what it leaves behind, unless that puts another ring on it.
    if (ringToLeave.canChoose && selected && positionsEqual(selected, pos)) {
      const placed = engine.getPlacementChoice();
      const addsRing = placed
        ? engine.canAdjustPlacement(pos) && placed.current < Math.max(...placed.counts)
        : engine.getLegalPlacementCounts(pos).length > 0;
      if (!addsRing) {
        ringToLeave.next();
        return;
      }
    }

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
            // A completely blocked stack cannot be selected for movement.
            // Record the engine's required step and stop at the next choice.
            const moves = engine.getValidMoves(after.currentPlayer);
            if (moves.length === 1 && moves[0].type === 'no_movement_action') {
              await engine.applyCanonicalMove(moves[0]);
              if (activeEngine.current !== engine) return;
            } else {
              handleFirstClick(pos, leaving);
            }
          }
          bumpSandboxTurn();
          setSandboxStateVersion((v) => v + 1);
          maybeRunSandboxAiIfNeeded();
        })();
        return;
      }

      handleRingPlacementClick(pos, leaving);
      return;
    }

    // Chain-capture phase
    if (phaseBefore === 'chain_capture') {
      handleChainCaptureClick(pos, leaving);
      return;
    }

    // A repeated click adjusts this turn's single placement before movement.
    if (phaseBefore === 'movement' && engine.canAdjustPlacement?.(pos)) {
      handleRingPlacementClick(pos, leaving);
      return;
    }

    // A saved position can advance without a waiting choice resolver. Loading a
    // new board while it advances must not start the previous computer again.
    const play = async (move: Move, payment?: PlayerChoice) => {
      if (payment) applyingPayment.current = payment;
      try {
        await engine.applyCanonicalMove(move);
        if (activeEngine.current !== engine) return;
        if (payment) setSandboxPendingChoice((pending) => (pending === payment ? null : pending));
        bumpSandboxTurn();
        maybeRunSandboxAiIfNeeded();
      } finally {
        if (payment && applyingPayment.current === payment) applyingPayment.current = null;
      }
    };

    if (phaseBefore === 'movement') {
      const moves = engine.getValidMoves(stateBefore.currentPlayer);
      // Record the required empty step even if the engine returned no moves.
      if (!moves.length || (moves.length === 1 && moves[0].type === 'no_movement_action')) {
        window.clearTimeout(timer.current);
        void play(
          moves[0] ?? {
            id: `no-movement-${stateBefore.moveHistory.length + 1}`,
            type: 'no_movement_action',
            player: stateBefore.currentPlayer,
            to: { x: 0, y: 0 },
            timestamp: new Date(),
            thinkTime: 0,
            moveNumber: stateBefore.moveHistory.length + 1,
          }
        );
        return;
      }
    }

    if (phaseBefore === 'line_processing' || phaseBefore === 'territory_processing') {
      const territory = phaseBefore === 'territory_processing';
      // The engine can request a choice before React renders the question.
      if (territory && choiceResolverRef.current && !sandboxPendingChoice) return;

      const moves = engine.getValidMoves(stateBefore.currentPlayer);
      const empty = territory ? 'no_territory_action' : 'no_line_action';
      if (moves.length === 1 && moves[0].type === empty) {
        void play(moves[0]);
        return;
      }

      const payments = moves.filter((move) => move.type === 'eliminate_rings_from_stack');
      if (payments.length) {
        const chosen = payments.find((move) => move.to && positionsEqual(move.to, pos));
        if (!chosen) return;
        window.clearTimeout(paymentTimer.current);
        const prompt =
          territory && sandboxPendingChoice?.type === 'ring_elimination'
            ? sandboxPendingChoice
            : undefined;
        void play(chosen, prompt);
        return;
      }

      if (territory) {
        // Even a lone region is optional. Only a click inside it commits to payment.
        const regions = moves.filter((move) => move.type === 'choose_territory_option');
        if (regions.length) {
          const claim = regions.find((move) =>
            move.disconnectedRegions?.[0]?.spaces.some((space) => positionsEqual(space, pos))
          );
          if (!claim) return;
          setValidTargets([]);
          void play(claim);
          return;
        }
      }
    }

    const isTarget = validTargets.some((t) => positionsEqual(t, pos));

    // No selection: first click
    if (!selected) {
      handleFirstClick(pos, leaving);
      return;
    }

    // Only a freely chosen origin can be deselected. The placed stack must move.
    if (positionsEqual(selected, pos)) {
      if (
        phaseBefore === 'movement' &&
        stateBefore.mustMoveFromStackKey === positionToString(selected)
      ) {
        return;
      }
      setSelected(undefined);
      setValidTargets([]);
      engine.clearSelection();
      return;
    }

    // Click on valid target: execute move
    if (isTarget) {
      handleTargetClick(pos, leaving);
      return;
    }

    // A press on the chosen stack no longer puts it back, so a press on another one takes that.
    if (
      ringToLeave.canChoose &&
      phaseBefore === 'movement' &&
      !stateBefore.mustMoveFromStackKey &&
      engine
        .getValidMoves(stateBefore.currentPlayer)
        .some((m) => m.from && positionsEqual(m.from, pos))
    ) {
      engine.clearSelection();
      handleFirstClick(pos);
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

  // A live prompt owns its decision, even when the move that opened it
  // is still awaiting a reply. A saved board has no resolver: recheck the
  // canonical action list before going through the normal board handler.
  const pay = useEffectEvent((engine: ClientSandboxEngine, expected: string) => {
    if (!liveHuman || activeEngine.current !== engine || applyingPayment.current) return;
    const state = engine.getGameState();
    if (
      state.gameStatus !== 'active' ||
      expected !== `${state.currentPlayer}:${state.moveHistory.length}:${state.currentPhase}` ||
      (undone.current?.engine === engine && undone.current.length === state.moveHistory.length)
    ) {
      return;
    }
    const option = solePayment(sandboxPendingChoice, state.id, state.currentPlayer);
    if (sandboxPendingChoice && !option) return;
    if (choiceResolverRef.current) {
      if (option) handleDecisionClick(option.stackPosition);
      return;
    }
    if (applyingForced.current === engine) return;
    const moves = engine.getValidMoves(state.currentPlayer);
    if (moves.length !== 1) return;
    const [move] = moves;
    if (
      (move.type !== 'forced_elimination' && move.type !== 'eliminate_rings_from_stack') ||
      move.player !== state.currentPlayer ||
      !move.to ||
      (option && !positionsEqual(move.to, option.stackPosition)) ||
      // Recovery can require a buried ring rather than the highlighted cap.
      // Only a live request above identifies the exact extraction to answer.
      (state.currentPhase === 'territory_processing' &&
        deriveTerritoryEliminationContext(state, state.currentPlayer) === 'recovery')
    ) {
      return;
    }
    handleCellClick(move.to);
  });

  const paymentPhase =
    position?.currentPhase === 'forced_elimination' ||
    position?.currentPhase === 'line_processing' ||
    position?.currentPhase === 'territory_processing';
  useEffect(() => {
    if (!liveHuman || !paymentPhase || !sandboxEngine || !step) return;
    if (sandboxPendingChoice && sandboxPendingChoice.type !== 'ring_elimination') return;
    const resolve = choiceResolverRef.current;
    paymentTimer.current = window.setTimeout(() => {
      if (choiceResolverRef.current === resolve) pay(sandboxEngine, step);
    }, PAYMENT_PREVIEW_MS);
    return () => window.clearTimeout(paymentTimer.current);
  }, [liveHuman, paymentPhase, sandboxEngine, step, sandboxPendingChoice, choiceResolverRef]);

  /** A dragged stack was let go over a space it cannot land on. */
  const handleMissedDrop = (pos: Position) => {
    if (position) triggerInvalidMove(pos, missedDropReason(position.currentPhase, validTargets));
  };

  return {
    pauseAtUndo,
    ringToLeave,
    shakingCellKey,
    invalidMoveMessage,
    handleCellClick,
    handleMissedDrop,
    // The opening tap already placed one ring. Let subsequent taps reach
    // the ordinary placement editor instead of consuming the second tap
    // with the shortcut that only works before placement.
    handleCellDoubleClick:
      selected && sandboxEngine?.canAdjustPlacement?.(selected) ? undefined : handleCellDoubleClick,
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
