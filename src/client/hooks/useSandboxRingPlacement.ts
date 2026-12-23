/**
 * @fileoverview useSandboxRingPlacement Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** over the sandbox engine.
 * It handles UI for ring placement interactions, not rules logic.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Placement logic: `src/shared/engine/aggregates/Placement.ts`
 *
 * This adapter:
 * - Double-click for quick 2-ring placement
 * - Context menu for custom ring count placement
 * - Ring placement count prompt state
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useState, useCallback, useEffect, useRef } from 'react';
import type { GameState, Position } from '../../shared/types/game';
import { positionToString } from '../../shared/types/game';
import { useSandbox } from '../contexts/SandboxContext';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';

function canInteractWithRingPlacement(state: GameState): boolean {
  if (state.gameStatus !== 'active' || state.currentPhase !== 'ring_placement') {
    return false;
  }
  const player = state.players.find((p) => p.playerNumber === state.currentPlayer);
  return !!player && player.type !== 'ai' && player.ringsInHand > 0;
}

export interface RingPlacementCountPromptState {
  position: Position;
  maxCount: number;
  legalCounts: number[];
  isStackPlacement: boolean;
}

export interface UseSandboxRingPlacementOptions {
  setSelected: (pos: Position | undefined) => void;
  setValidTargets: (cells: Position[]) => void;
  bumpSandboxTurn: () => void;
  ringPlacementCountPrompt: RingPlacementCountPromptState | null;
  recoveryChoicePromptOpen: boolean;
}

export interface UseSandboxRingPlacementReturn {
  /** Ring placement count prompt state */
  ringPlacementCountPrompt: RingPlacementCountPromptState | null;
  /** Set the ring placement count prompt */
  setRingPlacementCountPrompt: React.Dispatch<
    React.SetStateAction<RingPlacementCountPromptState | null>
  >;
  /** Close the ring placement count prompt */
  closeRingPlacementCountPrompt: () => void;
  /** Confirm ring placement with specified count */
  confirmRingPlacementCountPrompt: (count: number) => void;
  /** Handle double-click for quick placement */
  handleCellDoubleClick: (pos: Position) => void;
  /** Handle context menu for custom placement */
  handleCellContextMenu: (pos: Position) => void;
}

/**
 * Hook for handling ring placement interactions in sandbox mode.
 */
export function useSandboxRingPlacement({
  setSelected,
  setValidTargets,
  bumpSandboxTurn,
  ringPlacementCountPrompt: externalPrompt,
  recoveryChoicePromptOpen,
}: UseSandboxRingPlacementOptions): UseSandboxRingPlacementReturn {
  const { sandboxEngine } = useSandbox();

  const [ringPlacementCountPrompt, setRingPlacementCountPrompt] =
    useState<RingPlacementCountPromptState | null>(null);
  const isMountedRef = useRef(true);
  const latestEngineRef = useRef<ClientSandboxEngine | null>(sandboxEngine);
  const placementInFlightRef = useRef(false);

  latestEngineRef.current = sandboxEngine;

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const executePlacement = useCallback(
    (engine: ClientSandboxEngine, pos: Position, count: number) => {
      if (placementInFlightRef.current) {
        return;
      }
      placementInFlightRef.current = true;

      void (async () => {
        try {
          const placed = await engine.tryPlaceRings(pos, count);
          if (!placed || !isMountedRef.current || latestEngineRef.current !== engine) {
            return;
          }

          setSelected(pos);
          const targets = engine.getValidLandingPositionsForCurrentPlayer(pos);
          setValidTargets(targets);
          bumpSandboxTurn();
        } catch (err) {
          console.error('Failed to place rings in sandbox', err);
        } finally {
          placementInFlightRef.current = false;
        }
      })();
    },
    [setSelected, setValidTargets, bumpSandboxTurn]
  );

  const closeRingPlacementCountPrompt = useCallback(() => {
    setRingPlacementCountPrompt(null);
  }, []);

  const confirmRingPlacementCountPrompt = useCallback(
    (count: number) => {
      const engine = sandboxEngine;
      const prompt = externalPrompt ?? ringPlacementCountPrompt;
      if (!engine || !prompt) {
        setRingPlacementCountPrompt(null);
        return;
      }

      if (!Number.isInteger(count) || !prompt.legalCounts.includes(count)) {
        return;
      }

      const state = engine.getGameState();
      if (!canInteractWithRingPlacement(state)) {
        setRingPlacementCountPrompt(null);
        return;
      }

      setRingPlacementCountPrompt(null);
      executePlacement(engine, prompt.position, count);
    },
    [sandboxEngine, externalPrompt, ringPlacementCountPrompt, executePlacement]
  );

  /**
   * Sandbox double-click handler: implements the richer placement semantics
   * for the local sandbox during the ring_placement phase.
   *
   * - Empty cells: attempt a 2-ring placement (falling back to 1 ring if
   *   necessary) and then highlight movement targets from the new stack.
   * - Occupied cells: attempt a single-ring placement onto the stack and
   *   then highlight movement targets from that stack.
   */
  const handleCellDoubleClick = useCallback(
    (pos: Position) => {
      const engine = sandboxEngine;
      if (!engine || placementInFlightRef.current) return;

      // Use external prompt check if available, otherwise use internal state
      const activePrompt = externalPrompt ?? ringPlacementCountPrompt;
      if (activePrompt || recoveryChoicePromptOpen) {
        return;
      }

      const state = engine.getGameState();
      if (!canInteractWithRingPlacement(state)) {
        return;
      }

      const counts = engine.getLegalPlacementCounts(pos);
      if (!counts.length) return;
      const desired = counts.includes(2) ? 2 : counts[0];
      // After a successful placement, we are now in the movement step for
      // this player, and the placed/updated stack must move. Highlight its
      // legal landing targets so the user can complete the turn.
      executePlacement(engine, pos, desired);
    },
    [
      sandboxEngine,
      externalPrompt,
      ringPlacementCountPrompt,
      recoveryChoicePromptOpen,
      executePlacement,
    ]
  );

  /**
   * Sandbox context-menu handler (right-click / long-press proxy): prompts
   * the user for a ring-count to place at the clicked position, then applies
   * that placement via tryPlaceRings when legal.
   */
  const handleCellContextMenu = useCallback(
    (pos: Position) => {
      const engine = sandboxEngine;
      if (!engine || placementInFlightRef.current) return;

      // Use external prompt check if available, otherwise use internal state
      const activePrompt = externalPrompt ?? ringPlacementCountPrompt;
      if (activePrompt || recoveryChoicePromptOpen) {
        return;
      }

      const state = engine.getGameState();
      if (!canInteractWithRingPlacement(state)) {
        return;
      }

      const board = state.board;
      const key = positionToString(pos);
      const stack = board.stacks.get(key);

      const isOccupied = !!stack && stack.rings.length > 0;
      const legalCounts = engine.getLegalPlacementCounts(pos);
      if (!legalCounts.length) return;
      if (legalCounts.length === 1) {
        executePlacement(engine, pos, legalCounts[0]);
        return;
      }

      // Show prompt for custom ring count selection
      setRingPlacementCountPrompt({
        position: pos,
        maxCount: Math.max(...legalCounts),
        legalCounts,
        isStackPlacement: isOccupied,
      });
    },
    [
      sandboxEngine,
      externalPrompt,
      ringPlacementCountPrompt,
      recoveryChoicePromptOpen,
      executePlacement,
    ]
  );

  return {
    ringPlacementCountPrompt,
    setRingPlacementCountPrompt,
    closeRingPlacementCountPrompt,
    confirmRingPlacementCountPrompt,
    handleCellDoubleClick,
    handleCellContextMenu,
  };
}

export default useSandboxRingPlacement;
