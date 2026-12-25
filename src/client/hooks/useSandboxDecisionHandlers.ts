/**
 * @fileoverview useSandboxDecisionHandlers Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** over the sandbox engine.
 * It handles UI for player choice decisions, not rules logic.
 *
 * Canonical SSoT:
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 * - Decision types: `src/shared/types/game.ts` (PlayerChoice)
 *
 * This adapter:
 * - Ring elimination choices
 * - Territory region order choices
 * - Capture direction choices
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useRecoveryChoice } from './useRecoveryChoice';
import { useState, useCallback, useLayoutEffect, useRef } from 'react';
import type { Position, PlayerChoice, PlayerChoiceResponseFor } from '../../shared/types/game';
import { positionsEqual } from '../../shared/types/game';
import { useSandbox } from '../contexts/SandboxContext';
import type { TerritoryRegionOption } from '../components/TerritoryRegionChoiceDialog';

export interface UseSandboxDecisionHandlersOptions {
  choiceResolverRef: React.MutableRefObject<
    ((response: PlayerChoiceResponseFor<PlayerChoice>) => void) | null
  >;
  maybeRunSandboxAiIfNeeded: () => void;
  bumpSandboxTurn: () => void;
}

export interface TerritoryRegionPromptState {
  options: Array<{
    regionId: string;
    size: number;
    representativePosition: Position;
    moveId: string;
  }>;
  clickedPosition: Position;
}

export interface UseSandboxDecisionHandlersReturn extends ReturnType<typeof useRecoveryChoice> {
  /** Territory region disambiguation prompt state */
  territoryRegionPrompt: TerritoryRegionPromptState | null;
  /** Close the territory region prompt */
  closeTerritoryRegionPrompt: () => void;
  /** Confirm a territory region selection */
  confirmTerritoryRegionPrompt: (selectedOption: {
    regionId: string;
    size: number;
    representativePosition: Position;
    moveId: string;
  }) => void;
  /** Handle a cell click that might be a decision selection, returns true if handled */
  handleDecisionClick: (pos: Position) => boolean;
  /**
   * Refresh the page and start a computer's turn once the engine has acted on
   * an answer. Everything that answers a choice must call this: the page that
   * made the move may be gone, and then nothing else refreshes.
   */
  scheduleFollowUp: (answered: PlayerChoice) => void;
}

/**
 * Hook for handling player choice decisions in sandbox mode.
 */
export function useSandboxDecisionHandlers({
  choiceResolverRef,
  maybeRunSandboxAiIfNeeded,
  bumpSandboxTurn,
}: UseSandboxDecisionHandlersOptions): UseSandboxDecisionHandlersReturn {
  const {
    sandboxEngine,
    sandboxStateVersion,
    sandboxPendingChoice,
    setSandboxPendingChoice,
    sandboxCaptureChoice,
    setSandboxCaptureChoice,
    setSandboxCaptureTargets,
    setSandboxStateVersion,
  } = useSandbox();

  const recovery = useRecoveryChoice(sandboxEngine, sandboxStateVersion);
  const [regionDialog, setRegionDialog] = useState<{
    prompt: TerritoryRegionPromptState;
    choice: PlayerChoice;
    engine: typeof sandboxEngine;
    resolve: NonNullable<typeof choiceResolverRef.current>;
  } | null>(null);
  const activeDialog = useRef(regionDialog);

  useLayoutEffect(() => {
    // The same region and choice IDs can occur again, even on a different board.
    if (
      regionDialog &&
      (regionDialog.engine !== sandboxEngine ||
        regionDialog.choice !== sandboxPendingChoice ||
        regionDialog.resolve !== choiceResolverRef.current ||
        sandboxCaptureChoice)
    ) {
      setRegionDialog(null);
      return;
    }
    activeDialog.current = regionDialog;
    return () => {
      activeDialog.current = null;
    };
  }, [regionDialog, sandboxEngine, sandboxPendingChoice, sandboxCaptureChoice, choiceResolverRef]);

  const answeredPayment = useRef<PlayerChoice | null>(null);
  const followUp = useRef<number | null>(null);
  const cancelFollowUp = useCallback(() => {
    if (followUp.current !== null) {
      window.clearTimeout(followUp.current);
      followUp.current = null;
    }
  }, []);
  useLayoutEffect(() => cancelFollowUp, [sandboxEngine, cancelFollowUp]);

  const scheduleFollowUp = useCallback(
    (answered: PlayerChoice) => {
      // Clear this choice now. The engine can ask again before the next
      // tick, even with the same timestamp-based ID.
      const capture = answered.type === 'capture_direction';
      if (!capture) setSandboxPendingChoice((pending) => (pending === answered ? null : pending));

      cancelFollowUp();
      followUp.current = window.setTimeout(() => {
        followUp.current = null;
        if (choiceResolverRef.current) return;

        if (capture) bumpSandboxTurn();
        else setSandboxStateVersion((v) => v + 1);
        maybeRunSandboxAiIfNeeded();
      }, 0);
    },
    [
      cancelFollowUp,
      choiceResolverRef,
      setSandboxPendingChoice,
      bumpSandboxTurn,
      setSandboxStateVersion,
      maybeRunSandboxAiIfNeeded,
    ]
  );

  const closeTerritoryRegionPrompt = useCallback(() => {
    if (!regionDialog || activeDialog.current !== regionDialog) return;
    activeDialog.current = null;
    setRegionDialog(null);
  }, [regionDialog]);

  const confirmTerritoryRegionPrompt = useCallback(
    (selectedOption: TerritoryRegionOption) => {
      if (
        !regionDialog ||
        activeDialog.current !== regionDialog ||
        choiceResolverRef.current !== regionDialog.resolve ||
        !regionDialog.prompt.options.includes(selectedOption)
      )
        return;

      const { choice, resolve } = regionDialog;
      closeTerritoryRegionPrompt();
      choiceResolverRef.current = null;
      resolve({
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption,
      } as PlayerChoiceResponseFor<PlayerChoice>);
      scheduleFollowUp(choice);
    },
    [regionDialog, choiceResolverRef, closeTerritoryRegionPrompt, scheduleFollowUp]
  );

  /**
   * Handle a cell click that might be selecting a decision option.
   * Returns true if the click was handled as a decision, false otherwise.
   */
  const handleDecisionClick = useCallback(
    (pos: Position): boolean => {
      // Handle region_order choice
      if (sandboxPendingChoice && sandboxPendingChoice.type === 'region_order') {
        const currentChoice = sandboxPendingChoice;
        const options = (currentChoice.options ?? []) as Array<{
          regionId: string;
          size: number;
          representativePosition: Position;
          moveId: string;
          spaces?: Position[]; // RR-FIX-2026-01-12: Added for direct position matching
        }>;

        if (options.length === 0) {
          return true; // Handled but nothing to do
        }

        let selectedOption: (typeof options)[number] | undefined;

        const openDialog = (matches: TerritoryRegionOption[]) => {
          const resolve = choiceResolverRef.current;
          if (!resolve) return;
          setRegionDialog({
            prompt: { options: matches, clickedPosition: pos },
            choice: currentChoice,
            engine: sandboxEngine,
            resolve,
          });
        };

        // RR-FIX-2026-01-12: First try to match using option.spaces directly.
        // This is more reliable than looking up from territories map which may be stale.
        const optionsWithSpaces = options.filter(
          (opt): opt is TerritoryRegionOption & { spaces: Position[] } =>
            opt.spaces != null && opt.spaces.length > 0
        );
        if (optionsWithSpaces.length > 0) {
          const matchingBySpaces = optionsWithSpaces.filter((opt) =>
            opt.spaces.some((space) => positionsEqual(space, pos))
          );

          if (matchingBySpaces.length === 1) {
            selectedOption = matchingBySpaces[0];
          } else if (matchingBySpaces.length > 1) {
            // Multiple regions overlap at this cell - show disambiguation prompt
            openDialog(matchingBySpaces);
            return true;
          }
          // If no match via spaces, selectedOption remains undefined - fall through to territories lookup
        }

        // Fallback: Look up from territories map (may have stale regionIds)
        if (!selectedOption) {
          const engine = sandboxEngine;
          const state = engine?.getGameState();
          const territories = state?.board.territories;

          if (engine && state && territories && territories.size > 0) {
            // Identify which territory region(s) contain the clicked cell
            const clickedRegionIds: string[] = [];
            territories.forEach((territory, regionId) => {
              const spaces = territory.spaces ?? [];
              if (spaces.some((space) => positionsEqual(space, pos))) {
                clickedRegionIds.push(regionId);
              }
            });

            // Find all options whose regions contain the clicked cell.
            const matchingOptions = options.filter((opt) =>
              clickedRegionIds.includes(opt.regionId)
            );

            // If multiple regions overlap at this cell, show disambiguation prompt
            if (matchingOptions.length > 1) {
              openDialog(matchingOptions);
              return true;
            }

            if (matchingOptions.length === 1) {
              selectedOption = matchingOptions[0];
            }

            // Final fallback: representative-position heuristic
            if (!selectedOption) {
              territories.forEach((territory, regionId) => {
                if (selectedOption) return;
                const spaces = territory.spaces ?? [];
                const containsClick = spaces.some((space) => positionsEqual(space, pos));
                if (!containsClick) return;

                const hasRepresentative = spaces.some((space) =>
                  options.some((opt) => positionsEqual(opt.representativePosition, space))
                );
                if (hasRepresentative) {
                  selectedOption = options.find((opt) =>
                    spaces.some((space) => positionsEqual(space, opt.representativePosition))
                  );
                } else {
                  selectedOption = options.find((opt) => opt.regionId === regionId);
                }
              });
            }
          }
        }

        if (selectedOption) {
          const resolver = choiceResolverRef.current;
          if (resolver) {
            resolver({
              choiceId: currentChoice.id,
              playerNumber: currentChoice.playerNumber,
              choiceType: currentChoice.type,
              selectedOption,
            } as PlayerChoiceResponseFor<PlayerChoice>);
          }
          choiceResolverRef.current = null;
          scheduleFollowUp(currentChoice);
        }
        return true;
      }

      // Handle ring_elimination choice
      if (sandboxPendingChoice && sandboxPendingChoice.type === 'ring_elimination') {
        const currentChoice = sandboxPendingChoice;
        const options = (currentChoice.options ?? []) as Array<{ stackPosition: Position }>;
        const matching = options.find((opt) => positionsEqual(opt.stackPosition, pos));

        // A second click before React commits the answer must not turn a
        // just-resolved live choice into a direct move.
        if (answeredPayment.current === currentChoice) return true;

        // Restored territory payments have a visual choice but no waiting
        // promise. Let the ordinary phase handler apply the legal move.
        const resolver = choiceResolverRef.current;
        if (!resolver || !options.length) return false;
        if (matching) {
          answeredPayment.current = currentChoice;
          choiceResolverRef.current = null;
          resolver({
            choiceId: currentChoice.id,
            playerNumber: currentChoice.playerNumber,
            choiceType: currentChoice.type,
            selectedOption: matching,
          } as PlayerChoiceResponseFor<PlayerChoice>);
          scheduleFollowUp(currentChoice);
        }
        // A live prompt blocks unrelated clicks until the player pays.
        return true;
      }

      // Handle capture_direction choice
      if (sandboxCaptureChoice && sandboxCaptureChoice.type === 'capture_direction') {
        const currentChoice = sandboxCaptureChoice;
        const options = (currentChoice.options ?? []) as Array<{ landingPosition: Position }>;
        const matching = options.find((opt) => positionsEqual(opt.landingPosition, pos));

        if (matching) {
          const resolver = choiceResolverRef.current;
          if (resolver) {
            resolver({
              choiceId: currentChoice.id,
              playerNumber: currentChoice.playerNumber,
              choiceType: currentChoice.type,
              selectedOption: matching,
            } as PlayerChoiceResponseFor<PlayerChoice>);
          }
          choiceResolverRef.current = null;
          setSandboxCaptureChoice(null);
          setSandboxCaptureTargets([]);

          scheduleFollowUp(currentChoice);
        }
        return true;
      }

      // RR-FIX-2026-01-12: Handle line_reward_option choice with segments (graphical selection)
      if (
        sandboxPendingChoice &&
        sandboxPendingChoice.type === 'line_reward_option' &&
        sandboxPendingChoice.segments &&
        sandboxPendingChoice.segments.length > 0
      ) {
        const currentChoice = sandboxPendingChoice;
        const segments = currentChoice.segments!;

        // Find the segment containing the clicked position
        const clickedSegment = segments.find((segment) =>
          segment.positions.some((p) => positionsEqual(p, pos))
        );

        if (clickedSegment) {
          const resolver = choiceResolverRef.current;
          if (resolver) {
            // When using segments, optionId is a move ID that maps to one of the canonical options
            resolver({
              choiceId: currentChoice.id,
              playerNumber: currentChoice.playerNumber,
              choiceType: currentChoice.type,
              selectedOption: clickedSegment.optionId as
                | 'option_1_collapse_all_and_eliminate'
                | 'option_2_min_collapse_no_elimination',
            } as PlayerChoiceResponseFor<PlayerChoice>);
          }
          choiceResolverRef.current = null;
          scheduleFollowUp(currentChoice);
          return true;
        }
        // Click was not on a highlighted segment, let other handlers try
        return false;
      }

      return false;
    },
    [
      sandboxEngine,
      sandboxPendingChoice,
      sandboxCaptureChoice,
      choiceResolverRef,
      setSandboxCaptureChoice,
      setSandboxCaptureTargets,
      scheduleFollowUp,
    ]
  );

  return {
    territoryRegionPrompt: regionDialog?.prompt ?? null,
    closeTerritoryRegionPrompt,
    confirmTerritoryRegionPrompt,
    ...recovery,
    handleDecisionClick,
    scheduleFollowUp,
  };
}

export default useSandboxDecisionHandlers;
