/**
 * Tutorial Hints Hook
 *
 * Manages contextual hints for the "Learn the Basics" tutorial mode.
 * Triggers hints when entering new game phases for the first time.
 */

import { useState, useEffect, useCallback, useMemo } from 'react';
import type { GameState, GamePhase } from '../../shared/types/game';
import { hasAnyRecoveryMove } from '../../shared/engine/aggregates/RecoveryAggregate';
import type { TeachingTopic } from '../components/TeachingOverlay';

export interface TutorialHint {
  /** Game phase that triggered this hint */
  phase: GamePhase;
  /** Title shown in the hint banner */
  title: string;
  /** Main message explaining what to do */
  message: string;
  /** Teaching topic to open when "Learn More" is clicked */
  topic: TeachingTopic;
  /** Icon for the hint */
  icon: string;
}

/** Maps game phases to their corresponding teaching topics */
const PHASE_TO_TOPIC: Partial<Record<GamePhase, TeachingTopic>> = {
  ring_placement: 'ring_placement',
  movement: 'stack_movement',
  capture: 'capturing',
  chain_capture: 'chain_capture',
  line_processing: 'line_bonus',
  territory_processing: 'territory',
  forced_elimination: 'forced_elimination',
};

/** Hint content for each phase */
const PHASE_HINTS: Partial<Record<GamePhase, Omit<TutorialHint, 'phase' | 'topic'>>> = {
  ring_placement: {
    title: 'Place Your Rings',
    message:
      'Click any empty cell to place up to 3 rings, or click an existing stack to add 1 ring on top. You cannot place if it would leave you with no legal moves. Place adjacent to your own rings to build connected groups for territory. You have limited rings - use them wisely!',
    icon: '🎯',
  },
  movement: {
    title: 'Move Your Stacks',
    message:
      'Click your stack, then a highlighted destination. Move in a straight line in any available direction at least as many spaces as your stack is tall (height 2 = move 2+ spaces). Collapsed territory blocks your path, and rings or stacks cannot be landed on and can only be jumped over and overtaken (capturing the top ring), but you can land on markers (this eliminates your top ring) or any empty space. Any markers you travel over will flip to your color, or if they are of your color they will be turned into a collapsed space claimed by you.',
    icon: '↗️',
  },
  capture: {
    title: 'Capture!',
    message:
      "Jump in a straight line over a stack to capture it. The target need not be adjacent and can be your own stack, but the path must be clear. Your stack's cap (consecutive top rings of your color) must be at least as tall as the target's cap. Land on an empty space or marker beyond it, at least as far from your start as your stack is tall. The captured top ring joins the bottom of your stack. Capturing is optional, but once started, you MUST continue any available chain captures.",
    icon: '⚔️',
  },
  chain_capture: {
    title: 'Chain Capture!',
    message:
      'Once you start capturing, you MUST continue until no more captures are possible. Choose your direction when multiple targets exist. Plan ahead - you cannot stop mid-chain!',
    icon: '⇉',
  },
  line_processing: {
    title: 'Line Formed!',
    message:
      'Your markers formed a line! Line length varies by board and player count (4+ for 2-player on 8×8, 3+ for 3-4 player). The line collapses into territory. For exact-length lines, eliminate 1 ring from any controlled stack. For overlength lines, choose: collapse all (costs 1 ring) or collapse minimum length (free).',
    icon: '━',
  },
  territory_processing: {
    title: 'Claim Territory',
    message:
      'A disconnected region has formed! To claim it, you must eliminate your ENTIRE CAP from any controlled stack OUTSIDE the region (including height-1 standalone rings). All interior rings are credited to you. Territory spaces count toward victory and block movement.',
    icon: '🏰',
  },
  forced_elimination: {
    title: 'No Legal Moves',
    message:
      'You have stacks but no legal moves available. You must eliminate your ENTIRE CAP from one controlled stack (including height-1 standalone rings). This keeps the game moving and counts toward ring elimination totals.',
    icon: '💎',
  },
};

/** Shown instead of the movement hint when the player has no stack to move */
const RECOVERY_HINT: Omit<TutorialHint, 'phase'> = {
  title: 'Slide a Marker',
  message:
    "You control no stacks, but you can still act. Click one of your markers, then a highlighted space next to it. If the game offers a choice, pick which stack gives up one of your buried rings. Sliding onto a stack removes your marker and that stack's top ring.",
  topic: 'recovery_action',
  icon: '🔄',
};

export interface UseTutorialHintsOptions {
  /** Current game state */
  gameState: GameState | null;
  /** Whether tutorial mode is active */
  isLearnMode: boolean;
  /** Phases that have already been seen */
  seenPhases: string[];
  /** Whether hints are enabled by user preference */
  hintsEnabled: boolean;
}

export interface UseTutorialHintsResult {
  /** Current hint to display, or null if none */
  currentHint: TutorialHint | null;
  /** Dismiss the current hint */
  dismissHint: () => void;
  /** Get the teaching topic for the current hint (for "Learn More") */
  getTeachingTopic: () => TeachingTopic | null;
}

/**
 * Hook that manages tutorial hints based on game phase changes.
 *
 * Shows hints when entering a game phase for the first time in learn mode.
 * Hints can be dismissed and won't reappear for the same phase.
 */
export function useTutorialHints({
  gameState,
  isLearnMode,
  seenPhases,
  hintsEnabled,
}: UseTutorialHintsOptions): UseTutorialHintsResult {
  const [dismissed, setDismissed] = useState<{ gameId: string; phase: GamePhase } | null>(null);
  const gameId = gameState?.id;
  const phase =
    isLearnMode && hintsEnabled && gameState && !seenPhases.includes(gameState.currentPhase)
      ? gameState.currentPhase
      : null;
  const isDismissed =
    dismissed !== null && dismissed.gameId === gameId && dismissed.phase === phase;

  // Local dismissal lasts for one visit. The caller persists completed hints in seenPhases.
  useEffect(() => {
    if (dismissed && !isDismissed) setDismissed(null);
  }, [dismissed, isDismissed]);

  const isRecovery =
    phase === 'movement' && !!gameState && hasAnyRecoveryMove(gameState, gameState.currentPlayer);

  const currentHint = useMemo<TutorialHint | null>(() => {
    if (!phase || phase === 'game_over' || isDismissed) return null;
    if (isRecovery) return { phase, ...RECOVERY_HINT };
    const content = PHASE_HINTS[phase];
    const topic = PHASE_TO_TOPIC[phase];
    return content && topic ? { phase, topic, ...content } : null;
  }, [phase, isDismissed, isRecovery]);

  const dismissHint = useCallback(() => {
    if (gameId !== undefined && currentHint) setDismissed({ gameId, phase: currentHint.phase });
  }, [gameId, currentHint]);

  const getTeachingTopic = useCallback(() => {
    return currentHint?.topic ?? null;
  }, [currentHint]);

  return {
    currentHint,
    dismissHint,
    getTeachingTopic,
  };
}
