import type { PlayerChoiceType } from '../../shared/types/game';

/**
 * ═══════════════════════════════════════════════════════════════════════════
 * Decision / PlayerChoice → UX Mapping
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * This module is the single mapping layer from low-level PlayerChoiceType
 * values to user-facing copy and high-level semantics for decision phases.
 *
 * It is intentionally UI--framework agnostic: the view models here are
 * simple data objects that can be consumed by React components (ChoiceDialog,
 * the game table, spectator overlays, etc.) without importing engine or transport
 * details.
 */

export type ChoiceKind =
  | 'line_order'
  | 'line_reward'
  | 'ring_elimination'
  | 'territory_region_order'
  | 'capture_direction'
  | 'other';

export interface ChoiceCopy {
  /** Main title for the acting player's dialog/HUD. */
  title: string;
  /** Optional, more detailed explanation shown below the title. */
  description?: string;
  /** Compact label suitable for chips/badges (e.g. in HUD headers). */
  shortLabel: string;
  /**
   * Spectator-oriented status text. The acting player name may be injected
   * by the caller.
   */
  spectatorLabel: (ctx: { actingPlayerName: string }) => string;
}

export interface ChoiceTimeoutBehavior {
  /** Whether the countdown UI should be shown for this choice type. */
  showCountdown: boolean;
  /** Optional soft warning threshold (e.g. < 5s) for styling. */
  warningThresholdMs?: number;
}

export interface ChoiceViewModel {
  /** Underlying low-level discriminant. */
  type: PlayerChoiceType;
  /** High-level semantic grouping of the choice. */
  kind: ChoiceKind;
  /** Titles, descriptions, and spectator copy for this decision. */
  copy: ChoiceCopy;
  /** Timeout UI semantics. Actual deadline comes from PlayerChoice.timeoutMs. */
  timeout: ChoiceTimeoutBehavior;
}

interface ChoiceViewModelConfig extends Omit<ChoiceViewModel, 'type'> {}

const DEFAULT_TIMEOUT_BEHAVIOR: ChoiceTimeoutBehavior = {
  showCountdown: true,
  warningThresholdMs: 5000,
};

function formatActorName(name: string): string {
  const trimmed = typeof name === 'string' ? name.trim() : '';
  return trimmed || 'Player';
}

/**
 * Canonical mapping from PlayerChoiceType → high-level UX semantics.
 *
 * NOTE: This table is intentionally the SSOT for decision labels. All
 * components (ChoiceDialog, HUD, spectator views, logs) should ultimately
 * derive human-readable labels from here rather than hard-coding per-type
 * copy in multiple places.
 */
const CHOICE_VIEW_MODEL_MAP: Record<PlayerChoiceType, ChoiceViewModelConfig> = {
  line_order: {
    kind: 'line_order',
    copy: {
      title: 'Which line first?',
      description:
        'You finished more than one line. The one you pick becomes your territory first. If they share a marker, you may lose the other.',
      shortLabel: 'Line order',
      spectatorLabel: ({ actingPlayerName }) =>
        `${formatActorName(actingPlayerName)} is choosing which line to score first`,
    },
    timeout: DEFAULT_TIMEOUT_BEHAVIOR,
  },
  line_reward_option: {
    kind: 'line_reward',
    copy: {
      title: 'How much of the line do you want?',
      description:
        'Your line is longer than it needs to be. Claim all of it for one of your rings, or part of it for free.',
      shortLabel: 'Line choice',
      spectatorLabel: ({ actingPlayerName }) =>
        `${formatActorName(actingPlayerName)} is choosing their line reward`,
    },
    timeout: DEFAULT_TIMEOUT_BEHAVIOR,
  },
  ring_elimination: {
    kind: 'ring_elimination',
    copy: {
      title: 'Give up rings',
      description: 'Pick the stack to take them from. They count as rings you took out.',
      shortLabel: 'Rings given up',
      spectatorLabel: ({ actingPlayerName }) =>
        `${formatActorName(actingPlayerName)} is choosing which ring to remove`,
    },
    timeout: DEFAULT_TIMEOUT_BEHAVIOR,
  },
  region_order: {
    kind: 'territory_region_order',
    copy: {
      title: 'Claim an area',
      description:
        'Every space inside becomes yours, and the rings inside are knocked out. It costs all the rings of your colour on top of one stack outside it, or one buried ring if you slid a marker this turn.',
      shortLabel: 'Area',
      spectatorLabel: ({ actingPlayerName }) =>
        `${formatActorName(actingPlayerName)} is choosing which territory to claim`,
    },
    timeout: DEFAULT_TIMEOUT_BEHAVIOR,
  },
  capture_direction: {
    kind: 'capture_direction',
    copy: {
      title: 'Keep jumping',
      description: 'You have to jump again while you can. Pick your next jump.',
      shortLabel: 'Next jump',
      spectatorLabel: ({ actingPlayerName }) =>
        `${formatActorName(actingPlayerName)} is choosing their next capture`,
    },
    timeout: DEFAULT_TIMEOUT_BEHAVIOR,
  },
};

/**
 * Return the ChoiceViewModel for a given PlayerChoiceType.
 */
export function getChoiceViewModelForType(type: PlayerChoiceType): ChoiceViewModel {
  const config = Object.prototype.hasOwnProperty.call(CHOICE_VIEW_MODEL_MAP, type)
    ? CHOICE_VIEW_MODEL_MAP[type]
    : undefined;

  if (!config) {
    // Fallback that remains safe for unknown/experimental types while still
    // surfacing a reasonable label in the UI.
    const fallback: ChoiceViewModel = {
      type,
      kind: 'other',
      copy: {
        title: 'Your choice',
        description: 'Pick one to carry on.',
        shortLabel: 'Decision',
        spectatorLabel: ({ actingPlayerName }) =>
          `Waiting for ${formatActorName(actingPlayerName)} to make a decision`,
      },
      timeout: DEFAULT_TIMEOUT_BEHAVIOR,
    };
    return fallback;
  }

  return {
    type,
    ...config,
  };
}

/**
 * Convenience helper for callers that already have a PlayerChoice instance
 * and just need the corresponding view model.
 */
export function getChoiceViewModel(choice: { type: PlayerChoiceType }): ChoiceViewModel {
  return getChoiceViewModelForType(choice.type);
}
