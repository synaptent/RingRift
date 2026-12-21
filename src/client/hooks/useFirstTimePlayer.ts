/**
 * ═══════════════════════════════════════════════════════════════════════════
 * First-Time Player Hook
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Tracks onboarding state for new players using localStorage.
 * Helps surface tutorial content and guided experiences for first-time users.
 */

import { useState, useCallback, useEffect, useRef } from 'react';

const STORAGE_KEY = 'ringrift_onboarding';

export interface OnboardingState {
  /** Whether the user has seen the welcome modal */
  hasSeenWelcome: boolean;
  /** Whether the user has completed their first game */
  hasCompletedFirstGame: boolean;
  /** Whether the user has seen the controls help */
  hasSeenControlsHelp: boolean;
  /** Whether the user has seen a victory modal */
  hasSeenVictoryModal: boolean;
  /** Whether the user has won at least one game */
  hasWonAGame: boolean;
  /** Number of games played */
  gamesPlayed: number;
  /** Number of games won */
  gamesWon: number;
  /** Last game board type (e.g., 'square8', 'hex8') */
  lastGameBoardType: string | null;
  /** Last game number of players */
  lastGameNumPlayers: number | null;
  /** Timestamp of first visit */
  firstVisit: number;
  /** Timestamp of last game */
  lastGameTimestamp: number | null;
  /** Tutorial phases that have been seen (for Learn the Basics mode) */
  seenTutorialPhases: string[];
  /** Whether tutorial hints are enabled */
  tutorialHintsEnabled: boolean;
}

const initialState = (): OnboardingState => ({
  hasSeenWelcome: false,
  hasCompletedFirstGame: false,
  hasSeenControlsHelp: false,
  hasSeenVictoryModal: false,
  hasWonAGame: false,
  gamesPlayed: 0,
  gamesWon: 0,
  lastGameBoardType: null,
  lastGameNumPlayers: null,
  firstVisit: Date.now(),
  lastGameTimestamp: null,
  seenTutorialPhases: [],
  tutorialHintsEnabled: true,
});

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

// Missing and unreadable storage need different handling. Only a successful
// read allows a write, otherwise defaults could overwrite real progress.
function readStored(): string | null | undefined {
  if (typeof window === 'undefined') return undefined;
  try {
    return localStorage.getItem(STORAGE_KEY);
  } catch {
    return undefined;
  }
}

function parseState(stored: string | null | undefined): OnboardingState {
  const state = initialState();
  try {
    if (!stored) return state;
    const saved: unknown = JSON.parse(stored);
    if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return state;

    // Recover individual fields so a damaged hint history cannot erase game progress.
    const data = saved as Partial<OnboardingState>;
    for (const key of [
      'hasSeenWelcome',
      'hasCompletedFirstGame',
      'hasSeenControlsHelp',
      'hasSeenVictoryModal',
      'hasWonAGame',
      'tutorialHintsEnabled',
    ] as const) {
      if (typeof data[key] === 'boolean') state[key] = data[key];
    }
    for (const key of ['gamesPlayed', 'gamesWon', 'firstVisit', 'lastGameTimestamp'] as const) {
      if (isNonNegativeInteger(data[key])) state[key] = data[key];
    }
    if (typeof data.lastGameBoardType === 'string')
      state.lastGameBoardType = data.lastGameBoardType;
    if (isNonNegativeInteger(data.lastGameNumPlayers))
      state.lastGameNumPlayers = data.lastGameNumPlayers;
    if (Array.isArray(data.seenTutorialPhases)) {
      state.seenTutorialPhases = [
        ...new Set(data.seenTutorialPhases.filter((phase) => typeof phase === 'string')),
      ];
    }
  } catch {
    // Invalid JSON - use defaults
  }

  return state;
}

export interface GameCompletionInfo {
  /** Whether the player won */
  won: boolean;
  /** Board type (e.g., 'square8', 'hex8') */
  boardType: string;
  /** Number of players */
  numPlayers: number;
}

export interface UseFirstTimePlayerResult {
  /** Current onboarding state */
  state: OnboardingState;
  /** Whether this is a first-time player (hasn't completed first game) */
  isFirstTimePlayer: boolean;
  /** Whether this is a new player (< 5 games) */
  isNewPlayer: boolean;
  /** Whether to show the welcome modal */
  shouldShowWelcome: boolean;
  /** Mark the welcome modal as seen */
  markWelcomeSeen: () => void;
  /** Mark a game as completed with optional details */
  markGameCompleted: (info?: GameCompletionInfo) => void;
  /** Mark controls help as seen */
  markControlsHelpSeen: () => void;
  /** Mark victory modal as seen */
  markVictoryModalSeen: () => void;
  /** Reset onboarding state (for testing) */
  resetOnboarding: () => void;
  /** Mark a tutorial phase hint as seen */
  markPhaseHintSeen: (phase: string) => void;
  /** Check if a tutorial phase hint has been seen */
  isPhaseHintSeen: (phase: string) => boolean;
  /** Enable or disable tutorial hints */
  setTutorialHintsEnabled: (enabled: boolean) => void;
  /** Reset only tutorial progress (keep other onboarding state) */
  resetTutorialProgress: () => void;
}

/**
 * Hook to track and manage first-time player onboarding state.
 *
 * @example
 * ```tsx
 * const { isFirstTimePlayer, shouldShowWelcome, markWelcomeSeen } = useFirstTimePlayer();
 *
 * if (shouldShowWelcome) {
 *   return <OnboardingModal onClose={markWelcomeSeen} />;
 * }
 * ```
 */
export function useFirstTimePlayer(): UseFirstTimePlayerResult {
  const [snapshot, setSnapshot] = useState(() => {
    const raw = readStored();
    return { raw, state: parseState(raw) };
  });
  const { state } = snapshot;
  // A ref keeps batched actions and failed writes visible to the next action.
  const progress = useRef(snapshot);
  const update = useCallback((change?: (prev: OnboardingState) => OnboardingState) => {
    const raw = readStored();
    const before = progress.current;
    const base = raw === undefined || raw === before.raw ? before.state : parseState(raw);
    const next = change ? change(base) : base;
    let lastRead = raw === undefined ? before.raw : raw;
    if (raw !== undefined) {
      const serialized = JSON.stringify(next);
      if (raw !== serialized) {
        try {
          localStorage.setItem(STORAGE_KEY, serialized);
          lastRead = serialized;
        } catch {
          // Storage may be full. Keep the local progress until the record changes.
        }
      }
    }
    progress.current = { raw: lastRead, state: next };
    if (before.state !== next) setSnapshot(progress.current);
  }, []);

  // Initialize firstVisit or repair damaged fields using a fresh read.
  useEffect(() => update(), [update]);

  const markWelcomeSeen = useCallback(() => {
    update((prev) => ({ ...prev, hasSeenWelcome: true }));
  }, [update]);

  const markGameCompleted = useCallback(
    (info?: GameCompletionInfo) => {
      update((prev) => ({
        ...prev,
        hasCompletedFirstGame: true,
        hasWonAGame: prev.hasWonAGame || (info?.won ?? false),
        gamesPlayed: prev.gamesPlayed + 1,
        gamesWon: prev.gamesWon + (info?.won ? 1 : 0),
        lastGameBoardType: info?.boardType ?? prev.lastGameBoardType,
        lastGameNumPlayers: info?.numPlayers ?? prev.lastGameNumPlayers,
        lastGameTimestamp: Date.now(),
      }));
    },
    [update]
  );

  const markControlsHelpSeen = useCallback(() => {
    update((prev) => ({ ...prev, hasSeenControlsHelp: true }));
  }, [update]);

  const markVictoryModalSeen = useCallback(() => {
    update((prev) => ({ ...prev, hasSeenVictoryModal: true }));
  }, [update]);

  const resetOnboarding = useCallback(() => {
    update(initialState);
  }, [update]);

  const markPhaseHintSeen = useCallback(
    (phase: string) => {
      update((prev) => ({
        ...prev,
        seenTutorialPhases: prev.seenTutorialPhases.includes(phase)
          ? prev.seenTutorialPhases
          : [...prev.seenTutorialPhases, phase],
      }));
    },
    [update]
  );

  const isPhaseHintSeen = useCallback(
    (phase: string) => {
      return state.seenTutorialPhases.includes(phase);
    },
    [state.seenTutorialPhases]
  );

  const setTutorialHintsEnabled = useCallback(
    (enabled: boolean) => {
      update((prev) => ({ ...prev, tutorialHintsEnabled: enabled }));
    },
    [update]
  );

  const resetTutorialProgress = useCallback(() => {
    update((prev) => ({
      ...prev,
      seenTutorialPhases: [],
      tutorialHintsEnabled: true,
    }));
  }, [update]);

  const isFirstTimePlayer = !state.hasCompletedFirstGame;
  const isNewPlayer = state.gamesPlayed < 5;
  const shouldShowWelcome = !state.hasSeenWelcome;

  return {
    state,
    isFirstTimePlayer,
    isNewPlayer,
    shouldShowWelcome,
    markWelcomeSeen,
    markGameCompleted,
    markControlsHelpSeen,
    markVictoryModalSeen,
    resetOnboarding,
    markPhaseHintSeen,
    isPhaseHintSeen,
    setTutorialHintsEnabled,
    resetTutorialProgress,
  };
}
