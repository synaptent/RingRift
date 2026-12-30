/**
 * @fileoverview SandboxContext - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This context is a **React adapter** that provides sandbox
 * state and engine lifecycle management for the client UI.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 *
 * This adapter:
 * - Manages sandbox configuration (board type, players, AI difficulties)
 * - Holds the ClientSandboxEngine instance
 * - Tracks pending choices, capture targets, and UI state
 * - Provides initialization and reset functions for sandbox lifecycle
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { rulesForNewGame, type RulesChoice } from '../../shared/engine/standardRules';
import { sandboxMoveTimeoutMs } from '../../shared/utils/aiTimeouts';
import React, { createContext, useContext, useEffect, useRef, useState } from 'react';
import type {
  BoardType,
  GameState,
  PlayerChoice,
  PlayerChoiceResponseFor,
  Position,
} from '../../shared/types/game';
import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../sandbox/ClientSandboxEngine';
import { resetSandboxAiDiagnostics } from '../sandbox/sandboxAiDiagnostics';
import { isSandboxAiStallDiagnosticsEnabled } from '../../shared/utils/envFlags';

export type LocalPlayerType = 'human' | 'ai';

/**
 * Sandbox experience mode:
 * - 'beginner': Hides debug panels, emphasizes teaching features for new players
 * - 'debug': Shows all developer tools, evaluation panels, and AI diagnostics
 */
export type SandboxMode = 'beginner' | 'debug';

/** localStorage key for persisting sandbox mode preference */
const SANDBOX_MODE_STORAGE_KEY = 'ringrift_sandbox_mode';

/**
 * Get the initial sandbox mode from localStorage, defaulting to 'beginner' for new users.
 */
function getInitialSandboxMode(): SandboxMode {
  if (typeof window === 'undefined') return 'beginner';
  try {
    const stored = localStorage.getItem(SANDBOX_MODE_STORAGE_KEY);
    if (stored === 'debug') return 'debug';
    // Default to 'beginner' for new users or if not set
    return 'beginner';
  } catch {
    return 'beginner';
  }
}

/** Default AI difficulty level for sandbox (D4 = Intermediate) */
export const DEFAULT_AI_DIFFICULTY = 4;

export interface LocalConfig {
  numPlayers: number;
  boardType: BoardType;
  playerTypes: LocalPlayerType[]; // indexed 0..3 for players 1..4
  /** AI difficulty levels per player (1-10), indexed 0..3 for players 1..4 */
  aiDifficulties: number[];
  /** Which rules, when not the board's standard rules. */
  rules?: RulesChoice | undefined;
}

// A private clock may be running for the viewer who requested the game.
// The local board can outlive that viewer's sign-in.
export type SandboxLaunchIssue = string | { unconfirmedFor: string } | null;

interface SandboxContextValue {
  config: LocalConfig;
  setConfig: React.Dispatch<React.SetStateAction<LocalConfig>>;
  isConfigured: boolean;
  setIsConfigured: (value: boolean) => void;
  backendSandboxError: SandboxLaunchIssue;
  setBackendSandboxError: (value: SandboxLaunchIssue) => void;
  sandboxEngine: ClientSandboxEngine | null;
  sandboxChoiceResolverRef: React.MutableRefObject<
    ((response: PlayerChoiceResponseFor<PlayerChoice>) => void) | null
  >;
  sandboxPendingChoice: PlayerChoice | null;
  setSandboxPendingChoice: React.Dispatch<React.SetStateAction<PlayerChoice | null>>;
  sandboxCaptureChoice: PlayerChoice | null;
  setSandboxCaptureChoice: React.Dispatch<React.SetStateAction<PlayerChoice | null>>;
  sandboxCaptureTargets: Position[];
  setSandboxCaptureTargets: React.Dispatch<React.SetStateAction<Position[]>>;
  sandboxLastProgressAt: number | null;
  setSandboxLastProgressAt: React.Dispatch<React.SetStateAction<number | null>>;
  sandboxStallWarning: string | null;
  setSandboxStallWarning: React.Dispatch<React.SetStateAction<string | null>>;
  sandboxStateVersion: number;
  setSandboxStateVersion: React.Dispatch<React.SetStateAction<number>>;
  sandboxDiagnosticsEnabled: boolean;
  developerToolsEnabled: boolean;
  setDeveloperToolsEnabled: React.Dispatch<React.SetStateAction<boolean>>;
  /**
   * Current sandbox experience mode ('beginner' or 'debug').
   * - 'beginner': Hides debug panels, emphasizes teaching features
   * - 'debug': Shows all developer tools and diagnostics
   */
  sandboxMode: SandboxMode;
  /** Updates sandbox mode and persists to localStorage */
  setSandboxMode: (mode: SandboxMode) => void;
  /** Convenience check: true if sandboxMode === 'beginner' */
  isBeginnerMode: boolean;
  /**
   * Create or replace the client-local sandbox engine using the provided
   * config + interaction handler. This owns the lifecycle of the engine
   * instance but does not perform any navigation or UI updates.
   */
  initLocalSandboxEngine: (options: {
    boardType: BoardType;
    numPlayers: number;
    playerTypes: LocalPlayerType[];
    aiDifficulties?: number[];
    rules?: RulesChoice | undefined;
    interactionHandler: SandboxInteractionHandler;
  }) => ClientSandboxEngine;
  /**
   * Convenience accessor for the current sandbox GameState, or null when no
   * engine is active.
   */
  getSandboxGameState: () => GameState | null;
  /**
   * Reset the sandbox engine and configuration flags back to an
   * unconfigured state. Does not modify UI-local selection state.
   */
  resetSandboxEngine: () => void;
}

const SandboxContext = createContext<SandboxContextValue | undefined>(undefined);

export function SandboxProvider({ children }: { children: React.ReactNode }) {
  const [config, setConfig] = useState<LocalConfig>({
    numPlayers: 2,
    boardType: 'square8',
    playerTypes: ['human', 'ai', 'ai', 'ai'],
    aiDifficulties: [
      DEFAULT_AI_DIFFICULTY,
      DEFAULT_AI_DIFFICULTY,
      DEFAULT_AI_DIFFICULTY,
      DEFAULT_AI_DIFFICULTY,
    ],
  });
  const [isConfigured, setIsConfigured] = useState(false);
  const [backendSandboxError, setBackendSandboxError] = useState<SandboxLaunchIssue>(null);
  const [sandboxEngine, setSandboxEngine] = useState<ClientSandboxEngine | null>(null);
  // The engine and its original interaction handler survive route changes.
  // Keep the resolver with the pending choice so the returning page can answer it.
  const sandboxChoiceResolverRef = useRef<
    ((response: PlayerChoiceResponseFor<PlayerChoice>) => void) | null
  >(null);
  const [sandboxPendingChoice, setSandboxPendingChoice] = useState<PlayerChoice | null>(null);
  const [sandboxCaptureChoice, setSandboxCaptureChoice] = useState<PlayerChoice | null>(null);
  const [sandboxCaptureTargets, setSandboxCaptureTargets] = useState<Position[]>([]);
  const [sandboxLastProgressAt, setSandboxLastProgressAt] = useState<number | null>(null);
  const [sandboxStallWarning, setSandboxStallWarning] = useState<string | null>(null);
  const [sandboxStateVersion, setSandboxStateVersion] = useState(0);
  const sandboxDiagnosticsEnabled = isSandboxAiStallDiagnosticsEnabled();

  // Sandbox mode state with localStorage persistence
  const [sandboxMode, setSandboxModeState] = useState<SandboxMode>(getInitialSandboxMode);
  const [developerToolsEnabled, setDeveloperToolsEnabled] = useState(
    () => getInitialSandboxMode() === 'debug'
  );

  // Persist sandbox mode changes to localStorage
  const setSandboxMode = (mode: SandboxMode): void => {
    setSandboxModeState(mode);
    setDeveloperToolsEnabled(mode === 'debug');
    if (typeof window === 'undefined') return;
    try {
      localStorage.setItem(SANDBOX_MODE_STORAGE_KEY, mode);
    } catch {
      // Storage might be disabled; ignore.
    }
  };

  // Convenience derived value
  const isBeginnerMode = sandboxMode === 'beginner';

  const initLocalSandboxEngine = (options: {
    boardType: BoardType;
    numPlayers: number;
    playerTypes: LocalPlayerType[];
    aiDifficulties?: number[];
    rules?: RulesChoice | undefined;
    interactionHandler: SandboxInteractionHandler;
  }): ClientSandboxEngine => {
    const rulesOptions = rulesForNewGame(options.boardType, options.numPlayers, options.rules);
    const sandboxConfig: SandboxConfig = {
      boardType: options.boardType,
      numPlayers: options.numPlayers,
      playerKinds: options.playerTypes,
      ...(options.aiDifficulties !== undefined ? { aiDifficulties: options.aiDifficulties } : {}),
      rulesOptions,
    };

    const engine = new ClientSandboxEngine({
      config: sandboxConfig,
      interactionHandler: options.interactionHandler,
      onAutoAdvance: () => setSandboxStateVersion((v) => v + 1),
    });

    // Seat metadata is also used when optional trace collection is disabled.
    resetSandboxAiDiagnostics();

    // Copy AI trace reads this page-global buffer. Start a new one without
    // mutating the previous game's entries or discarding them on reset.
    if (sandboxDiagnosticsEnabled && typeof window !== 'undefined') {
      window.__RINGRIFT_SANDBOX_TRACE__ = [];
    }

    setSandboxLastProgressAt(null);
    setSandboxStallWarning(null);
    setSandboxEngine(engine);
    setIsConfigured(true);
    return engine;
  };

  const getSandboxGameState = (): GameState | null => {
    if (!sandboxEngine) {
      return null;
    }
    return sandboxEngine.getGameState();
  };

  const resetSandboxEngine = (): void => {
    setSandboxLastProgressAt(null);
    setSandboxStallWarning(null);
    setSandboxEngine(null);
    setIsConfigured(false);
  };

  // Local sandbox AI-only stall watchdog. This runs independently of the
  // internal sandbox AI diagnostics and focuses on scheduler-level stalls
  // (situations where an AI player is to move but the local game state has
  // not advanced for an extended period).
  useEffect(() => {
    if (!isConfigured) {
      return;
    }

    const LOCAL_STALL_TIMEOUT_MS = 8000;
    const POLL_INTERVAL_MS = 1000;

    const warning =
      'The computer is taking longer than it should. You can keep waiting, or start the game again.';
    // The AI loop stamps completed steps, not the intervening human turns.
    // Compare snapshots outside the state updater, which React may replay.
    let since = sandboxLastProgressAt;
    let previousTurn: string | undefined;

    const id = window.setInterval(() => {
      if (sandboxLastProgressAt === null) return;
      const state = sandboxEngine?.getGameState();
      const current = state?.players.find((p) => p.playerNumber === state.currentPlayer);
      if (state?.gameStatus !== 'active' || current?.type !== 'ai') {
        since = null;
        setSandboxStallWarning(null);
        return;
      }

      const now = Date.now();
      const turn = [
        state.id,
        state.currentPlayer,
        state.moveHistory?.length,
        state.history?.length,
      ].join(':');
      if (since === null || (previousTurn !== undefined && previousTurn !== turn)) {
        since = now;
      }
      previousTurn = turn;
      const allowance =
        current.aiProfile?.mode === 'service'
          ? sandboxMoveTimeoutMs(current.aiProfile.difficulty)
          : LOCAL_STALL_TIMEOUT_MS;
      const overdue = now - since > allowance;
      setSandboxStallWarning((previous) => {
        if (overdue) return previous ?? warning;
        // Only clear this watchdog's warning, never a separate diagnostic.
        return previous === warning ? null : previous;
      });
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(id);
    };
  }, [isConfigured, sandboxLastProgressAt, sandboxEngine]);

  // Structural AI stall diagnostics watcher: when enabled via the
  // RINGRIFT_ENABLE_SANDBOX_AI_STALL_DIAGNOSTICS flag, poll the sandbox AI
  // trace buffer and surface any "stall" entries as a UI banner so that
  // AI-vs-AI stalls are visible and debuggable from the /sandbox route.
  useEffect(() => {
    if (!sandboxDiagnosticsEnabled || !sandboxEngine) {
      return;
    }

    if (typeof window === 'undefined') {
      return;
    }

    const POLL_INTERVAL_MS = 1000;
    let lastSeenStall: unknown;

    const id = window.setInterval(() => {
      // The writer appends a stall immediately after its turn. A subsequent
      // turn supersedes it, even if both arrived between polls.
      const trace = window.__RINGRIFT_SANDBOX_TRACE__;
      if (!Array.isArray(trace)) return;
      const latest = trace[trace.length - 1];
      if (latest?.kind !== 'stall' || latest === lastSeenStall) return;
      lastSeenStall = latest;

      setSandboxStallWarning(
        (prev) =>
          prev ??
          'Sandbox AI stall detected by diagnostics: consecutive AI turns are not changing the game state. Use "Copy AI trace" for detailed debugging.'
      );
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(id);
    };
  }, [sandboxDiagnosticsEnabled, sandboxEngine]);

  // Test-only hook: in non-production builds, expose a minimal E2E helper on
  // window so that Playwright tests can seed a sandbox stall warning and AI
  // trace without relying on timing-sensitive AI behaviour. This helper is
  // not attached in production bundles.
  useEffect(() => {
    if (process.env.NODE_ENV === 'production') {
      return;
    }

    if (typeof window === 'undefined') {
      return;
    }

    // Type-safe interface for E2E test globals. We only declare the E2E setter
    // here since __RINGRIFT_SANDBOX_TRACE__ is already declared globally in
    // sandboxAI.ts via `declare global { interface Window { ... } }`.
    type E2ESetterFn = (message: string, trace: unknown) => void;
    interface WindowWithE2EDebug extends Window {
      __RINGRIFT_E2E_SET_SANDBOX_STALL__?: E2ESetterFn;
    }

    const windowWithE2E = window as WindowWithE2EDebug;
    const setter: E2ESetterFn = (message: string, trace: unknown) => {
      setSandboxStallWarning(message);
      window.__RINGRIFT_SANDBOX_TRACE__ = Array.isArray(trace)
        ? (trace as Window['__RINGRIFT_SANDBOX_TRACE__'])
        : [];
    };

    windowWithE2E.__RINGRIFT_E2E_SET_SANDBOX_STALL__ = setter;

    return () => {
      if (windowWithE2E.__RINGRIFT_E2E_SET_SANDBOX_STALL__ === setter) {
        delete windowWithE2E.__RINGRIFT_E2E_SET_SANDBOX_STALL__;
      }
    };
  }, []);

  const value: SandboxContextValue = {
    config,
    setConfig,
    isConfigured,
    setIsConfigured,
    backendSandboxError,
    setBackendSandboxError,
    sandboxEngine,
    sandboxChoiceResolverRef,
    sandboxPendingChoice,
    setSandboxPendingChoice,
    sandboxCaptureChoice,
    setSandboxCaptureChoice,
    sandboxCaptureTargets,
    setSandboxCaptureTargets,
    sandboxLastProgressAt,
    setSandboxLastProgressAt,
    sandboxStallWarning,
    setSandboxStallWarning,
    sandboxStateVersion,
    setSandboxStateVersion,
    sandboxDiagnosticsEnabled,
    developerToolsEnabled,
    setDeveloperToolsEnabled,
    sandboxMode,
    setSandboxMode,
    isBeginnerMode,
    initLocalSandboxEngine,
    getSandboxGameState,
    resetSandboxEngine,
  };

  return <SandboxContext.Provider value={value}>{children}</SandboxContext.Provider>;
}

export function useSandbox(): SandboxContextValue {
  const ctx = useContext(SandboxContext);
  if (!ctx) {
    throw new Error('useSandbox must be used within a SandboxProvider');
  }
  return ctx;
}
