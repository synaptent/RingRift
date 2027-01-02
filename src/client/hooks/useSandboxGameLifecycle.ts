/**
 * @fileoverview useSandboxGameLifecycle Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for sandbox game lifecycle.
 * It manages game start, reset, rematch, and preset operations.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 *
 * This adapter:
 * - Starting games (backend + local fallback)
 * - Quick-start presets
 * - Resetting to setup screen
 * - Rematch with same configuration
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import type { SandboxTimeControl } from './useSandboxClock';
import type { useGameLaunch } from './useGameLaunch';
import { checkOpponents } from '../utils/aiOpponent';
import { isAxiosError } from 'axios';
import { useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import type { BoardType, CreateGameRequest, GameState, Position } from '../../shared/types/game';
import { rematchChoice } from '../sandbox/scenarioRules';
import type { LocalConfig, LocalPlayerType, SandboxLaunchIssue } from '../contexts/SandboxContext';
import type {
  ClientSandboxEngine,
  SandboxInteractionHandler,
} from '../sandbox/ClientSandboxEngine';
import type { LoadedScenario } from './useSandboxScenarios';
import type { QuickStartPreset } from '../config/quickStartPresets';
import { gameApi, GameAccountChangedError, UnconfirmedGameCreation } from '../services/api';
import {
  rulesForNewGame,
  staysOnDevice,
  type RulesChoice,
} from '../../shared/engine/standardRules';

function localPracticeMessage(error: unknown): string {
  // Validation and game creation limits are checked before a room is created.
  // A gateway page or an unexpected server failure cannot tell us that.
  if (isAxiosError<{ success?: unknown; error?: { message?: unknown } }>(error)) {
    const reply = error.response;
    const reason = reply?.data?.error?.message;
    if (reply && reply.data?.success !== true && typeof reason === 'string' && reason.trim()) {
      if (reply.status === 400 || reply.status === 422) {
        return 'Started local practice. The server declined these game settings.';
      }
      if (reply.status === 429) {
        return 'Started local practice. Too many online game requests. Try again later.';
      }
    }
  }
  return 'Started local practice. Check your games in the lobby. An online game may also have started with its clock running.';
}

export const UNCONFIRMED_ONLINE_GAME =
  'Local practice started. An online game may also have started with its clock running.';

// Filter before rendering either surface, including the first frame after a switch.
export function launchNotices(issue: SandboxLaunchIssue, viewerId?: string) {
  const onlineWarning =
    viewerId && typeof issue === 'object' && issue?.unconfirmedFor === viewerId
      ? UNCONFIRMED_ONLINE_GAME
      : null;
  return { onlineWarning, backendSandboxError: typeof issue === 'string' ? issue : onlineWarning };
}

/**
 * Dependencies required by the useSandboxGameLifecycle hook.
 */
export interface GameLifecycleDeps {
  launch: ReturnType<typeof useGameLaunch>;
  /** Capture focus before the old result controls leave the page. */
  onRematchStarted?: () => void;
  clockEnabled: boolean;
  timeControl: SandboxTimeControl;

  hasBoard: boolean;
  bestOfTwoActive?: boolean;
  /** Current sandbox configuration */
  config: LocalConfig;
  /** Update sandbox configuration */
  setConfig: React.Dispatch<React.SetStateAction<LocalConfig>>;
  /** Currently authenticated user (null if not logged in) */
  user: { id: string } | null;
  /** Initialize a local sandbox engine with the given options */
  initLocalSandboxEngine: (options: {
    boardType: BoardType;
    numPlayers: number;
    playerTypes: LocalPlayerType[];
    aiDifficulties: number[];
    rules?: RulesChoice | undefined;
    interactionHandler: SandboxInteractionHandler;
  }) => ClientSandboxEngine;
  /** Reset the sandbox engine to unconfigured state */
  resetSandboxEngine: () => void;
  /** Factory to create interaction handlers for a given set of player types */
  createSandboxInteractionHandler: (playerTypes: LocalPlayerType[]) => SandboxInteractionHandler;
  /** Trigger AI turn execution if needed */
  maybeRunSandboxAiIfNeeded: (engineOverride?: ClientSandboxEngine) => void;
  /** Clear scenario context (for non-scenario games) */
  clearScenarioContext: () => void;
  /** Reset game UI state (selection, pending choices, etc.) */
  resetGameUIState: () => void;
  /** Mark onboarding welcome as seen */
  markWelcomeSeen: () => void;
  /** Set backend sandbox error message */
  setBackendSandboxError: (error: SandboxLaunchIssue) => void;
  /** Set selected cell position */
  setSelected: (pos: Position | undefined) => void;
  /** Set valid target cells */
  setValidTargets: (targets: Position[]) => void;
  /** Retire the old board's outstanding human decisions and promise. */
  clearSandboxChoices: () => void;
  /** Set stall warning */
  setSandboxStallWarning: (warning: string | null) => void;
  /** Set last progress timestamp */
  setSandboxLastProgressAt: (timestamp: number | null) => void;
  /** Bump state version counter */
  setSandboxStateVersion: React.Dispatch<React.SetStateAction<number>>;
  /** Set last loaded scenario */
  setLastLoadedScenario: (scenario: LoadedScenario | null) => void;
  /** Set victory modal dismissed state */
  setIsSandboxVictoryModalDismissed: (dismissed: boolean) => void;
  /** Set sandbox mode (beginner/debug) */
  setSandboxMode: (mode: 'beginner' | 'debug') => void;
}

/**
 * Actions for managing game lifecycle.
 */
export interface GameLifecycleActions {
  /**
   * Start a new game with the given configuration.
   * Attempts to create a backend game first, falls back to local-only sandbox.
   */
  startGame: (config: LocalConfig) => Promise<void>;

  /**
   * Start a game using only the local sandbox engine (no backend).
   */
  startLocalGame: (config: LocalConfig) => void;

  /**
   * Apply a quick-start preset and immediately start a game.
   */
  applyQuickStartPreset: (preset: QuickStartPreset) => void;

  /**
   * Reset the sandbox back to the setup/configuration screen.
   */
  resetToSetup: () => void;

  /**
   * Follow the completed game or use setup after a built-in exercise.
   */
  rematch: (game?: GameState | null) => void;
}

/**
 * Return type for useSandboxGameLifecycle hook.
 */
export interface UseSandboxGameLifecycleReturn {
  /** Available game lifecycle actions */
  actions: GameLifecycleActions;
}

/**
 * Custom hook for managing sandbox game lifecycle operations.
 *
 * Extracts game start, reset, rematch, and preset handlers from SandboxGameHost
 * to reduce component complexity and improve testability.
 *
 * @param deps - Dependencies required for lifecycle operations
 * @returns Game lifecycle actions
 *
 * @example
 * ```tsx
 * const { actions } = useSandboxGameLifecycle({
 *   config,
 *   setConfig,
 *   user,
 *   initLocalSandboxEngine,
 *   resetSandboxEngine,
 *   // ... other deps
 * });
 *
 * // Start a game
 * await actions.startGame(config);
 *
 * // Apply a preset
 * actions.applyQuickStartPreset(learnBasicsPreset);
 *
 * // Reset to setup screen
 * actions.resetToSetup();
 *
 * // Start a rematch
 * actions.rematch();
 * ```
 */
export function useSandboxGameLifecycle(deps: GameLifecycleDeps): UseSandboxGameLifecycleReturn {
  const navigate = useNavigate();

  const {
    launch,
    hasBoard,
    clockEnabled,
    timeControl,
    config,
    setConfig,
    user,
    initLocalSandboxEngine,
    resetSandboxEngine,
    createSandboxInteractionHandler,
    maybeRunSandboxAiIfNeeded,
    clearScenarioContext,
    resetGameUIState,
    markWelcomeSeen,
    setBackendSandboxError,
    setSelected,
    setValidTargets,
    clearSandboxChoices,
    setSandboxStallWarning,
    setSandboxLastProgressAt,
    setSandboxStateVersion: _setSandboxStateVersion,
    setLastLoadedScenario,
    setIsSandboxVictoryModalDismissed,
    setSandboxMode,
  } = deps;

  /**
   * Start a game using only the local sandbox engine (no backend attempt).
   */
  const startLocalGame = useCallback(
    (snapshot: LocalConfig, localOnly = false, practice?: 'best_of_2') => {
      clearSandboxChoices();
      const interactionHandler = createSandboxInteractionHandler(
        snapshot.playerTypes.slice(0, snapshot.numPlayers)
      );
      const engine = initLocalSandboxEngine({
        boardType: snapshot.boardType,
        numPlayers: snapshot.numPlayers,
        playerTypes: snapshot.playerTypes.slice(0, snapshot.numPlayers) as LocalPlayerType[],
        aiDifficulties: snapshot.aiDifficulties.slice(0, snapshot.numPlayers),
        rules: snapshot.rules,
        interactionHandler,
      });

      setSelected(undefined);
      setValidTargets([]);

      // If the first player is an AI, immediately start the sandbox AI turn loop.
      if (engine) {
        if (practice) engine.configureOpponents?.(true, practice);
        else engine.configureOpponents?.(localOnly);
        const state = engine.getGameState();
        const current = state.players.find((p) => p.playerNumber === state.currentPlayer);
        if (current && current.type === 'ai') {
          maybeRunSandboxAiIfNeeded(engine);
        }
      }
    },
    [
      createSandboxInteractionHandler,
      initLocalSandboxEngine,
      maybeRunSandboxAiIfNeeded,
      setSelected,
      setValidTargets,
      clearSandboxChoices,
    ]
  );

  /**
   * Start a new game with the given configuration.
   * First attempts to create a backend game, falls back to local-only sandbox on failure.
   */
  const startGame = useCallback(
    async (snapshot: LocalConfig, prepareLocal?: () => void) => {
      await launch.run(async (signal) => {
        const seats = snapshot.playerTypes.slice(0, snapshot.numPlayers);
        const levels = seats.flatMap((type, i) =>
          type === 'ai' ? [snapshot.aiDifficulties[i] ?? 4] : []
        );
        // Online games and the computer players there do not know every board or rule.
        const onDevice = staysOnDevice(
          snapshot.boardType,
          rulesForNewGame(snapshot.boardType, snapshot.numPlayers, snapshot.rules)
        );
        const mode = onDevice
          ? 'local_heuristic'
          : await checkOpponents(
              snapshot.boardType,
              snapshot.numPlayers,
              levels,
              false,
              signal,
              hasBoard ? 'preset' : 'setup'
            );
        if (!mode || signal.aborted) return;
        // Preset links can open over an existing board. Keep it playable
        // until this launch actually replaces it with another local game.
        const startLocal = () => {
          prepareLocal?.();
          setLastLoadedScenario(null);
          startLocalGame(snapshot, mode === 'local_heuristic');
        };
        // Hosted games place a single human first. Keep other sandbox layouts intact.
        if (
          onDevice ||
          !clockEnabled ||
          !user ||
          seats[0] !== 'human' ||
          seats.slice(1).some((type) => type !== 'ai')
        ) {
          startLocal();
          return;
        }

        // First, attempt to create a real backend game using the same CreateGameRequest
        // shape as the lobby. On success, navigate into the real backend game route.
        try {
          const payload: CreateGameRequest = {
            boardType: snapshot.boardType,
            maxPlayers: snapshot.numPlayers,
            isRated: false,
            isPrivate: true,
            timeControl: {
              type: 'rapid',
              initialTime: Math.round(timeControl.initialTimeMs / 1000),
              increment: Math.round(timeControl.incrementMs / 1000),
            },
            aiOpponents: { count: levels.length, difficulty: levels, mode },
            // Pie rule (swap sides) is opt-in for 2-player games.
            // Data shows P2 wins >55% with pie rule enabled by default.
            // The server adds what three and four player games need.
            rulesOptions: snapshot.numPlayers === 2 ? { swapRuleEnabled: false } : undefined,
            rulesChoice: snapshot.rules && {
              classic: snapshot.rules.classic,
              claim: snapshot.rules.claim,
              leaveRing: snapshot.rules.leaveRing,
            },
          };

          launch.submitting(signal);
          const game = await gameApi.createGame(payload, user.id);
          if (!signal.aborted) navigate(`/game/${game.id}`);
          return;
        } catch (err) {
          if (signal.aborted) return;
          // Keep the existing board and choices until the current player starts a game.
          if (err instanceof GameAccountChangedError) {
            setBackendSandboxError(err.message);
            if (hasBoard) toast.error(err.message, { id: 'sandbox-account-changed' });
            return;
          }
          console.error(
            'Could not confirm the backend sandbox game, falling back to a local board',
            err
          );
          startLocal();
          // Starting locally closes the setup screen that normally shows the error.
          if (err instanceof UnconfirmedGameCreation) {
            // Keep recovery on the new board until the player dismisses it.
            setBackendSandboxError({ unconfirmedFor: user.id });
            return;
          }
          const message = localPracticeMessage(err);
          setBackendSandboxError(message);
          toast.error(message, { id: 'sandbox-local-fallback', duration: 8000 });
        }
      });
    },
    [
      launch,
      hasBoard,
      clockEnabled,
      timeControl,
      user,
      startLocalGame,
      setLastLoadedScenario,
      setBackendSandboxError,
      navigate,
    ]
  );

  /**
   * Apply a quick-start preset and immediately start a game.
   */
  const applyQuickStartPreset = useCallback(
    (preset: QuickStartPreset) => {
      // Build an explicit snapshot so we can both update config and launch a
      // game immediately without relying on async state updates.
      const baseTypes = [...config.playerTypes];
      const updatedTypes = baseTypes.map((t, idx) =>
        idx < preset.config.playerTypes.length ? preset.config.playerTypes[idx] : t
      );

      const snapshot: LocalConfig = {
        rules:
          preset.id === 'practice'
            ? { ...preset.config.rules, ...config.rules }
            : preset.config.rules,
        boardType: preset.config.boardType,
        numPlayers: preset.config.numPlayers,
        playerTypes: updatedTypes,
        aiDifficulties: config.aiDifficulties.map((level) => preset.config.aiDifficulty ?? level),
      };

      const applyPreset = () => {
        if (preset.practice === 'best_of_2') {
          markWelcomeSeen();
          setSandboxMode('beginner'); // Enable beginner mode for tutorial hints
        }
        clearScenarioContext();
        resetGameUIState();
        setConfig(snapshot);
      };
      if (preset.practice === 'best_of_2') {
        // The guided opponent plays on this device and is no level of the ladder.
        void launch.run(async (signal) => {
          if (signal.aborted) return;
          applyPreset();
          setLastLoadedScenario(null);
          startLocalGame(snapshot, true, preset.practice);
        });
        return;
      }
      // On the setup screen keep the preset editable even if play is declined.
      if (!hasBoard) applyPreset();
      void startGame(snapshot, hasBoard ? applyPreset : undefined);
    },
    [
      hasBoard,
      launch,
      setLastLoadedScenario,
      startLocalGame,
      config.playerTypes,
      config.aiDifficulties,
      config.rules,
      setConfig,
      markWelcomeSeen,
      setSandboxMode,
      clearScenarioContext,
      resetGameUIState,
      startGame,
    ]
  );

  /**
   * Reset the sandbox back to the setup/configuration screen.
   */
  const resetToSetup = useCallback(() => {
    launch.cancel();
    resetSandboxEngine();
    // Drop the previous recording before the next board or its controls mount.
    clearScenarioContext();
    resetGameUIState();
  }, [launch, resetSandboxEngine, clearScenarioContext, resetGameUIState]);

  /**
   * Follow the completed game or use setup after a built-in exercise.
   */
  const rematch = useCallback(
    async (game?: GameState | null) => {
      await launch.run(async (signal) => {
        const rules = game ? rematchChoice(game, config.rules) : config.rules;
        const levels = config.playerTypes
          .slice(0, config.numPlayers)
          .flatMap((type, i) => (type === 'ai' ? [config.aiDifficulties[i] ?? 4] : []));
        const mode =
          deps.bestOfTwoActive === true ||
          staysOnDevice(
            config.boardType,
            rulesForNewGame(config.boardType, config.numPlayers, rules)
          )
            ? 'local_heuristic'
            : await checkOpponents(
                config.boardType,
                config.numPlayers,
                levels,
                false,
                signal,
                'rematch'
              );
        if (!mode || signal.aborted) return;

        // Reset state and start a new game with the same configuration.
        // Rematches are treated as generic sandbox games rather than
        // curated teaching scenarios, so we clear any scenario context.
        setIsSandboxVictoryModalDismissed(false);
        setSelected(undefined);
        setValidTargets([]);
        clearSandboxChoices();
        setSandboxStallWarning(null);
        setSandboxLastProgressAt(null);
        clearScenarioContext();

        // Re-initialize with the same config
        const interactionHandler = createSandboxInteractionHandler(
          config.playerTypes.slice(0, config.numPlayers)
        );
        const engine = initLocalSandboxEngine({
          boardType: config.boardType,
          numPlayers: config.numPlayers,
          playerTypes: config.playerTypes.slice(0, config.numPlayers) as LocalPlayerType[],
          aiDifficulties: config.aiDifficulties.slice(0, config.numPlayers),
          rules,
          interactionHandler,
        });

        // If the first player is AI, start the AI turn loop
        if (engine) {
          deps.onRematchStarted?.();
          if (deps.bestOfTwoActive === true) engine.configureOpponents?.(true, 'best_of_2');
          else engine.configureOpponents?.(mode === 'local_heuristic');
          const state = engine.getGameState();
          const current = state.players.find((p) => p.playerNumber === state.currentPlayer);
          if (current && current.type === 'ai') {
            maybeRunSandboxAiIfNeeded(engine);
          }
        }
      });
    },
    [
      launch,
      deps.onRematchStarted,
      deps.bestOfTwoActive,
      config,
      createSandboxInteractionHandler,
      initLocalSandboxEngine,
      maybeRunSandboxAiIfNeeded,
      setIsSandboxVictoryModalDismissed,
      setSelected,
      setValidTargets,
      clearSandboxChoices,
      setSandboxStallWarning,
      setSandboxLastProgressAt,
      clearScenarioContext,
    ]
  );

  return {
    actions: {
      startGame,
      startLocalGame,
      applyQuickStartPreset,
      resetToSetup,
      rematch,
    },
  };
}

export default useSandboxGameLifecycle;
