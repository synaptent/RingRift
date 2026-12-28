/**
 * @fileoverview SandboxGameHost - ADAPTER/HOST, NOT CANONICAL
 *
 * SSoT alignment: This component is a **React host** that bridges the sandbox
 * engine with client UI. It orchestrates UI state and lifecycle, not rules logic.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 * - FSM: `src/shared/engine/fsm/TurnStateMachine.ts`
 *
 * This host:
 * - Owns sandbox configuration (board type, seats, player kinds) via SandboxContext
 * - Starts sandbox games using ClientSandboxEngine
 * - Wires sandbox board interactions and local AI via useSandboxInteractions
 * - Renders sandbox-specific HUD (players, selection, phase help, stall diagnostics)
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { scenarioPositionError } from '../sandbox/scenarioValidation';
import { prepareRecordedPlayback } from '../sandbox/recordedPlayback';
import { RecordingError } from '../../shared/replay/recordedActions';
import { loadSandboxReview } from '../services/gameReview';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { v4 as uuid } from 'uuid';
import { ChoiceDialog } from '../components/ChoiceDialog';
import { VictoryModal, type TrainingSubmissionState } from '../components/VictoryModal';
import { getReplayService } from '../services/ReplayService';
import { BoardControlsOverlay } from '../components/BoardControlsOverlay';
import { ScenarioPickerModal } from '../components/ScenarioPickerModal';
import { SelfPlayBrowser } from '../components/SelfPlayBrowser';
import { SaveStateDialog } from '../components/SaveStateDialog';
import { RingPlacementCountDialog } from '../components/RingPlacementCountDialog';
import { LastStackDialog } from '../components/LastStackDialog';
import { MoveChoiceDialog } from '../components/MoveChoiceDialog';
import { TerritoryRegionChoiceDialog } from '../components/TerritoryRegionChoiceDialog';
import { LineRewardChoices } from '../components/game/LineRewardChoices';
import { GameTable } from '../components/game/GameTable';
import { GameTopBar } from '../components/game/GameTopBar';
import { TurnGuidePanel } from '../components/game/TurnGuidePanel';
import { namePlayers } from '../components/game/playerNames';
import {
  DECLINE_LABEL,
  describeChain,
  describeClaimCost,
  describeLandings,
  describeLastTurn,
  areasOnOffer,
  getTurnGuide,
  whoIsMissing,
  whyClaimable,
  type OptionalStep,
  LAST_MOVE_GUIDE,
} from '../components/game/turnGuide';
import { StatusBanner } from '../components/ui/StatusBanner';
import { Button } from '../components/ui/Button';
import { OnboardingModal } from '../components/OnboardingModal';
// Sandbox components for decomposed view
import { SandboxBoardSection, SandboxGameTools } from '../components/sandbox';
import { WatchControls, WATCH_SPEEDS, type WatchSpeed } from '../components/sandbox/WatchControls';
import { useFirstTimePlayer } from '../hooks/useFirstTimePlayer';
import { useTurnHelp } from '../hooks/useTurnHelp';
import { TeachingOverlay } from '../components/TeachingOverlay';
import { AIThinkTimeProgress } from '../components/AIThinkTimeProgress';
import { SandboxGameConfig } from '../components/SandboxGameConfig';
import { SiteNav } from '../components/SiteNav';
import { BOARD_CHOICES } from '../components/BoardPicker';
import { QUICK_START_PRESETS } from '../config/quickStartPresets';
import type { LoadableScenario } from '../sandbox/scenarioTypes';
import {
  BoardState,
  GameState,
  Move,
  PlayerChoice,
  PlayerChoiceResponseFor,
  Position,
  positionToString,
  stringToPosition,
  RingEliminationChoice,
} from '../../shared/types/game';
import { collapsesWholeLine } from '../../shared/engine/lineDecisionChoices';
import { formatPosition } from '../../shared/engine/notation';
import { hasJoinedEdges } from '../../shared/engine/standardRules';
import { enumerateTerritoryEliminationMoves } from '../../shared/engine';
import { didCurrentTurnIncludeRecoverySlide } from '../../shared/engine/turnHistory';
import { useAuth } from '../contexts/AuthContext';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { useSandbox, LocalConfig, LocalPlayerType } from '../contexts/SandboxContext';
import { useDisplayPreference } from '../hooks/useDisplayPreference';
import { useSandboxInteractions } from '../hooks/useSandboxInteractions';
import { canPickStacks } from '../hooks/useInvalidMoveFeedback';
import { useLastStackWarning } from '../hooks/useLastStackWarning';
import { useBoardPlayback, withShownTotals } from '../hooks/useBoardPlayback';
import {
  toBoardViewModel,
  toEventLogViewModel,
  toVictoryViewModel,
  toHUDViewModel,
  deriveBoardDecisionHighlights,
} from '../adapters/gameViewModels';
import {
  ScreenReaderAnnouncer,
  useGameAnnouncements,
  useGameStateAnnouncements,
} from '../components/ScreenReaderAnnouncer';
import type {
  ClientSandboxEngine,
  SandboxInteractionHandler,
} from '../sandbox/ClientSandboxEngine';
import {
  logSandboxScenarioLoaded,
  logSandboxScenarioCompleted,
} from '../sandbox/sandboxRulesUxTelemetry';
import { useSandboxDiagnostics } from '../hooks/useSandboxDiagnostics';
import { useBoardOverlays } from '../hooks/useBoardViewProps';
import { useGameLaunch, type LaunchStage } from '../hooks/useGameLaunch';
import { checkOpponents } from '../utils/aiOpponent';
import { chainPathOf } from '../utils/chainPath';
import { sandboxReplayPlayer } from '../sandbox/sandboxReplayPlayers';
import { continueRecording, useSandboxPersistence } from '../hooks/useSandboxPersistence';
import { useSandboxEvaluation } from '../hooks/useSandboxEvaluation';
import { useSandboxScenarios, type LoadedScenario } from '../hooks/useSandboxScenarios';
import { useGameSoundEffects } from '../hooks/useGameSoundEffects';
import { continueClock, useSandboxClock } from '../hooks/useSandboxClock';
import { useSandboxAITracking } from '../hooks/useSandboxAITracking';
import { useSandboxAIServiceStatus } from '../hooks/useSandboxAIServiceStatus';
import { useSandboxBoardSelection } from '../hooks/useSandboxBoardSelection';
import { useSandboxGameLifecycle } from '../hooks/useSandboxGameLifecycle';
import { useGlobalGameShortcuts } from '../hooks/useKeyboardNavigation';
import { useSoundOptional } from '../contexts/SoundContext';
import { AIServiceStatusBanner } from '../components/AIServiceStatusBanner';
import { getSandboxAiDiagnostics } from '../sandbox/sandboxAiDiagnostics';

interface SandboxSessionRecord {
  wins: number;
  losses: number;
}

interface SandboxAiTimingTotals {
  totalMs: number;
  moveCount: number;
}

const SANDBOX_SESSION_RECORD_STORAGE_KEY = 'ringrift_sandbox_session_record';

// The navigation entry still reports reload on every route change in this
// document. Clear the old session only once, before recording new games.
let resetAfterReload = false;

// SandboxProvider retains the engine across route changes. A rematch or a
// freshly loaded scenario gets a new engine, even if it reuses a game ID.
const recordedCompletions = new WeakSet<ClientSandboxEngine>();
const untimedGames = new WeakSet<ClientSandboxEngine>();
// Wall time in the result summary includes time away during an active game.
// The player clock and recorded move times have separate lifecycles.
const matchTimes = new WeakMap<
  ClientSandboxEngine,
  {
    gameId: string;
    startedAt: number;
    durationMs: number | null;
  }
>();

// The diagnostics store retains only the latest sample per seat. Accumulate
// observations alongside the board, outside React's replayable state updaters.
const aiTimings = new WeakMap<
  ClientSandboxEngine,
  {
    gameId: string;
    processed: Set<string>;
    totals: Record<number, SandboxAiTimingTotals>;
  }
>();
// A fresh engine can reuse an ID while the prior diagnostic is still visible.
const consumedDiagnostics = new WeakSet<object>();

/** After Undo the game goes on in a new engine. Carry over what belongs to the game. */
function continueGame(from: ClientSandboxEngine, to: ClientSandboxEngine, gameId: string) {
  // A result that was already counted is not counted again.
  if (recordedCompletions.has(from)) recordedCompletions.add(to);
  const time = matchTimes.get(from);
  if (time) matchTimes.set(to, { ...time, gameId, durationMs: null });
  const thinking = aiTimings.get(from);
  if (thinking) aiTimings.set(to, { ...thinking, gameId });
  continueClock(from, to);
  continueRecording(from, to, gameId);
}

// Explicit review requests are separate from automatic recording. Retain only
// their status with this board, including while its host is off screen.
type ReviewRequest = {
  gameId: string;
  pending: boolean;
  receipt: string | null;
  error: string | null;
  listeners: Set<() => void>;
};
const reviewRequests = new WeakMap<ClientSandboxEngine, ReviewRequest>();
const noReview: TrainingSubmissionState = {
  isAvailable: false,
  isSubmitting: false,
  wasSubmitted: false,
};

function loadSandboxSessionRecord(): SandboxSessionRecord {
  if (typeof window === 'undefined') {
    return { wins: 0, losses: 0 };
  }

  try {
    const navigationEntries = window.performance?.getEntriesByType?.('navigation') as
      PerformanceNavigationTiming[] | undefined;
    const navigationEntry = navigationEntries?.[0];

    if (navigationEntry?.type === 'reload' && !resetAfterReload) {
      window.sessionStorage.removeItem(SANDBOX_SESSION_RECORD_STORAGE_KEY);
      resetAfterReload = true;
      return { wins: 0, losses: 0 };
    }

    const raw = window.sessionStorage.getItem(SANDBOX_SESSION_RECORD_STORAGE_KEY);
    if (!raw) {
      return { wins: 0, losses: 0 };
    }

    const parsed = JSON.parse(raw) as Partial<SandboxSessionRecord> | null;
    const wins =
      typeof parsed?.wins === 'number' && Number.isFinite(parsed.wins) && parsed.wins >= 0
        ? Math.floor(parsed.wins)
        : 0;
    const losses =
      typeof parsed?.losses === 'number' && Number.isFinite(parsed.losses) && parsed.losses >= 0
        ? Math.floor(parsed.losses)
        : 0;

    return { wins, losses };
  } catch {
    return { wins: 0, losses: 0 };
  }
}

function persistSandboxSessionRecord(record: SandboxSessionRecord): void {
  if (typeof window === 'undefined') {
    return;
  }

  try {
    window.sessionStorage.setItem(SANDBOX_SESSION_RECORD_STORAGE_KEY, JSON.stringify(record));
  } catch {
    // Storage might be disabled; ignore.
  }
}

/** Marks a payment prompt this page worked out from the board, not one the engine waits for. */
const DERIVED_PAYMENT_ID = 'derived-territory-elim-';

/**
 * Host component for the local sandbox experience.
 *
 * Responsibilities:
 * - Own sandbox configuration (board type, seats, player kinds) via SandboxContext
 * - Start sandbox games using ClientSandboxEngine, optionally attempting a backend game first
 * - Wire sandbox board interactions and local AI via useSandboxInteractions
 * - Render sandbox-specific HUD (players, selection, phase help, stall diagnostics)
 *
 * Rules semantics remain in the shared TS engine + orchestrator; this host only orchestrates
 * sandbox UI and engine lifecycle.
 */
export const SandboxGameHost: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const { user, isLoading } = useAuth();
  const { colorVisionMode } = useAccessibility();
  const { markWelcomeSeen, markGameCompleted } = useFirstTimePlayer();
  const presetParam = searchParams.get('preset');

  const {
    config,
    setConfig,
    isConfigured,
    backendSandboxError,
    setBackendSandboxError,
    sandboxEngine,
    sandboxPendingChoice,
    sandboxChoiceResolverRef,
    setSandboxPendingChoice,
    sandboxCaptureChoice,
    setSandboxCaptureChoice,
    sandboxCaptureTargets,
    setSandboxCaptureTargets,
    sandboxLastProgressAt: _sandboxLastProgressAt,
    setSandboxLastProgressAt,
    sandboxStallWarning,
    setSandboxStallWarning,
    sandboxStateVersion: _sandboxStateVersion,
    setSandboxStateVersion,
    developerToolsEnabled,
    setDeveloperToolsEnabled: _setDeveloperToolsEnabled,
    sandboxMode: _sandboxMode,
    setSandboxMode,
    isBeginnerMode,
    initLocalSandboxEngine,
    resetSandboxEngine,
  } = useSandbox();

  // Local-only diagnostics / UX state
  const [isSandboxVictoryModalDismissed, setIsSandboxVictoryModalDismissed] = useState(false);

  // Optional replay review status
  const [trainingSubmissionState, setTrainingSubmissionState] =
    useState<TrainingSubmissionState>(noReview);
  const [sandboxGameDurationMs, setSandboxGameDurationMs] = useState<number | null>(null);
  const [sandboxAiTimingTotalsByPlayer, setSandboxAiTimingTotalsByPlayer] = useState<
    Record<number, SandboxAiTimingTotals>
  >({});
  const [sandboxSessionRecord, setSandboxSessionRecord] =
    useState<SandboxSessionRecord>(loadSandboxSessionRecord);

  // getGameState clones the board. A clock tick or a change in selection
  // must not re-trigger effects that react to changes in the actual game.
  // A pending decision can arrive before the enclosing turn resolves.
  const sandboxGameState = React.useMemo(
    () => sandboxEngine?.getGameState() ?? null,
    [sandboxEngine, _sandboxStateVersion, sandboxPendingChoice, sandboxCaptureChoice]
  );

  // Launch Game sits below the fold. Do not retain the setup page's
  // scroll offset when the board replaces it. Ordinary moves keep the view.
  const resumedEngine = useRef<ClientSandboxEngine | null>(null);
  useEffect(() => {
    if (sandboxEngine && sandboxEngine !== resumedEngine.current && document.scrollingElement)
      document.scrollingElement.scrollTop = 0;
  }, [sandboxEngine]);

  // Selection + valid target highlighting (extracted to useSandboxBoardSelection hook)
  const [boardSelection, boardSelectionActions] = useSandboxBoardSelection();
  // Destructure for convenience - 'selected' is used extensively throughout the component
  // Note: internal 'selected' remains Position | undefined for compatibility with useSandboxInteractions
  const selected = boardSelection.selectedCell ?? undefined;
  const validTargets = boardSelection.highlightedCells;
  const setSelected = (pos: Position | undefined) =>
    boardSelectionActions.setSelectedCell(pos ?? null);
  const setValidTargets = boardSelectionActions.setHighlightedCells;

  const getSavedOpening = useCallback(
    () => sandboxEngine?.getSerializedOpening?.() ?? null,
    [sandboxEngine]
  );

  // Sandbox diagnostics: save state dialog, export handlers, debug utilities
  // Extracted via useSandboxDiagnostics hook for cleaner component structure
  const { state: diagnosticsState, actions: diagnosticsActions } = useSandboxDiagnostics(
    sandboxGameState,
    getSavedOpening
  );

  // What the board draws besides the pieces. The spaces already show who neighbours
  // whom, so the movement lines are there for players who ask for them.
  const {
    overlays,
    setShowMovementGrid,
    setShowValidTargets,
    setShowLineOverlays,
    setShowTerritoryOverlays,
  } = useBoardOverlays({
    showMovementGrid: false,
    showValidTargets: true,
    showLineOverlays: true,
    showTerritoryOverlays: true,
  });

  // Help / controls overlay for the active sandbox host
  const [showBoardControls, setShowBoardControls] = useState(false);

  // Sidebar density: keep replay/diagnostics tools available without
  // overwhelming onboarding and casual sandbox sessions.
  const { value: showAdvancedSidebarPanels, change: setShowAdvancedSidebarPanels } =
    useDisplayPreference('ringrift_sandbox_sidebar_show_advanced', false);

  const sound = useSoundOptional();

  // Set further down, once everything a move back has to put right is known.
  const undoRef = useRef<(() => void) | null>(null);

  useGlobalGameShortcuts({
    onUndo: () => undoRef.current?.(),
    onShowHelp: () => {
      if (!isConfigured || !sandboxEngine) {
        return;
      }
      setShowBoardControls((prev) => !prev);
    },
    onToggleMute: () => {
      if (!sound) {
        return;
      }
      const nextMuted = !sound.muted;
      sound.toggleMute();
      toast(nextMuted ? 'Muted' : 'Sound on', { id: 'mute-toggle' });
    },
    onToggleFullscreen: () => {
      if (typeof document === 'undefined') return;

      if (document.fullscreenElement) {
        void document.exitFullscreen?.();
        return;
      }

      void document.documentElement.requestFullscreen?.();
    },
  });

  // Factory for creating interaction handlers for sandbox engine instances
  const createSandboxInteractionHandler = useCallback(
    (playerTypesSnapshot: LocalPlayerType[]): SandboxInteractionHandler => {
      return {
        async requestChoice<TChoice extends PlayerChoice>(
          choice: TChoice
        ): Promise<PlayerChoiceResponseFor<TChoice>> {
          const playerKind = playerTypesSnapshot[choice.playerNumber - 1] ?? 'human';

          // AI players: pick a random option without involving the UI.
          if (playerKind === 'ai') {
            const optionsArray = choice.options as TChoice['options'];
            if (optionsArray.length === 0) {
              throw new Error('SandboxInteractionHandler: no options available for AI choice');
            }
            const selectedOption = optionsArray[
              Math.floor(Math.random() * optionsArray.length)
            ] as TChoice['options'][number];

            return {
              choiceId: choice.id,
              playerNumber: choice.playerNumber,
              choiceType: choice.type,
              selectedOption,
            } as PlayerChoiceResponseFor<TChoice>;
          }

          // Human players with a single available option: auto-resolve the
          // choice without surfacing any blocking UI.
          // RR-FIX-2026-01-10: Exception for ring_elimination - always show UI for visual feedback
          // so human players see stack highlighting and confirmation even for single-option eliminations.
          const autoOptions = choice.options as TChoice['options'];
          if (autoOptions.length === 1 && choice.type !== 'ring_elimination') {
            const onlyOption = autoOptions[0] as TChoice['options'][number];
            return {
              choiceId: choice.id,
              playerNumber: choice.playerNumber,
              choiceType: choice.type,
              selectedOption: onlyOption,
            } as PlayerChoiceResponseFor<TChoice>;
          }

          // Human players
          if (choice.type === 'capture_direction') {
            const targets: Position[] = choice.options.map((opt) => opt.landingPosition);
            setSandboxCaptureChoice(choice);
            setSandboxCaptureTargets(targets);
          } else {
            // RR-FIX-2026-01-10: Clear any stale capture choice to ensure activePendingChoice
            // uses sandboxPendingChoice. This prevents a leftover sandboxCaptureChoice from
            // blocking ring_elimination or region_order UI.
            setSandboxCaptureChoice(null);
            setSandboxCaptureTargets([]);
            setSandboxPendingChoice(choice);
          }

          return new Promise<PlayerChoiceResponseFor<TChoice>>((resolve) => {
            sandboxChoiceResolverRef.current = ((
              response: PlayerChoiceResponseFor<PlayerChoice>
            ) => {
              resolve(response as PlayerChoiceResponseFor<TChoice>);
            }) as (response: PlayerChoiceResponseFor<PlayerChoice>) => void;
          });
        },
      };
    },
    [
      sandboxChoiceResolverRef,
      setSandboxCaptureChoice,
      setSandboxCaptureTargets,
      setSandboxPendingChoice,
    ]
  );

  // ═══════════════════════════════════════════════════════════════════════════
  // SCENARIO/REPLAY STATE - using extracted scenarios hook
  // ═══════════════════════════════════════════════════════════════════════════

  // A restored board may show a payment without asking for a response.
  // Its click must never resolve a promise left by the previous board.
  const clearSandboxChoices = useCallback(() => {
    sandboxChoiceResolverRef.current = null;
    setSandboxPendingChoice(null);
    setSandboxCaptureChoice(null);
    setSandboxCaptureTargets([]);
  }, [
    sandboxChoiceResolverRef,
    setSandboxPendingChoice,
    setSandboxCaptureChoice,
    setSandboxCaptureTargets,
  ]);

  const { clearSelection: clearBoardSelection } = boardSelectionActions;
  const resetGameUIState = useCallback(() => {
    clearSandboxChoices();
    clearBoardSelection();
    setIsSandboxVictoryModalDismissed(false);
    setBackendSandboxError(null);
    setSandboxStallWarning(null);
    setSandboxLastProgressAt(null);
  }, [clearSandboxChoices, clearBoardSelection, setSandboxStallWarning, setSandboxLastProgressAt]);

  // Loading a mid-turn position already selects the placed stack in the engine.
  // Mirror that selection after resetting the UI so a landing works immediately.
  const { setSelectedCell } = boardSelectionActions;
  const restorePlacedStack = useCallback(
    (engine: ClientSandboxEngine) => {
      const { gameStatus, currentPhase, mustMoveFromStackKey, players, currentPlayer } =
        engine.getGameState();
      if (gameStatus !== 'active' || currentPhase !== 'movement' || !mustMoveFromStackKey) return;
      if (!players.some((p) => p.playerNumber === currentPlayer && p.type === 'human')) return;
      const stack = stringToPosition(mustMoveFromStackKey);
      setSelectedCell(stack);
      setValidTargets(engine.getValidLandingPositionsForCurrentPlayer(stack));
    },
    [setSelectedCell, setValidTargets]
  );

  // Leaving practice unmounts the board selection, while its engine survives.
  // Restore only the engine we returned to. Later turns own their own selection.
  const engineOnEntry = useRef(sandboxEngine);
  useEffect(() => {
    const engine = engineOnEntry.current;
    engineOnEntry.current = null;
    if (engine && engine === sandboxEngine) restorePlacedStack(engine);
  }, [sandboxEngine, restorePlacedStack]);

  // Choose the same seats for the preflight, the engine and a future rematch.
  const scenarioSeats = useCallback(
    (count: number, playback: boolean, keepSeats = false): LocalPlayerType[] => {
      const everyone = () => Array.from({ length: count }, () => 'human' as const);
      if (playback) return everyone();
      if (keepSeats) {
        // People who chose to play each other should not meet a computer in an added seat.
        const chosen = config.playerTypes.slice(0, config.numPlayers);
        if (chosen.every((type) => type === 'human')) return everyone();
      } else if (count === 2) {
        return ['human', 'ai'];
      }
      return config.playerTypes.slice(0, count);
    },
    [config.playerTypes, config.numPlayers]
  );

  const [launchStage, setLaunchStage] = useState<LaunchStage>(null);
  const [startingPreset, setStartingPreset] = useState(false);
  const setupFields = useRef<HTMLFieldSetElement>(null);
  const setupTrigger = useRef<HTMLButtonElement | null>(null);
  const cancelCheck = useRef<HTMLButtonElement>(null);
  const transferredFocus = useRef<HTMLButtonElement | null>(null);
  const updateLaunchStage = useCallback((stage: LaunchStage) => {
    // A disabled fieldset drops keyboard focus before the next layout effect.
    if (stage === 'checking') {
      const active = document.activeElement;
      setupTrigger.current =
        active instanceof HTMLButtonElement && setupFields.current?.contains(active)
          ? active
          : null;
    }
    setLaunchStage(stage);
    if (!stage) setStartingPreset(false);
  }, []);
  const launch = useGameLaunch(updateLaunchStage);

  React.useLayoutEffect(() => {
    transferredFocus.current = null;
    const trigger = setupTrigger.current;
    if (!launchStage) setupTrigger.current = null;
    if (!trigger || !setupFields.current?.contains(trigger)) return;
    if (document.activeElement !== document.body && document.activeElement !== trigger) return;
    if (launchStage === 'creating') return;
    const target = launchStage === 'checking' ? cancelCheck.current : trigger;
    transferredFocus.current = target;
    target?.focus();
  }, [launchStage]);

  const pendingFork = useRef<{ position: GameState; signal: AbortSignal } | null>(null);
  const checkScenario = useCallback(
    (
      board: GameState['boardType'],
      count: number,
      {
        playback = false,
        keepSeats = false,
        fork,
        rules = fork?.rulesOptions,
      }: {
        playback?: boolean;
        keepSeats?: boolean;
        fork?: GameState;
        rules?: GameState['rulesOptions'];
      }
    ) =>
      launch.run(async (signal) => {
        if (hasJoinedEdges(rules)) return 'local_heuristic' as const;
        const levels = scenarioSeats(count, playback, keepSeats).flatMap((kind, i) =>
          kind === 'ai' ? [config.aiDifficulties[i] ?? 4] : []
        );
        // Only an admitted fork owns cancellation. An older reply must not
        // release a new check started after the player moved on.
        if (fork) pendingFork.current = { position: fork, signal };
        try {
          return await checkOpponents(board, count, levels, false, signal);
        } finally {
          if (pendingFork.current?.signal === signal) pendingFork.current = null;
        }
      }),
    [launch, scenarioSeats, config.aiDifficulties]
  );

  // Callback to initialize sandbox engine with a scenario
  const initSandboxWithScenario = useCallback(
    (scenario: LoadableScenario): ClientSandboxEngine | null => {
      // Validation must finish before setConfig or initLocalSandboxEngine.
      const playback = prepareRecordedPlayback(scenario);
      const playerTypes = scenarioSeats(
        scenario.playerCount,
        Boolean(scenario.selfPlayMeta),
        scenario.keepSeats
      );
      setConfig((prev) => ({
        ...prev,
        boardType: scenario.boardType,
        numPlayers: scenario.playerCount,
        playerTypes: [...playerTypes, ...prev.playerTypes.slice(scenario.playerCount)],
      }));

      // Create interaction handler
      const interactionHandler = createSandboxInteractionHandler(playerTypes);

      // Initialize sandbox engine (use config's aiDifficulties for scenarios)
      const engine = initLocalSandboxEngine({
        boardType: scenario.boardType,
        numPlayers: scenario.playerCount,
        playerTypes,
        aiDifficulties: config.aiDifficulties.slice(0, scenario.playerCount),
        interactionHandler,
      });

      if (!engine) return null;

      // Ordinary teaching scenarios can start live. Preserve recorded results.
      const scenarioState = scenario.selfPlayMeta
        ? scenario.state
        : { ...scenario.state, gameId: engine.getGameState().id };

      engine.initFromSerializedState(
        scenarioState,
        playerTypes,
        interactionHandler,
        config.aiDifficulties.slice(0, scenario.playerCount),
        playback,
        scenario.opening,
        !scenario.selfPlayMeta
      );
      return engine;
    },
    [
      config.aiDifficulties,
      scenarioSeats,
      setConfig,
      createSandboxInteractionHandler,
      initLocalSandboxEngine,
    ]
  );

  // Callback when scenario is loaded (for telemetry)
  const handleScenarioLoadComplete = useCallback((scenario: LoadedScenario) => {
    void logSandboxScenarioLoaded(scenario as LoadableScenario);
  }, []);

  // Callback to bump state version
  const handleStateVersionChange = useCallback(() => {
    setSandboxStateVersion((v) => v + 1);
  }, []);

  // Scenarios hook - manages replay, history, and scenario state
  const {
    lastLoadedScenario,
    setLastLoadedScenario,
    showScenarioPicker,
    setShowScenarioPicker,
    showSelfPlayBrowser,
    setShowSelfPlayBrowser,
    isInReplayMode,
    setIsInReplayMode,
    replayState,
    setReplayState,
    replayAnimation,
    setReplayAnimation,
    clearReplay,
    isViewingHistory,
    setIsViewingHistory,
    historyViewIndex,
    setHistoryViewIndex,
    hasHistorySnapshots,
    setHasHistorySnapshots,
    handleLoadScenario: hookHandleLoadScenario,
    handleForkFromReplay: hookHandleForkFromReplay,
    clearScenarioContext,
    originalScenarioRef,
  } = useSandboxScenarios<LoadableScenario>({
    initSandboxWithScenario,
    onScenarioLoaded: handleScenarioLoadComplete,
    onStateVersionChange: handleStateVersionChange,
    onUIStateReset: resetGameUIState,
  });

  // Resolving the first profile lookup keeps drafts and the pending launch.
  const account = user?.id ?? (isLoading ? undefined : null);
  const [session, setSession] = useState({ account, generation: 0 });
  if (session.account !== account) {
    setSession({
      account,
      generation: session.account === undefined ? session.generation : session.generation + 1,
    });
    // Keep the live game, but never commit the old viewer's replay to the board or save dialog.
    if (session.account != null) clearReplay();
  }
  React.useLayoutEffect(() => {
    if (session.generation > 0) launch.cancel();
  }, [launch, session.generation]);

  // A fork is tied to one snapshot, even when another move has the same game id.
  useEffect(() => {
    const fork = pendingFork.current;
    if (fork && !fork.signal.aborted && (!isInReplayMode || replayState !== fork.position)) {
      launch.cancel();
    }
  }, [launch, isInReplayMode, replayState]);

  // AI evaluation state - using extracted evaluation hook
  const {
    evaluationHistory: sandboxEvaluationHistory,
    evaluationError: sandboxEvaluationError,
    isEvaluating: isSandboxAnalysisRunning,
    requestEvaluation: requestSandboxEvaluation,
    clearHistory: _clearEvaluationHistory,
  } = useSandboxEvaluation({
    engine: sandboxEngine,
    developerToolsEnabled,
    isInReplayMode,
    isViewingHistory,
  });

  // ═══════════════════════════════════════════════════════════════════════════
  // SCENARIO HANDLERS - wrap hook handlers with self-play specific logic
  // ═══════════════════════════════════════════════════════════════════════════

  /**
   * Load a scenario from the scenario picker.
   * Wraps the hook handler to add self-play replay logic.
   */
  const handleLoadScenario = useCallback(
    async (scenario: LoadableScenario) => {
      try {
        // Device cards only need display metadata to appear in the picker.
        // Validate the actual position before checking seats or replacing a
        // live game. Recorded timelines have their own full replay check.
        if (!scenario.selfPlayMeta?.moves) {
          const problem = scenarioPositionError(
            scenario.state,
            scenario.boardType,
            scenario.playerCount
          );
          if (problem) {
            toast.error(problem);
            return;
          }
        }
        const mode = await checkScenario(scenario.boardType, scenario.playerCount, {
          playback: Boolean(scenario.selfPlayMeta),
          keepSeats: scenario.keepSeats ?? false,
          rules: scenario.state.rulesOptions,
        });
        if (!mode) return;
        const engine = hookHandleLoadScenario(scenario);
        if (!engine) return;
        engine.configureOpponents(mode === 'local_heuristic');
        restorePlacedStack(engine);
        // useSandboxAITracking schedules each live turn. A second timer here
        // would race the same request or open another consent prompt.

        toast.success(`Loaded scenario: ${scenario.name}`);
      } catch (err) {
        if (err instanceof RecordingError) {
          toast.error(err.message);
          return;
        }
        console.error('[SandboxGameHost] Error loading scenario:', err);
        toast.error('Failed to load scenario');
      }
    },
    [checkScenario, hookHandleLoadScenario, restorePlacedStack]
  );

  /**
   * Fork from a replay position - wraps the hook handler.
   */
  const handleForkFromReplay = useCallback(
    async (state: GameState) => {
      if (state.gameStatus !== 'active' || state.currentPhase === 'game_over') return;
      const mode = await checkScenario(state.boardType, state.players.length, { fork: state });
      if (!mode) return;
      const engine = hookHandleForkFromReplay(state, state.moveHistory?.length ?? 0);
      if (!engine) return;
      engine.configureOpponents(mode === 'local_heuristic');
      restorePlacedStack(engine);
      setSandboxStateVersion(0);
      await engine.takeEmptySteps();
      setSandboxStateVersion((v) => v + 1);
    },
    [checkScenario, hookHandleForkFromReplay, restorePlacedStack, setSandboxStateVersion]
  );

  /**
   * Reset to last loaded scenario - wraps the hook handler.
   */
  const handleResetScenario = useCallback(() => {
    const scenario = originalScenarioRef.current;
    if (!scenario) return;

    // Use handleLoadScenario to ensure self-play replay happens again
    handleLoadScenario(scenario);
  }, [handleLoadScenario, originalScenarioRef]);

  // With only computers at the board, the person watching sets the pace.
  const onlyComputers = !!sandboxGameState?.players.every((p) => p.type === 'ai');
  const [watchPaused, setWatchPaused] = useState(false);
  const [watchSpeed, setWatchSpeed] = useState<WatchSpeed>('Normal');
  const [stepping, setStepping] = useState(false);
  const isPaused = onlyComputers && watchPaused;
  useEffect(() => {
    setWatchPaused(false);
    // A new game has its own timeline. Leave the previous board's read-only review.
    setIsViewingHistory(false);
    setHistoryViewIndex(0);
    setHasHistorySnapshots(true);
  }, [sandboxEngine, setIsViewingHistory, setHistoryViewIndex, setHasHistorySnapshots]);

  // What the board shows runs a little behind the game, so each move can be followed.
  const playback = useBoardPlayback(sandboxGameState, {
    practice: true,
    over: !!sandboxEngine?.getVictoryResult(),
    enabled: !isInReplayMode && !isViewingHistory,
    rate: onlyComputers && watchSpeed === 'Fast' ? 2.5 : 1,
    localSeats: (sandboxGameState?.players ?? [])
      .filter((p) => p.type === 'human')
      .map((p) => p.playerNumber),
  });

  // The computer whose move is on show. The next player's turn begins after it.
  const shownComputer = sandboxGameState?.players.find(
    (p) => p.playerNumber === playback.mover && p.type === 'ai'
  );

  // Sandbox clock: time control state via extracted hook
  const {
    clockEnabled: sandboxClockEnabled,
    setClockEnabled: setSandboxClockEnabled,
    timeControl: sandboxTimeControl,
    playerTimes: sandboxPlayerTimes,
    resetPlayerTimes: resetSandboxPlayerTimes,
    flaggedPlayer: sandboxFlaggedPlayer,
  } = useSandboxClock(
    sandboxGameState,
    !sandboxEngine || !untimedGames.has(sandboxEngine),
    sandboxEngine,
    !!shownComputer
  );

  // A route change unmounts the clock, but the same board can resume.
  // Restore the choice on mount before the clock can charge the human.
  useEffect(() => {
    if (!sandboxEngine) return;
    if (sandboxClockEnabled) untimedGames.delete(sandboxEngine);
    else untimedGames.add(sandboxEngine);
  }, [sandboxEngine, sandboxClockEnabled]);

  useEffect(() => {
    if (sandboxFlaggedPlayer == null || !sandboxEngine) return;
    if (sandboxEngine.forfeitOnTime(sandboxFlaggedPlayer)) {
      resetGameUIState();
      const { gameStatus, players } = sandboxEngine.getGameState();
      // A delayed opponent reply must not replace a newly finished game.
      // A cancelled fork can still be settling behind a newer launch.
      const fork = pendingFork.current;
      if (gameStatus === 'completed' && fork && !fork.signal.aborted) {
        launch.cancel();
      }
      if (gameStatus === 'active') {
        const player = players.find((p) => p.playerNumber === sandboxFlaggedPlayer);
        const name = player?.username ?? `Player ${sandboxFlaggedPlayer}`;
        toast(`${name} ran out of time. The others play on.`);
      }
      setSandboxStateVersion((v) => v + 1);
    }
  }, [sandboxFlaggedPlayer, sandboxEngine, launch, resetGameUIState, setSandboxStateVersion]);

  // Game storage state - using extracted persistence hook
  const {
    autoSaveGames,
    setAutoSaveGames,
    gameSaveStatus,
    pendingLocalGames,
    syncState,
    initialGameStateRef,
    gameSavedRef: _gameSavedRef,
    cloneInitialGameState: _cloneInitialGameState,
  } = useSandboxPersistence({
    engine: sandboxEngine,
    playerTypes: config.playerTypes as LocalPlayerType[],
    numPlayers: config.numPlayers,
    stateVersion: _sandboxStateVersion,
    serverPersistenceEnabled: Boolean(user),
    ...(user && { accountId: user.id }),
    ending: playback.ending,
  });

  // Screen reader announcements for accessibility - using priority queue (mirrors BackendGameHost)
  const { queue: announcementQueue, announce, removeAnnouncement } = useGameAnnouncements();

  const lastSandboxPhaseRef = useRef<string | null>(null);
  // RR-FIX-2026-01-12: Track the last processed pending choice ID to prevent infinite re-render
  // when setting elimination targets. Without this, the useEffect that handles ring_elimination
  // choices would call setValidTargets on every render, triggering itself via validTargets.length.
  const lastProcessedPendingChoiceIdRef = useRef<string | null>(null);
  // Reset clears the board selection and creates a new engine, even when
  // the new position has exactly the same forced continuation.
  const lastChainCaptureInitRef = useRef<{ engine: ClientSandboxEngine; key: string } | null>(null);

  // Sandbox-only visual cue: transient highlight of newly-collapsed line
  // segments, populated from the engine after automatic line processing.
  const [recentLineHighlights, setRecentLineHighlights] = useState<Position[]>([]);

  const {
    handleCellClick: handleSandboxCellClick,
    handleMissedDrop: handleSandboxMissedDrop,
    handleCellDoubleClick: handleSandboxCellDoubleClick,
    handleCellContextMenu: handleSandboxCellContextMenu,
    maybeRunSandboxAiIfNeeded,
    runSandboxAiTurnLoop,
    clearSelection: clearSandboxSelection,
    shakingCellKey: sandboxShakingCellKey,
    invalidMoveMessage,
    ringPlacementCountPrompt: sandboxRingPlacementCountPrompt,
    closeRingPlacementCountPrompt,
    confirmRingPlacementCountPrompt,
    recoveryChoices: sandboxRecoveryChoices,
    resolveRecoveryChoice: resolveSandboxRecoveryChoice,
    territoryRegionPrompt: sandboxTerritoryRegionPrompt,
    closeTerritoryRegionPrompt,
    confirmTerritoryRegionPrompt,
    scheduleFollowUp,
  } = useSandboxInteractions({
    selected,
    setSelected,
    validTargets,
    setValidTargets,
    choiceResolverRef: sandboxChoiceResolverRef,
    aiPaused: isPaused || isInReplayMode || isViewingHistory,
    aiMinMoveMs: onlyComputers ? WATCH_SPEEDS[watchSpeed] : 0,
    whenShown: playback.whenShown,
  });

  const stepComputers = async () => {
    setStepping(true);
    try {
      await runSandboxAiTurnLoop(undefined, 1);
    } finally {
      setStepping(false);
    }
  };

  const canUndo =
    !isInReplayMode && !isViewingHistory && (sandboxEngine?.getUndoIndex?.() ?? null) !== null;

  /** Back to the person's last step. The old engine keeps its game, so nothing is half undone. */
  const undoLastStep = () => {
    const index = sandboxEngine?.getUndoIndex() ?? null;
    if (!sandboxEngine || !sandboxGameState || index === null) return;
    const gameId =
      sandboxGameState.gameStatus === 'active' ? sandboxGameState.id : `sandbox-${uuid()}`;
    const earlier = sandboxEngine.getPlaybackUntil(index, gameId);
    if (!earlier) {
      toast.error('That move can’t be taken back.');
      return;
    }
    const playerTypes = earlier.final.players.map((p): LocalPlayerType =>
      p.type === 'ai' ? 'ai' : 'human'
    );
    const interactionHandler = createSandboxInteractionHandler(playerTypes);
    resetGameUIState();
    const engine = initLocalSandboxEngine({
      boardType: earlier.final.boardType,
      numPlayers: playerTypes.length,
      playerTypes,
      interactionHandler,
    });
    engine.resumeFrom(sandboxEngine, earlier, interactionHandler);
    continueGame(sandboxEngine, engine, gameId);
    resumedEngine.current = engine;
    restorePlacedStack(engine);
    setSandboxStateVersion((v) => v + 1);
  };
  const choosingInDialog =
    !!sandboxRingPlacementCountPrompt ||
    !!sandboxRecoveryChoices?.length ||
    !!sandboxTerritoryRegionPrompt;
  undoRef.current = canUndo && !choosingInDialog ? undoLastStep : null;

  // Game lifecycle: start, reset, rematch, and preset handlers via extracted hook
  const { actions: lifecycleActions } = useSandboxGameLifecycle({
    hasBoard: !!sandboxEngine,
    launch,
    clockEnabled: sandboxClockEnabled,
    timeControl: sandboxTimeControl,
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
    setSandboxStateVersion,
    setLastLoadedScenario,
    setIsSandboxVictoryModalDismissed,
    setSandboxMode,
  });

  // Consume any recent line highlights from the sandbox engine whenever the
  // sandbox state version advances. Highlights are cleared automatically
  // after a short delay so they behave as a brief visual cue rather than a
  // persistent overlay.
  useEffect(() => {
    if (!sandboxEngine) {
      setRecentLineHighlights([]);
      return;
    }

    const positions =
      // eslint-disable-next-line @typescript-eslint/no-explicit-any -- duck-typing for optional engine method
      typeof (sandboxEngine as any).consumeRecentLineHighlights === 'function'
        ? sandboxEngine.consumeRecentLineHighlights()
        : [];

    if (positions.length === 0) {
      setRecentLineHighlights([]);
      return;
    }

    setRecentLineHighlights(positions);

    const timeoutId = window.setTimeout(() => {
      setRecentLineHighlights([]);
    }, 1800);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [sandboxEngine, _sandboxStateVersion]);

  // Seat types and AI strengths are kept per seat (all four), so changing
  // the player count leaves them as they were. A change that sets them (the
  // "All Human" / "All AI" buttons) must win: this used to put the previous
  // list back after spreading the change, so those buttons did nothing.
  const handleSetupChange = (partial: Partial<LocalConfig>) => {
    setConfig((prev) => ({
      ...prev,
      ...partial,
      playerTypes: partial.playerTypes ?? prev.playerTypes,
      aiDifficulties: partial.aiDifficulties ?? prev.aiDifficulties,
    }));
  };

  const handlePlayerTypeChange = (index: number, type: LocalPlayerType) => {
    setConfig((prev) => {
      const next = [...prev.playerTypes];
      next[index] = type;
      return { ...prev, playerTypes: next };
    });
  };

  const handleAIDifficultyChange = (index: number, difficulty: number) => {
    setConfig((prev) => {
      const next = [...prev.aiDifficulties];
      next[index] = difficulty;
      return { ...prev, aiDifficulties: next };
    });
  };

  // Game lifecycle functions are now provided by useSandboxGameLifecycle hook:
  // - lifecycleActions.startLocalGame(config) - start local-only sandbox
  // - lifecycleActions.startGame(config) - attempt backend, fallback to local
  // - lifecycleActions.applyQuickStartPreset(preset) - apply preset and start
  // - lifecycleActions.resetToSetup() - return to setup screen
  // - lifecycleActions.rematch() - start new game with same config

  // Keep the preset action separate from the inline actions object returned by
  // the lifecycle hook. The function itself is memoized by the hook, while the
  // containing object is recreated on each render.
  const applyQuickStartPreset = lifecycleActions.applyQuickStartPreset;

  const [showIntro, setShowIntro] = useState(false);
  const presetHandledRef = useRef<string | null>(null);
  const linkedPreset = presetParam && QUICK_START_PRESETS.find((p) => p.id === presetParam);

  useEffect(() => {
    if (!presetParam) {
      presetHandledRef.current = null;
      return;
    }

    // Applying a preset updates the sandbox config, which can replace the
    // memoized action before React Router has committed the query-string
    // update. Mark the value handled before either update so the effect cannot
    // start the same preset twice during that transition.
    if (presetHandledRef.current === presetParam) {
      return;
    }
    // StrictMode immediately cleans up the first mounted effect. Starting
    // there aborts the request but consumes the URL and leaves setup busy.
    // Let only the surviving effect handle the preset.
    let active = true;
    queueMicrotask(() => {
      if (!active || presetHandledRef.current === presetParam) return;
      presetHandledRef.current = presetParam;

      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.delete('preset');
          return next;
        },
        { replace: true }
      );

      if (!linkedPreset) {
        toast.error(`Unknown sandbox preset: ${presetParam}`);
        return;
      }

      setStartingPreset(true);
      applyQuickStartPreset(linkedPreset);
    });
    return () => {
      active = false;
    };
  }, [presetParam, linkedPreset, setSearchParams, applyQuickStartPreset]);

  // Handler for starting tutorial from onboarding modal - selects "Learn the Basics"
  const handleStartTutorial = useCallback(() => {
    const learnBasicsPreset = QUICK_START_PRESETS.find((p) => p.id === 'learn-basics');
    if (learnBasicsPreset) {
      applyQuickStartPreset(learnBasicsPreset);
    }
  }, [applyQuickStartPreset]);

  const handleStartLocalGame = async () => {
    await lifecycleActions.startGame(config);
  };

  // AI tracking: timing, diagnostics, ladder health via extracted hook
  const { state: aiTrackingState, actions: aiTrackingActions } = useSandboxAITracking(
    sandboxEngine,
    sandboxGameState,
    maybeRunSandboxAiIfNeeded
  );

  // AI service status: tracks connection status and fallback mode
  const { state: aiServiceState, actions: aiServiceActions } = useSandboxAIServiceStatus();

  // A service warning belongs to the game it happened in: clear it when a new
  // game (or scenario) replaces the engine, so it does not carry over.
  const { resetForNewGame: resetAiServiceStatus } = aiServiceActions;
  useEffect(() => {
    resetAiServiceStatus();
  }, [sandboxEngine, resetAiServiceStatus]);

  const sandboxVictoryResult = sandboxEngine ? sandboxEngine.getVictoryResult() : null;
  const sandboxGameEndExplanation = sandboxEngine ? sandboxEngine.getGameEndExplanation() : null;
  const sandboxAiAverageThinkTimeMsByPlayer: Record<number, number> = Object.fromEntries(
    Object.entries(sandboxAiTimingTotalsByPlayer)
      .filter(([, stats]) => stats.moveCount > 0)
      .map(([playerNumber, stats]) => [Number(playerNumber), stats.totalMs / stats.moveCount])
  );
  // Derive current player info for announcements
  const currentPlayerForAnnouncements =
    shownComputer ??
    sandboxGameState?.players.find((p) => p.playerNumber === sandboxGameState.currentPlayer);
  const currentPlayerName =
    currentPlayerForAnnouncements?.username || `Player ${sandboxGameState?.currentPlayer ?? 1}`;
  // Only one human seat gives personal feedback an unambiguous recipient.
  // Use the current roster, including after a swap, rather than the initial setup.
  const humanSeats = sandboxGameState?.players.filter((player) => player.type === 'human');
  const humanSeat = humanSeats?.length === 1 ? humanSeats[0].playerNumber : undefined;
  const isLocalPlayerTurn =
    humanSeat !== undefined && sandboxGameState?.currentPlayer === humanSeat;

  useGameSoundEffects({
    gameState: sandboxGameState,
    victoryState: playback.ending ? null : sandboxVictoryResult,
    ...(humanSeat !== undefined && { myPlayerNumber: humanSeat }),
  });

  // Use the automatic game state announcements hook
  useGameStateAnnouncements({
    ...(isConfigured &&
      sandboxGameState?.gameStatus === 'active' &&
      !sandboxVictoryResult && {
        currentPlayerName,
        isYourTurn: isLocalPlayerTurn && !shownComputer,
        phase: sandboxGameState.currentPhase,
      }),
    timeRemaining: null,
    isGameOver: !!sandboxVictoryResult,
    ...(sandboxVictoryResult && { victoryCondition: sandboxVictoryResult.reason }),
    ...(sandboxVictoryResult?.winner !== undefined && {
      winnerName:
        sandboxGameState?.players.find((p) => p.playerNumber === sandboxVictoryResult.winner)
          ?.username || `Player ${sandboxVictoryResult.winner}`,
    }),
    isWinner: humanSeat !== undefined && sandboxVictoryResult?.winner === humanSeat,
    announce,
  });

  useEffect(() => {
    if (!isConfigured || !sandboxEngine || !sandboxGameState) {
      setSandboxGameDurationMs(null);
      return;
    }
    const gameId = sandboxGameState.id;
    let timing = matchTimes.get(sandboxEngine);
    if (!timing || timing.gameId !== gameId) {
      // A loaded terminal position has no observed start.
      if (sandboxGameState.gameStatus !== 'active' || sandboxVictoryResult) {
        setSandboxGameDurationMs(null);
        return;
      }
      timing = { gameId, startedAt: Date.now(), durationMs: null };
      matchTimes.set(sandboxEngine, timing);
    }
    if (sandboxVictoryResult && timing.durationMs === null) {
      timing.durationMs = Math.max(0, Date.now() - timing.startedAt);
    }
    setSandboxGameDurationMs(timing.durationMs);
  }, [isConfigured, sandboxEngine, sandboxGameState, sandboxVictoryResult]);

  useEffect(() => {
    if (!sandboxEngine || !sandboxGameState) {
      setSandboxAiTimingTotalsByPlayer({});
      return;
    }
    const gameId = sandboxGameState.id;
    let timing = aiTimings.get(sandboxEngine);
    if (!timing || timing.gameId !== gameId) {
      timing = { gameId, processed: new Set(), totals: {} };
      aiTimings.set(sandboxEngine, timing);
    }

    for (const entry of Object.values(getSandboxAiDiagnostics())) {
      if (
        entry.gameId !== gameId ||
        consumedDiagnostics.has(entry) ||
        typeof entry.thinkingTimeMs !== 'number' ||
        !Number.isFinite(entry.thinkingTimeMs)
      ) {
        continue;
      }
      consumedDiagnostics.add(entry);
      const key = `${entry.playerNumber}:${entry.timestamp}`;
      if (timing.processed.has(key)) continue;
      timing.processed.add(key);

      const prior = timing.totals[entry.playerNumber] ?? { totalMs: 0, moveCount: 0 };
      timing.totals = {
        ...timing.totals,
        [entry.playerNumber]: {
          totalMs: prior.totalMs + Math.max(0, entry.thinkingTimeMs),
          moveCount: prior.moveCount + 1,
        },
      };
    }
    setSandboxAiTimingTotalsByPlayer(timing.totals);
  }, [sandboxEngine, sandboxGameState]);

  // Track victory for onboarding and telemetry (separate from announcements)
  useEffect(() => {
    if (sandboxEngine && sandboxVictoryResult && !recordedCompletions.has(sandboxEngine)) {
      recordedCompletions.add(sandboxEngine);

      if (
        humanSeat !== undefined &&
        sandboxVictoryResult.reason !== 'draw' &&
        sandboxVictoryResult.winner !== undefined
      ) {
        setSandboxSessionRecord((previousRecord) => {
          const nextRecord =
            sandboxVictoryResult.winner === humanSeat
              ? { wins: previousRecord.wins + 1, losses: previousRecord.losses }
              : { wins: previousRecord.wins, losses: previousRecord.losses + 1 };

          persistSandboxSessionRecord(nextRecord);
          return nextRecord;
        });
      }

      // Mark first game completed for onboarding tracking
      markGameCompleted();

      // Emit sandbox_scenario_completed for curated teaching scenarios when applicable.
      if (lastLoadedScenario) {
        void logSandboxScenarioCompleted({
          scenario: lastLoadedScenario,
          victoryReason: sandboxVictoryResult.reason,
        });
      }
    }
  }, [sandboxEngine, sandboxVictoryResult, humanSeat, markGameCompleted, lastLoadedScenario]);

  // Follow the retained board's request without letting a late completion
  // mark a rematch as shared. Persistence captures the opening before this effect.
  useEffect(() => {
    const human = sandboxGameState?.players.find((p) => p.type === 'human');
    if (
      !sandboxEngine ||
      !sandboxGameState ||
      !sandboxVictoryResult ||
      !human ||
      sandboxVictoryResult.winner !== human.playerNumber ||
      !sandboxGameState.players.some((p) => p.type === 'ai') ||
      hasJoinedEdges(sandboxGameState.rulesOptions) ||
      !sandboxGameState.moveHistory.length
    ) {
      setTrainingSubmissionState(noReview);
      return;
    }
    const gameId = sandboxGameState.id;
    const previous = reviewRequests.get(sandboxEngine);
    const request: ReviewRequest =
      previous?.gameId === gameId
        ? previous
        : {
            gameId,
            pending: false,
            receipt: null,
            error: null,
            listeners: new Set(),
          };
    reviewRequests.set(sandboxEngine, request);

    const reflect = () => {
      let unavailable: string | null = null;
      if (!getReplayService().isConfigured()) {
        unavailable = 'The replay service is unavailable. You can still review your game here.';
      } else if (initialGameStateRef.current?.id !== gameId) {
        unavailable = 'The starting position is missing, so this game cannot be shared for review.';
      }
      setTrainingSubmissionState({
        isAvailable: request.pending || !unavailable,
        isSubmitting: request.pending,
        wasSubmitted: !!request.receipt,
        error: unavailable ? null : request.error,
        availabilityNote: request.receipt ?? unavailable,
      });
    };
    reflect();
    request.listeners.add(reflect);
    return () => {
      request.listeners.delete(reflect);
    };
  }, [sandboxVictoryResult, sandboxEngine, sandboxGameState, initialGameStateRef]);

  // Share the completed game for replay review
  const handleSubmitForTraining = useCallback(async () => {
    if (!sandboxEngine || !sandboxGameState || !sandboxVictoryResult) return;
    if (hasJoinedEdges(sandboxGameState.rulesOptions)) return;
    const request = reviewRequests.get(sandboxEngine);
    const initialState = initialGameStateRef.current;
    if (
      !request ||
      request.gameId !== sandboxGameState.id ||
      !request.listeners.size ||
      request.pending ||
      request.receipt ||
      !initialState ||
      initialState.id !== request.gameId ||
      !getReplayService().isConfigured()
    )
      return;

    const players = sandboxGameState.players;
    const humanPlayer = players.find((p) => p.type === 'human');
    const aiPlayer = players.find((p) => p.type === 'ai');

    if (
      !humanPlayer ||
      !aiPlayer ||
      sandboxVictoryResult.winner !== humanPlayer.playerNumber ||
      !sandboxGameState.moveHistory.length
    )
      return;

    request.pending = true;
    request.error = null;
    request.listeners.forEach((reflect) => reflect());

    try {
      const replayService = getReplayService();

      const local = aiPlayer.aiProfile?.mode === 'local_heuristic';
      const latest = getSandboxAiDiagnostics()[aiPlayer.playerNumber];
      const aiDiagnostics =
        !local && latest?.gameId === sandboxGameState.id && latest.source === 'service'
          ? latest
          : undefined;
      const opponentType = local
        ? 'local_heuristic'
        : (aiDiagnostics?.aiType ?? aiPlayer.aiProfile?.aiType);

      const result = await replayService.storeGame({
        gameId: sandboxGameState.id,
        initialState,
        finalState: sandboxGameState,
        moves: sandboxGameState.moveHistory as unknown as Record<string, unknown>[],
        metadata: {
          source: 'human_vs_ai',
          submissionIntent: 'replay_review',
          boardType: sandboxGameState.boardType,
          numPlayers: players.length,
          playerTypes: players.map((p) => p.type),
          players: players.map(sandboxReplayPlayer),
          winnerPlayerNumber: sandboxVictoryResult.winner ?? humanPlayer.playerNumber,
          humanPlayerNumber: humanPlayer.playerNumber,
          humanWon: true,
          opponent_type: opponentType ?? 'unknown',
          opponent_model_id: aiDiagnostics?.nnModelId ?? aiDiagnostics?.nnCheckpoint ?? null,
          engine_mode: opponentType ?? 'human_vs_ai',
          aiDiagnostics,
        },
      });

      if (result.success) {
        const note =
          result.parityStatus === 'non_canonical_history'
            ? 'Saved for review. The replay service could not reproduce this game. It stays out of AI training.'
            : result.deduplicated
              ? 'The replay service already had this game. No new copy was submitted.'
              : 'Game saved for replay review. It stays out of AI training.';
        request.receipt = note;
        if (request.listeners.size) toast.success(note);
      } else {
        request.error = result.message || 'Submission failed';
      }
    } catch (error) {
      request.error = error instanceof Error ? error.message : 'Unknown error';
    } finally {
      request.pending = false;
      request.listeners.forEach((reflect) => reflect());
    }
  }, [initialGameStateRef, sandboxEngine, sandboxGameState, sandboxVictoryResult]);

  // Get historical state when viewing history (for fixture/scenario playback)
  const historyState: GameState | null =
    isViewingHistory && sandboxEngine ? sandboxEngine.getStateAtMoveIndex(historyViewIndex) : null;

  // If history playback is enabled but the engine reports no snapshot for
  // the requested index (e.g. for imported self-play snapshots), mark
  // hasHistorySnapshots=false so the UI can disable the slider with a hint
  // instead of appearing to scrub while showing a static board.
  useEffect(() => {
    if (!isViewingHistory || !sandboxEngine) {
      return;
    }
    const stateAtIndex = sandboxEngine.getStateAtMoveIndex(historyViewIndex);
    if (!stateAtIndex && sandboxEngine.getGameState().moveHistory.length > 0) {
      setHasHistorySnapshots(false);
    }
  }, [isViewingHistory, historyViewIndex, sandboxEngine]);

  // When in replay mode, show the replay state instead of the sandbox state
  // When viewing history (for fixtures), show the historical state
  const reviewPosition =
    (isInReplayMode && replayState) || (isViewingHistory && historyState) || null;
  const displayGameState = reviewPosition ?? playback.shown;
  const sandboxBoardState: BoardState | null = displayGameState?.board ?? null;

  const boardTypeValue = sandboxBoardState?.type ?? config.boardType;
  const boardChoice = BOARD_CHOICES.find(({ value }) => value === boardTypeValue);
  const boardDisplayLabel = boardChoice?.name ?? boardTypeValue;

  // RR-FIX-2026-01-12: Memoized valid moves to avoid redundant expensive calls.
  // Previously, getValidMoves() was called 11+ times per render cycle, each taking
  // 500ms-2000ms on large boards. This single memoized call provides the base for
  // all move-type filtering throughout the component.
  const allValidMoves = React.useMemo(() => {
    if (!sandboxEngine || !sandboxGameState || sandboxGameState.gameStatus !== 'active') {
      return [];
    }
    return sandboxEngine.getValidMoves(sandboxGameState.currentPlayer);
  }, [
    sandboxEngine,
    _sandboxStateVersion,
    sandboxGameState?.currentPlayer,
    sandboxGameState?.currentPhase,
    sandboxGameState?.gameStatus,
  ]);

  // Derived memoized move lists - filter once, use everywhere
  const chainContinueMoves = React.useMemo(
    () => allValidMoves.filter((m) => m.type === 'continue_capture_segment'),
    [allValidMoves]
  );
  const captureMoves = React.useMemo(
    () => allValidMoves.filter((m) => m.type === 'overtaking_capture'),
    [allValidMoves]
  );
  const skipCaptureMoves = React.useMemo(
    () => allValidMoves.filter((m) => m.type === 'skip_capture'),
    [allValidMoves]
  );
  const skipRecoveryMoves = React.useMemo(
    () => allValidMoves.filter((m) => m.type === 'skip_recovery'),
    [allValidMoves]
  );
  const eliminationMoves = React.useMemo(
    () => allValidMoves.filter((m) => m.type === 'eliminate_rings_from_stack'),
    [allValidMoves]
  );
  const territoryOptionMoves = React.useMemo(
    () => allValidMoves.filter((m) => m.type === 'choose_territory_option'),
    [allValidMoves]
  );

  // Extract chain capture path for visualization during chain_capture phase.
  const chainCapturePath = React.useMemo(
    () => (sandboxGameState ? chainPathOf(sandboxGameState) : undefined),
    [sandboxGameState]
  );

  const sandboxPlayersList =
    sandboxGameState?.players ??
    Array.from({ length: config.numPlayers }, (_, idx) => ({
      playerNumber: idx + 1,
      username: `Player ${idx + 1}`,
      type: config.playerTypes[idx] ?? 'human',
      ringsInHand: 0,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));

  const sandboxCurrentPlayerNumber = sandboxGameState?.currentPlayer ?? 1;
  const sandboxCurrentPlayer =
    sandboxPlayersList.find((p) => p.playerNumber === sandboxCurrentPlayerNumber) ??
    sandboxPlayersList[0];

  useEffect(() => {
    if (!sandboxGameState) {
      lastSandboxPhaseRef.current = null;
      return;
    }

    const previousPhase = lastSandboxPhaseRef.current;
    const nextPhase = sandboxGameState.currentPhase;

    if (previousPhase !== nextPhase) {
      // RR-FIX-2026-01-11: Clear movement selection/targets when entering decision phases.
      // Otherwise, leftover movement highlights from previous phase appear during
      // line_processing/territory_processing, confusing the user.
      const isDecisionPhase =
        nextPhase === 'line_processing' || nextPhase === 'territory_processing';
      if (isDecisionPhase) {
        setSelected(undefined);
        setValidTargets([]);

        // RR-FIX-2026-01-11: Compute and display elimination targets for decision phases.
        // After clearing old movement highlights, check if there are elimination moves
        // available and highlight their target positions so the player knows where to click.
        // RR-FIX-2026-01-12: Use memoized eliminationMoves instead of calling getValidMoves.
        if (eliminationMoves.length > 0) {
          const eliminationTargets = eliminationMoves
            .map((m) => m.to)
            .filter((pos): pos is Position => pos !== undefined);

          if (eliminationTargets.length > 0) {
            setValidTargets(eliminationTargets);
          }
        }
      }

      lastSandboxPhaseRef.current = nextPhase;
    }
  }, [sandboxGameState, sandboxEngine, setSelected, setValidTargets, eliminationMoves]);

  // Initialize chain capture valid targets when loading a game directly into chain_capture phase.
  // The normal interaction handlers only set valid targets when transitioning INTO chain_capture
  // via a move, but when loading a fixture/scenario that starts in chain_capture, targets need
  // to be initialized explicitly.
  // RR-FIX-2026-01-12: Use ref tracking instead of validTargets.length to prevent effect cascade.
  useEffect(() => {
    if (
      !sandboxEngine ||
      !sandboxGameState ||
      sandboxGameState.gameStatus !== 'active' ||
      sandboxGameState.currentPhase !== 'chain_capture'
    ) {
      // Reset ref when not in chain_capture phase
      lastChainCaptureInitRef.current = null;
      return;
    }

    // Only initialize if validTargets is empty (user hasn't selected anything yet)
    if (validTargets.length > 0) {
      return;
    }

    const ctx = sandboxEngine.getChainCaptureContextForCurrentPlayer();
    if (!ctx || ctx.landings.length === 0) {
      return;
    }

    // Create a unique key for this chain capture context to prevent re-initialization
    const ctxKey = `${ctx.from.x}-${ctx.from.y}-${ctx.landings.length}-${sandboxGameState.moveHistory.length}`;
    const previous = lastChainCaptureInitRef.current;
    if (previous?.engine === sandboxEngine && previous.key === ctxKey) {
      return; // Already initialized for this context
    }

    lastChainCaptureInitRef.current = { engine: sandboxEngine, key: ctxKey };
    setSelected(ctx.from);
    setValidTargets(ctx.landings);
  }, [sandboxEngine, sandboxGameState, setSelected, setValidTargets, validTargets.length]);

  // RR-FIX-2026-01-11: Derive ring_elimination choice from game state when needed.
  // This handles the case where a game state is loaded (fixture, replay, etc.) and the
  // UI needs to show elimination highlights without the engine having actively called
  // requestChoice(). When:
  // 1. We're in territory_processing phase
  // 2. The last move was choose_territory_option (mandatory elimination pending)
  // 3. No sandboxPendingChoice is currently set
  // Then we derive and set a RingEliminationChoice to trigger the visual highlights.
  useEffect(() => {
    // Answering a payment clears its prompt just before the engine applies it,
    // so this effect can ask again for a payment that is already being made.
    // Nobody waits for a derived choice, so drop it once the payment is done.
    const history = sandboxGameState?.moveHistory ?? [];
    if (
      sandboxPendingChoice?.id.startsWith(DERIVED_PAYMENT_ID) &&
      history[history.length - 1]?.type !== 'choose_territory_option'
    ) {
      setSandboxPendingChoice(null);
      return;
    }

    // Only derive if we don't already have a pending choice
    if (sandboxPendingChoice) {
      return;
    }

    if (
      !sandboxGameState ||
      sandboxGameState.gameStatus !== 'active' ||
      sandboxGameState.currentPhase !== 'territory_processing'
    ) {
      return;
    }

    // Check if the last move was choose_territory_option (indicating pending elimination)
    const moveHistory = sandboxGameState.moveHistory;
    if (moveHistory.length === 0) {
      return;
    }

    const lastMove = moveHistory[moveHistory.length - 1];
    if (lastMove.type !== 'choose_territory_option') {
      return;
    }

    // Verify the last move was by the current player
    if (lastMove.player !== sandboxGameState.currentPlayer) {
      return;
    }

    // Derive elimination moves from the game state
    const currentPlayer = sandboxGameState.currentPlayer;
    const eliminationMoves = enumerateTerritoryEliminationMoves(sandboxGameState, currentPlayer);

    if (eliminationMoves.length === 0) {
      return;
    }

    // Determine elimination context (territory vs recovery)
    const territoryEliminationContext = didCurrentTurnIncludeRecoverySlide(
      sandboxGameState,
      currentPlayer
    )
      ? 'recovery'
      : 'territory';

    // Build descriptive prompt from the processed region
    const regionSpaces = lastMove.disconnectedRegions?.[0]?.spaces ?? [];
    const spacesList = regionSpaces
      .slice(0, 4)
      .map((p) => `(${p.x},${p.y})`)
      .join(', ');
    const truncated = regionSpaces.length > 4 ? ` +${regionSpaces.length - 4} more` : '';
    const territoryPrompt =
      territoryEliminationContext === 'recovery'
        ? `Territory claimed at ${spacesList}${truncated}. You must extract ONE buried ring from a stack outside the region.`
        : `Territory claimed at ${spacesList}${truncated}. You must eliminate your ENTIRE CAP from an eligible stack outside the region.`;

    // Build the RingEliminationChoice
    const choice: RingEliminationChoice = {
      id: `${DERIVED_PAYMENT_ID}${Date.now()}`,
      gameId: sandboxGameState.id,
      playerNumber: currentPlayer,
      type: 'ring_elimination',
      eliminationContext: territoryEliminationContext,
      prompt: territoryPrompt,
      options: eliminationMoves.map((opt: Move) => {
        const pos = opt.to as Position;
        const key = positionToString(pos);
        const stack = sandboxGameState.board.stacks.get(key);

        const capHeight =
          (opt.eliminationFromStack && opt.eliminationFromStack.capHeight) ||
          (stack ? stack.capHeight : 1);
        const totalHeight =
          (opt.eliminationFromStack && opt.eliminationFromStack.totalHeight) ||
          (stack ? stack.stackHeight : capHeight || 1);

        const ringsToEliminate =
          typeof opt.eliminatedRings?.[0]?.count === 'number'
            ? opt.eliminatedRings[0].count
            : capHeight;

        return {
          stackPosition: pos,
          capHeight,
          totalHeight,
          ringsToEliminate,
          moveId: opt.id || key,
        };
      }),
    };

    setSandboxPendingChoice(choice);
  }, [sandboxGameState, sandboxPendingChoice, setSandboxPendingChoice]);

  // RR-FIX-2026-01-11: Initialize targets when in decision phases.
  // This handles:
  // 1. Loading a fixture directly into an elimination state
  // 2. When a player makes a territory_option choice (staying in territory_processing)
  //    that triggers elimination moves
  // 3. When there are choose_territory_option moves - highlight the claimable territory spaces
  // 4. RR-FIX-2026-01-11: When a ring_elimination pending choice is set, override
  //    any stale targets (e.g., leftover territory claim targets) with elimination targets
  // RR-FIX-2026-01-12: Use memoized moves instead of calling getValidMoves() in effect.
  useEffect(() => {
    if (
      !sandboxGameState ||
      sandboxGameState.gameStatus !== 'active' ||
      (sandboxGameState.currentPhase !== 'territory_processing' &&
        sandboxGameState.currentPhase !== 'line_processing')
    ) {
      return;
    }

    // RR-FIX-2026-01-11: When a ring_elimination pending choice is active,
    // force update targets from the choice options. This handles the case where
    // territory claim targets are set, then the player claims a territory, and
    // a ring_elimination choice is returned but the old targets remain.
    // RR-FIX-2026-01-12: Only process each pending choice once to prevent infinite re-render.
    if (sandboxPendingChoice?.type === 'ring_elimination') {
      // Skip if we've already processed this pending choice
      if (lastProcessedPendingChoiceIdRef.current === sandboxPendingChoice.id) {
        return;
      }

      const eliminationTargets: Position[] = sandboxPendingChoice.options
        .map((opt) => opt.stackPosition)
        .filter((pos: Position | undefined): pos is Position => pos !== undefined);

      if (eliminationTargets.length > 0) {
        lastProcessedPendingChoiceIdRef.current = sandboxPendingChoice.id;
        setValidTargets(eliminationTargets);
        return;
      }
    } else if (sandboxPendingChoice?.type === 'region_order') {
      // RR-FIX-2026-01-18: When a region_order pending choice is active,
      // force update targets from the choice options. This handles the case where
      // a player has multiple territories to process - after processing the first one,
      // a new region_order choice is returned but the old targets remain.
      // Skip if we've already processed this pending choice
      if (lastProcessedPendingChoiceIdRef.current === sandboxPendingChoice.id) {
        return;
      }

      const territorySpaces: Position[] = [];

      for (const opt of sandboxPendingChoice.options) {
        // Each option has a representativePosition and optionally spaces array
        const spaces = opt.spaces as Position[] | undefined;
        if (spaces && spaces.length > 0) {
          territorySpaces.push(...spaces);
        } else if (opt.representativePosition) {
          // Fallback to representative position if spaces not available
          territorySpaces.push(opt.representativePosition);
        }
      }

      if (territorySpaces.length > 0) {
        lastProcessedPendingChoiceIdRef.current = sandboxPendingChoice.id;
        setValidTargets(territorySpaces);
        return;
      }
    } else {
      // Reset ref when there's no ring_elimination or region_order choice active
      lastProcessedPendingChoiceIdRef.current = null;
    }

    // Only proceed with automatic target initialization if validTargets is empty
    if (validTargets.length > 0) {
      return;
    }

    // Check for elimination moves first (using memoized eliminationMoves)
    if (eliminationMoves.length > 0) {
      const eliminationTargets = eliminationMoves
        .map((m) => m.to)
        .filter((pos): pos is Position => pos !== undefined);

      if (eliminationTargets.length > 0) {
        setValidTargets(eliminationTargets);
        return;
      }
    }

    // Check for choose_territory_option moves - highlight claimable territory spaces (using memoized)
    if (territoryOptionMoves.length > 0) {
      // A saved board may not have a territory cache. Highlight exactly the
      // regions offered by the engine, as the board click handler does.
      const claimableSpaces = territoryOptionMoves.flatMap(
        (move) => move.disconnectedRegions?.[0]?.spaces ?? []
      );

      if (claimableSpaces.length > 0) {
        setValidTargets(claimableSpaces);
      }
    }
  }, [
    sandboxGameState,
    sandboxPendingChoice,
    validTargets.length,
    setValidTargets,
    eliminationMoves,
    territoryOptionMoves,
  ]);

  // AI tracking effects (thinking state, auto-trigger) are now managed by useSandboxAITracking hook

  // Clock state and effects are now managed by useSandboxClock hook
  // (initialization, turn change handling, and decrement interval)

  // Before a player picks anything, show where a ring may go, as online games do.
  const isPersonsTurn = sandboxCurrentPlayer?.type === 'human';
  const placementTargets = React.useMemo(
    () =>
      isPersonsTurn && displayGameState === sandboxGameState
        ? allValidMoves.filter((move) => move.type === 'place_ring').map((move) => move.to)
        : [],
    [allValidMoves, displayGameState, isPersonsTurn, sandboxGameState]
  );

  // Derive board VM + HUD-like summaries
  // Until something is picked, marks left over from an area or a payment say nothing
  // about this move, so only the places for a new ring count.
  const nothingPicked =
    !selected &&
    !sandboxPendingChoice &&
    (sandboxGameState?.currentPhase === 'ring_placement' ||
      sandboxGameState?.currentPhase === 'movement');
  // A restored forced choice has no prompt to highlight its stacks.
  const forcedTargets =
    isPersonsTurn &&
    displayGameState === sandboxGameState &&
    sandboxGameState?.currentPhase === 'forced_elimination' &&
    !sandboxPendingChoice &&
    !sandboxCaptureChoice
      ? allValidMoves.filter((move) => move.type === 'forced_elimination').map((move) => move.to)
      : undefined;
  const primaryValidTargets =
    forcedTargets ??
    (sandboxCaptureTargets.length > 0
      ? sandboxCaptureTargets
      : validTargets.length > 0 && !nothingPicked
        ? validTargets
        : placementTargets);

  const displayedValidTargets = overlays.showValidTargets ? primaryValidTargets : [];

  // Derive decision-phase highlights from the current sandbox GameState and
  // whichever PlayerChoice is currently active. Capture-direction choices
  // take precedence over generic pending choices so that landing/target
  // geometry is always visible while the capture UI is open.
  const activePendingChoice: PlayerChoice | null = sandboxCaptureChoice ?? sandboxPendingChoice;

  const stackDrag =
    isPersonsTurn &&
    sandboxGameState?.gameStatus === 'active' &&
    canPickStacks(sandboxGameState.currentPhase) &&
    !activePendingChoice &&
    !sandboxRingPlacementCountPrompt &&
    sandboxRecoveryChoices.length === 0 &&
    !sandboxTerritoryRegionPrompt
      ? {
          player: sandboxGameState.currentPlayer,
          targets: selected ? validTargets : [],
          onMiss: handleSandboxMissedDrop,
        }
      : undefined;

  const lastStack = useLastStackWarning({
    state: sandboxGameState,
    canAct: isPersonsTurn,
    pendingChoice: activePendingChoice,
    from: selected ?? captureMoves[0]?.from,
    landings: selected ? validTargets : sandboxCaptureTargets,
    validMoves: allValidMoves,
    canChangeRings: (sandboxEngine?.getPlacementChoice?.()?.counts.length ?? 0) > 1,
    play: handleSandboxCellClick,
  });

  // Escape puts a picked stack back, except once a ring is down and has to move.
  const canUnpick =
    !!selected &&
    isPersonsTurn &&
    !activePendingChoice &&
    (sandboxGameState?.currentPhase === 'ring_placement' ||
      sandboxGameState?.currentPhase === 'movement') &&
    sandboxGameState.moveHistory[sandboxGameState.moveHistory.length - 1]?.type !== 'place_ring';

  // For sandbox hosts, surface a simple decision countdown when the underlying
  // PlayerChoice exposes a timeoutMs. This keeps HUD time-pressure semantics
  // aligned with backend games without requiring server-side timeout warnings.
  const sandboxDecisionTimeRemainingMs = React.useMemo(() => {
    if (!activePendingChoice) return null;
    const rawTimeout = activePendingChoice.timeoutMs;
    if (typeof rawTimeout !== 'number' || Number.isNaN(rawTimeout)) {
      return null;
    }
    return rawTimeout >= 0 ? rawTimeout : 0;
  }, [activePendingChoice]);

  const baseDecisionHighlights =
    sandboxGameState && activePendingChoice
      ? deriveBoardDecisionHighlights(sandboxGameState, activePendingChoice)
      : undefined;

  // Merge transient line highlights into the decision highlight model so
  // recently-collapsed lines receive a brief visual cue even when no
  // explicit line-order/reward choice is surfaced.
  let decisionHighlights = baseDecisionHighlights;
  if (recentLineHighlights.length > 0) {
    const recentKeys = new Set(recentLineHighlights.map((pos) => positionToString(pos)));
    const existing = baseDecisionHighlights?.highlights ?? [];

    const extraHighlights = Array.from(recentKeys)
      .filter((key) => !existing.some((h) => h.positionKey === key))
      .map((key) => ({
        positionKey: key,
        intensity: 'primary' as const,
      }));

    if (extraHighlights.length > 0) {
      decisionHighlights = {
        choiceKind: baseDecisionHighlights?.choiceKind ?? 'line_order',
        highlights: [...existing, ...extraHighlights],
      };
    }
  }

  // Optional-capture visibility: when the sandbox is in capture phase with no
  // explicit PlayerChoice but canonical overtaking_capture moves exist from the
  // current player's stacks, surface stronger capture-direction highlights so
  // both landing cells and overtaken stacks pulse clearly.
  if (
    !decisionHighlights &&
    sandboxGameState &&
    sandboxGameState.gameStatus === 'active' &&
    sandboxGameState.currentPhase === 'capture'
  ) {
    // RR-FIX-2026-01-12: Use memoized captureMoves instead of calling getValidMoves
    if (captureMoves.length > 0) {
      type CaptureHighlight = { positionKey: string; intensity: 'primary' | 'secondary' };
      const highlights: CaptureHighlight[] = [];
      const seenPrimary = new Set<string>();
      const seenAny = new Set<string>();

      for (const move of captureMoves) {
        const target = move.captureTarget as Position | undefined;
        const landing = move.to as Position | undefined;

        if (landing) {
          const key = positionToString(landing);
          if (!seenPrimary.has(key)) {
            seenPrimary.add(key);
            seenAny.add(key);
            highlights.push({ positionKey: key, intensity: 'primary' });
          }
        }

        if (target) {
          const key = positionToString(target);
          if (!seenAny.has(key)) {
            seenAny.add(key);
            highlights.push({ positionKey: key, intensity: 'secondary' });
          }
        }
      }

      if (highlights.length > 0) {
        decisionHighlights = {
          choiceKind: 'capture_direction',
          highlights,
        };
      }
    }
  }

  // Chain-capture visibility: when the sandbox is in chain_capture phase,
  // surface similar capture-direction highlights so landing cells and
  // overtaken stacks are visible.
  // RR-FIX-2026-01-12: Use memoized chainContinueMoves instead of calling getValidMoves
  if (
    !decisionHighlights &&
    sandboxGameState &&
    sandboxGameState.gameStatus === 'active' &&
    sandboxGameState.currentPhase === 'chain_capture'
  ) {
    if (chainContinueMoves.length > 0) {
      type CaptureHighlight = { positionKey: string; intensity: 'primary' | 'secondary' };
      const highlights: CaptureHighlight[] = [];
      const seenPrimary = new Set<string>();
      const seenAny = new Set<string>();

      for (const move of chainContinueMoves) {
        const target = move.captureTarget as Position | undefined;
        const landing = move.to as Position | undefined;

        if (landing) {
          const key = positionToString(landing);
          if (!seenPrimary.has(key)) {
            seenPrimary.add(key);
            seenAny.add(key);
            highlights.push({ positionKey: key, intensity: 'primary' });
          }
        }

        if (target) {
          const key = positionToString(target);
          if (!seenAny.has(key)) {
            seenAny.add(key);
            highlights.push({ positionKey: key, intensity: 'secondary' });
          }
        }
      }

      if (highlights.length > 0) {
        decisionHighlights = {
          choiceKind: 'capture_direction',
          highlights,
        };
      }
    }
  }

  // What a player can do belongs to the real position, so it waits for the board.
  // The choices of a computer are not for anyone here to make.
  const boardMarks =
    playback.playing || !isPersonsTurn
      ? { selected: undefined, targets: [], highlights: undefined }
      : { selected, targets: displayedValidTargets, highlights: decisionHighlights };
  const sandboxBoardViewModel = sandboxBoardState
    ? toBoardViewModel(sandboxBoardState, {
        selectedPosition: boardMarks.selected,
        validTargets: boardMarks.targets,
        decisionHighlights: boardMarks.highlights,
        colorVisionMode,
      })
    : null;

  const sandboxVictoryViewModel = sandboxVictoryResult
    ? toVictoryViewModel(
        sandboxVictoryResult,
        sandboxGameState?.players ?? [],
        sandboxGameState ?? undefined,
        {
          currentUserId: user?.id,
          you: humanSeat,
          colorVisionMode,
        }
      )
    : null;

  // Create unified HUD view model using toHUDViewModel (matches backend host pattern)
  const sandboxLpsTracking = sandboxEngine?.getLpsTrackingState();
  let sandboxHudVM = sandboxGameState
    ? toHUDViewModel(sandboxGameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        currentUserId: user?.id,
        colorVisionMode,
        pendingChoice: activePendingChoice,
        choiceDeadline: null,
        choiceTimeRemainingMs: sandboxDecisionTimeRemainingMs,
        victoryState: sandboxVictoryResult,
        gameEndExplanation: sandboxGameEndExplanation,
        lpsTracking: sandboxLpsTracking,
      })
    : null;

  // This page keeps its own clocks. Positions carry a time of their own, which
  // means nothing in an untimed game or when looking back at an earlier move.
  if (sandboxHudVM) {
    const timed = sandboxClockEnabled && !isInReplayMode && !isViewingHistory;
    sandboxHudVM = {
      ...sandboxHudVM,
      players: sandboxHudVM.players.map(({ timeRemaining: _stored, ...player }) =>
        timed
          ? {
              ...player,
              timeRemaining:
                sandboxPlayerTimes[player.playerNumber] ?? sandboxTimeControl.initialTimeMs,
            }
          : player
      ),
    };
  }
  if (sandboxHudVM) {
    sandboxHudVM = { ...sandboxHudVM, players: namePlayers(sandboxHudVM.players, humanSeat) };
    if (playback.playing) sandboxHudVM = withShownTotals(sandboxHudVM, playback.shown);
    if (shownComputer && isPersonsTurn) {
      sandboxHudVM = {
        ...sandboxHudVM,
        players: sandboxHudVM.players.map((player) => ({
          ...player,
          isCurrentPlayer: player.playerNumber === shownComputer.playerNumber,
          clockRunning: false,
        })),
      };
    }
  }

  // The live decision handlers still belong to the sandbox. Mirror the
  // board snapshot in the panels without borrowing its viewer or clocks.
  let tableHud = sandboxHudVM;
  let nearSeat = humanSeat;
  if (reviewPosition) {
    const snapshot = toHUDViewModel(reviewPosition, {
      connectionStatus: 'connected',
      lastHeartbeatAt: null,
      isSpectator: true,
      colorVisionMode,
    });
    const humans = reviewPosition.players.filter((p) => p.type === 'human');
    nearSeat = !isInReplayMode && humans.length === 1 ? humans[0].playerNumber : undefined;
    tableHud = {
      ...snapshot,
      players: namePlayers(snapshot.players, nearSeat).map(({ timeRemaining: _time, ...p }) => p),
    };
  }

  // A restored decision has no pending request to answer. Offer a decline
  // only if the engine actually lists a skip, never during a required payment.
  const restoredTerritorySkip =
    !activePendingChoice &&
    displayGameState === sandboxGameState &&
    sandboxGameState?.currentPhase === 'territory_processing'
      ? allValidMoves.find((move) => move.type === 'skip_territory_processing')
      : undefined;
  const declining = useRef<ClientSandboxEngine | null>(null);
  React.useLayoutEffect(
    () => () => {
      declining.current = null;
    },
    [sandboxEngine]
  );
  const canSkipTerritoryProcessing =
    !!restoredTerritorySkip ||
    (!!sandboxHudVM?.decisionPhase?.canSkip && sandboxPendingChoice?.type === 'region_order');

  const sandboxSquareRankFromBottom = boardTypeValue === 'square8' || boardTypeValue === 'square19';
  const sandboxEventLogViewModel = toEventLogViewModel(
    sandboxGameState?.history ?? [],
    [],
    sandboxVictoryResult,
    { maxEntries: 40, boardType: boardTypeValue, squareRankFromBottom: sandboxSquareRankFromBottom }
  );

  // The optional step the player at the board may turn down right now. Never
  // offered during the computer's turn or while looking back at earlier moves.
  const humanToAct =
    sandboxCurrentPlayer?.type === 'human' &&
    sandboxGameState?.gameStatus === 'active' &&
    !isInReplayMode &&
    !isViewingHistory;
  // A save restores the line and its legal moves, but no caller is waiting for
  // an answer. Keep live prompts in charge and offer each legal segment by name.
  const lineMoves =
    humanToAct &&
    !activePendingChoice &&
    displayGameState === sandboxGameState &&
    sandboxGameState?.currentPhase === 'line_processing'
      ? allValidMoves.filter((m) => m.type === 'process_line' || m.type === 'choose_line_option')
      : [];
  const hasLineStack =
    lineMoves.length > 0 &&
    sandboxGameState &&
    Array.from(sandboxGameState.board.stacks.values()).some(
      (s) => s.controllingPlayer === sandboxGameState.currentPlayer && s.stackHeight > 0
    );
  const lineOwner = useRef<ClientSandboxEngine | null>(null);
  const takingLine = useRef<ClientSandboxEngine | null>(null);
  React.useLayoutEffect(() => {
    lineOwner.current = sandboxEngine;
    return () => {
      lineOwner.current = null;
    };
  }, [sandboxEngine]);
  const takeLine = async (move: Move) => {
    if (
      !sandboxEngine ||
      lineOwner.current !== sandboxEngine ||
      takingLine.current === sandboxEngine ||
      sandboxChoiceResolverRef.current
    )
      return;
    const current = sandboxEngine.getGameState();
    if (
      current.currentPhase !== 'line_processing' ||
      current.gameStatus !== 'active' ||
      current.currentPlayer !== move.player ||
      current.moveHistory.length !== sandboxGameState?.moveHistory.length
    )
      return;
    takingLine.current = sandboxEngine;
    try {
      await sandboxEngine.applyCanonicalMove(move);
      if (lineOwner.current !== sandboxEngine) return;
      clearSandboxSelection();
      setSandboxStateVersion((v) => v + 1);
      maybeRunSandboxAiIfNeeded();
    } catch {
      if (lineOwner.current === sandboxEngine) toast.error('Could not take that line.');
    } finally {
      if (takingLine.current === sandboxEngine) takingLine.current = null;
    }
  };

  const optionalStep: OptionalStep | null = !humanToAct
    ? null
    : sandboxGameState.currentPhase === 'capture' && skipCaptureMoves.length > 0
      ? 'capture'
      : sandboxGameState.currentPhase === 'movement' && skipRecoveryMoves.length > 0
        ? 'recovery'
        : canSkipTerritoryProcessing
          ? 'territory'
          : null;

  const declineTerritory = () => {
    if (!sandboxPendingChoice || sandboxPendingChoice.type !== 'region_order') return;
    const currentChoice = sandboxPendingChoice;
    const options = (currentChoice.options ?? []) as Array<{
      regionId: string;
      size: number;
      representativePosition: Position;
      moveId: string;
    }>;
    const skipOption =
      options.find((opt) => opt.regionId === 'skip' || opt.size <= 0) ?? options[0];
    const resolver = sandboxChoiceResolverRef.current;
    if (resolver) {
      resolver({
        choiceId: currentChoice.id,
        playerNumber: currentChoice.playerNumber,
        choiceType: currentChoice.type,
        selectedOption: skipOption,
      } as PlayerChoiceResponseFor<PlayerChoice>);
      sandboxChoiceResolverRef.current = null;
    }
    setSandboxPendingChoice(null);
    setSandboxStateVersion((v) => v + 1);
    maybeRunSandboxAiIfNeeded();
    scheduleFollowUp(currentChoice);
  };

  const declineOptionalStep = async () => {
    if (optionalStep === 'territory' && !restoredTerritorySkip) {
      declineTerritory();
      return;
    }
    const skipMove =
      optionalStep === 'capture'
        ? skipCaptureMoves[0]
        : optionalStep === 'recovery'
          ? skipRecoveryMoves[0]
          : restoredTerritorySkip;
    if (!sandboxEngine || !skipMove || declining.current === sandboxEngine) return;
    if (restoredTerritorySkip && sandboxChoiceResolverRef.current) return;
    declining.current = sandboxEngine;
    try {
      await sandboxEngine.applyCanonicalMove(skipMove as Move);
      if (declining.current !== sandboxEngine) return;
      setSandboxStateVersion((v) => v + 1);
      clearSandboxSelection();
      maybeRunSandboxAiIfNeeded();
    } finally {
      if (declining.current === sandboxEngine) declining.current = null;
    }
  };

  const canSwapColours =
    humanToAct &&
    sandboxGameState.players.length === 2 &&
    sandboxGameState.rulesOptions?.swapRuleEnabled === true &&
    !!sandboxEngine?.canCurrentPlayerSwapSides();

  const swapColours = () => {
    if (!sandboxEngine) return;
    sandboxEngine.applySwapSidesForCurrentPlayer();
    setSelected(undefined);
    setValidTargets([]);
    setSandboxPendingChoice(null);
    setSandboxStateVersion((v) => v + 1);
  };

  const answerLineReward = (optionId: string) => {
    if (!sandboxPendingChoice) return;
    const resolver = sandboxChoiceResolverRef.current;
    if (resolver) {
      // With segments, the id names a move that maps to one of the two rules options.
      resolver({
        choiceId: sandboxPendingChoice.id,
        playerNumber: sandboxPendingChoice.playerNumber,
        choiceType: sandboxPendingChoice.type,
        selectedOption: optionId,
      } as PlayerChoiceResponseFor<PlayerChoice>);
      sandboxChoiceResolverRef.current = null;
    }
    setSandboxPendingChoice(null);
    setSandboxStateVersion((v) => v + 1);
    scheduleFollowUp(sandboxPendingChoice);
  };

  const placementOwner = useRef<ClientSandboxEngine | null>(null);
  React.useLayoutEffect(() => {
    placementOwner.current = sandboxEngine;
    return () => {
      placementOwner.current = null;
    };
  }, [sandboxEngine]);

  const changePlacementCount = async (count: number) => {
    if (!sandboxEngine || !selected) return;
    if (!(await sandboxEngine.changePlacementCount(count))) return;
    // Undo can replace the engine, or play can advance while the edit resolves.
    if (placementOwner.current !== sandboxEngine || !sandboxEngine.canAdjustPlacement(selected))
      return;
    setValidTargets(sandboxEngine.getValidLandingPositionsForCurrentPlayer(selected));
    setSandboxStateVersion((v) => v + 1);
  };

  const practice = !isInReplayMode && lastLoadedScenario?.onboarding ? lastLoadedScenario : null;
  const help = useTurnHelp(
    sandboxHudVM,
    {
      boardType: boardTypeValue,
      numPlayers: sandboxPlayersList.length,
      rulesConcept: practice?.rulesConcept,
      scenarioId: practice?.id,
    },
    true
  );

  const thinkingAi =
    sandboxGameState?.gameStatus === 'active'
      ? sandboxGameState.players.find(
          (p) =>
            p.playerNumber === sandboxGameState.currentPlayer &&
            p.type === 'ai' &&
            p.aiProfile?.mode !== 'local_heuristic'
        )
      : undefined;

  const nameOf = (player: number) =>
    sandboxHudVM?.players.find((p) => p.playerNumber === player)?.username ?? `Player ${player}`;

  const renderGuide = () => {
    if (!sandboxGameState) return null;
    const phase = sandboxGameState.currentPhase;

    if (isInReplayMode || isViewingHistory) {
      // The current human can still run out of time on the live board.
      const seat = sandboxGameState.currentPlayer;
      const running =
        sandboxClockEnabled &&
        sandboxGameState.gameStatus === 'active' &&
        !sandboxVictoryResult &&
        !shownComputer &&
        isPersonsTurn &&
        (sandboxPlayerTimes[seat] ?? 0) > 0;
      const description = isInReplayMode
        ? 'Use the playback controls to step through the game.'
        : `This is the board after move ${historyViewIndex} of ${sandboxGameState.moveHistory.length}.`;
      const reminder =
        seat === humanSeat
          ? 'Your live game clock is running.'
          : `The live game clock is running for ${nameOf(seat)}.`;
      return (
        <TurnGuidePanel
          phase={phase}
          guide={{
            title: isInReplayMode ? 'Watching a replay' : 'Looking back',
            text: running ? `${description} ${reminder}` : description,
            topic: null,
          }}
          actions={
            isViewingHistory && !isInReplayMode ? (
              <Button
                onClick={() => {
                  setIsViewingHistory(false);
                  setHistoryViewIndex(sandboxGameState.moveHistory.length);
                }}
              >
                Back to the game
              </Button>
            ) : null
          }
        />
      );
    }

    if (playback.ending) return <TurnGuidePanel phase={phase} guide={LAST_MOVE_GUIDE} />;

    if (sandboxGameState.gameStatus !== 'active') {
      return (
        <TurnGuidePanel
          phase={phase}
          guide={{
            title: sandboxVictoryViewModel?.title ?? 'Game over',
            text: sandboxVictoryViewModel?.description ?? '',
            topic: null,
          }}
          actions={<Button onClick={() => void lifecycleActions.rematch()}>Play again</Button>}
        />
      );
    }

    if (shownComputer && isPersonsTurn) {
      return (
        <TurnGuidePanel
          phase={phase}
          guide={{
            title: `${nameOf(shownComputer.playerNumber)} is moving`,
            text: 'Your turn follows. Click the board to skip ahead.',
            topic: null,
          }}
        />
      );
    }

    const isHuman = sandboxCurrentPlayer?.type === 'human';
    const pickedStack = selected && sandboxGameState.board.stacks.get(positionToString(selected));
    const placement = humanToAct ? (sandboxEngine?.getPlacementChoice?.() ?? null) : null;
    const { topic, ...guideText } = getTurnGuide({
      phase,
      actor: {
        name: nameOf(sandboxGameState.currentPlayer),
        kind: !isHuman ? 'computer' : humanSeat === undefined ? 'local' : 'you',
      },
      choice: activePendingChoice,
      canPlace: allValidMoves.some((move) => move.type === 'place_ring'),
      canMoveNow: phase !== 'ring_placement' || allValidMoves.some((m) => m.type !== 'place_ring'),
      picked: selected
        ? {
            height: pickedStack?.stackHeight ?? 0,
            ...describeLandings(sandboxGameState.board, selected, validTargets),
          }
        : null,
      canAddRing:
        !!pickedStack &&
        !placement &&
        placementTargets.some((to) => positionToString(to) === positionToString(selected)),
      mustSlide: allValidMoves.some((move) => move.type === 'recovery_slide'),
      chain: describeChain(allValidMoves, sandboxGameState.board),
      optionalStep,
      claimReason: whyClaimable(sandboxGameState.board, areasOnOffer(activePendingChoice), nameOf),
      lastStackClaims: describeClaimCost(sandboxGameState, areasOnOffer(activePendingChoice)),
    });

    return (
      <TurnGuidePanel
        phase={phase}
        guide={
          isPaused && !stepping
            ? {
                // The board finishes the turn on show.
                title: playback.playing ? 'Pausing after this turn' : 'Paused',
                text: 'Press Play to go on, or Next move to see one move at a time.',
                topic: null,
              }
            : { ...guideText, topic }
        }
        warning={humanToAct ? invalidMoveMessage : null}
        lastTurn={
          humanToAct && !selected
            ? describeLastTurn(sandboxGameState.moveHistory, sandboxGameState.currentPlayer, nameOf)
            : null
        }
        placement={
          placement && { ...placement, onChoose: (count) => void changePlacementCount(count) }
        }
        countdownMs={
          sandboxHudVM?.decisionPhase?.showCountdown
            ? sandboxHudVM.decisionPhase.timeRemainingMs
            : null
        }
        onHelp={topic ? () => help.showTopic(topic) : undefined}
        actions={
          optionalStep && (
            <Button
              variant="outline"
              onClick={() => void declineOptionalStep()}
              data-testid={`sandbox-skip-${optionalStep}-button`}
            >
              {DECLINE_LABEL[optionalStep]}
            </Button>
          )
        }
      >
        {lineMoves.map((move) => {
          const cells = move.collapsedMarkers ?? move.formedLines?.[0]?.positions;
          if (!cells?.length) return null;
          const name = (p: Position) =>
            formatPosition(p, {
              boardType: sandboxGameState.boardType,
              squareRankFromBottom: true,
            });
          const pays = hasLineStack && collapsesWholeLine(move);
          return (
            <Button
              key={`${sandboxGameState.id}-${_sandboxStateVersion}-${move.id}`}
              variant="outline"
              onClick={() => void takeLine(move)}
            >
              {`Take ${name(cells[0])}–${name(cells[cells.length - 1])} ${pays ? 'for a ring' : 'for free'}`}
            </Button>
          );
        })}
        {humanToAct && sandboxPendingChoice?.type === 'line_reward_option' && (
          <LineRewardChoices choice={sandboxPendingChoice} onSelect={answerLineReward} />
        )}
        {canSwapColours && (
          <div className="flex flex-wrap items-center gap-3">
            <p className="text-soft">
              Or take over the first player's position. You can only do this now.
            </p>
            <Button variant="outline" onClick={swapColours}>
              Swap colours
            </Button>
          </div>
        )}
        {onlyComputers && (
          <WatchControls
            paused={isPaused}
            onPausedChange={setWatchPaused}
            onStep={() => void stepComputers()}
            stepping={stepping}
            speed={watchSpeed}
            onSpeedChange={setWatchSpeed}
          />
        )}
        {thinkingAi && (!isPaused || stepping) && (
          <AIThinkTimeProgress
            isAiThinking={aiTrackingState.aiThinkingStartedAt !== null}
            thinkingStartedAt={aiTrackingState.aiThinkingStartedAt}
            aiDifficulty={
              thinkingAi.aiProfile?.difficulty ??
              thinkingAi.aiDifficulty ??
              config.aiDifficulties[thinkingAi.playerNumber - 1] ??
              5
            }
            boardType={sandboxGameState.boardType}
            playerCount={sandboxGameState.players.length}
          />
        )}
        {help.situation && phase !== 'forced_elimination' && (
          <div className="grid justify-items-start gap-1">
            <p>
              <b>{help.situation.title}.</b> {help.situation.body}
            </p>
            {help.showSituation && (
              <Button variant="ghost" onClick={help.showSituation}>
                Why this happens
              </Button>
            )}
          </div>
        )}
      </TurnGuidePanel>
    );
  };

  // Most global keyboard shortcuts are handled via useGlobalGameShortcuts.
  // Keep a narrow Escape handler here so the overlay closes even if it is
  // mocked in tests or rendered outside the focus trap.
  useEffect(() => {
    if (!isConfigured || !sandboxEngine) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;

      const target = event.target as HTMLElement | null;
      if (target) {
        const tagName = target.tagName;
        const isEditableTag = tagName === 'INPUT' || tagName === 'TEXTAREA' || tagName === 'SELECT';
        const isContentEditable = target.isContentEditable;
        if (isEditableTag || isContentEditable) {
          return;
        }
      }

      if (event.key === 'Escape' && showBoardControls) {
        event.preventDefault();
        setShowBoardControls(false);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isConfigured, sandboxEngine, showBoardControls]);

  // Note: Evaluation state/effects now handled by useSandboxEvaluation hook
  // Note: Persistence state/sync now handled by useSandboxPersistence hook

  // A finished board survives navigation. Keep its dialog out of a preset
  // launch, including the first render before the link is consumed.
  const resultOpen =
    !linkedPreset &&
    !startingPreset &&
    !!sandboxVictoryResult &&
    !playback.ending &&
    !isSandboxVictoryModalDismissed;
  const dismissResult = useCallback(() => {
    launch.cancel();
    setIsSandboxVictoryModalDismissed(true);
  }, [launch]);

  const launchProgress = launchStage && (
    <div className="mx-auto flex max-w-md items-center justify-between gap-3 rounded-xl border border-slate-600 bg-slate-900 p-3 text-sm shadow-xl">
      <span role="status">
        {launchStage === 'checking' ? 'Checking AI opponents…' : 'Creating your game…'}
      </span>
      {launchStage === 'checking' && (
        <button
          type="button"
          ref={cancelCheck}
          onClick={launch.cancel}
          className="shrink-0 rounded-lg border border-slate-500 px-3 py-2.5 font-medium hover:bg-slate-800 focus-visible:ring-2 focus-visible:ring-emerald-400"
        >
          Cancel check
        </button>
      )}
    </div>
  );

  // A held Enter or a Space release belongs to the old button. Accept the
  // first fresh press on the new one, leaving other setup controls alone.
  const guardSetupPress = (event: React.KeyboardEvent) => {
    if (event.target !== transferredFocus.current) return;
    if (event.key !== 'Enter' && event.key !== ' ') return;
    if (event.type === 'keyup' || event.repeat) event.preventDefault();
    else transferredFocus.current = null;
  };

  // Pre-game setup view
  if (!isConfigured || !sandboxEngine) {
    return (
      <div
        onKeyDownCapture={guardSetupPress}
        onKeyUpCapture={guardSetupPress}
        className="min-h-screen bg-ground text-ink"
      >
        <SiteNav />
        <main id="main-content">
          <fieldset
            className="m-0 min-w-0 border-0 px-4 py-6 sm:px-6"
            ref={setupFields}
            disabled={!!launchStage}
            aria-busy={!!launchStage}
          >
            <SandboxGameConfig
              key={`setup-${session.generation}`}
              config={config}
              onConfigChange={handleSetupChange}
              onPlayerTypeChange={handlePlayerTypeChange}
              onAIDifficultyChange={handleAIDifficultyChange}
              clockEnabled={sandboxClockEnabled}
              onClockEnabledChange={setSandboxClockEnabled}
              timeControl={sandboxTimeControl}
              onResetPlayerTimes={resetSandboxPlayerTimes}
              onStartGame={handleStartLocalGame}
              onQuickStartPreset={applyQuickStartPreset}
              onShowScenarioPicker={() => setShowScenarioPicker(true)}
              onShowSelfPlayBrowser={() => setShowSelfPlayBrowser(true)}
              onImportScenario={handleLoadScenario}
              onShowIntro={() => setShowIntro(true)}
              isBeginnerMode={isBeginnerMode}
              onModeChange={setSandboxMode}
              developerToolsEnabled={developerToolsEnabled}
              isLoggedIn={!!user}
              backendSandboxError={backendSandboxError}
            />
          </fieldset>
        </main>
        {launchProgress && (
          <div className="fixed inset-x-3 bottom-24 z-40 sm:bottom-4">{launchProgress}</div>
        )}
        <ScenarioPickerModal
          key={`picker-${session.generation}`}
          isOpen={showScenarioPicker}
          onClose={() => setShowScenarioPicker(false)}
          onSelectScenario={handleLoadScenario}
          developerToolsEnabled={developerToolsEnabled}
        />

        {developerToolsEnabled && (
          <SelfPlayBrowser
            isOpen={showSelfPlayBrowser}
            onClose={() => setShowSelfPlayBrowser(false)}
            onSelectGame={handleLoadScenario}
          />
        )}

        {/* The rules in four steps, opened from the setup screen */}
        <OnboardingModal
          isOpen={showIntro}
          onClose={() => {
            setShowIntro(false);
            markWelcomeSeen();
          }}
          onStartTutorial={handleStartTutorial}
        />
      </div>
    );
  }

  // The active game
  return (
    <div className="min-h-screen bg-ground text-ink">
      <GameTopBar title={boardDisplayLabel} onShowControls={() => setShowBoardControls(true)}>
        {lastLoadedScenario && (
          <Button
            variant="ghost"
            size="sm"
            className="min-h-11! shrink-0 whitespace-nowrap max-sm:px-2.5"
            onClick={handleResetScenario}
          >
            Reset
          </Button>
        )}
        {!onlyComputers && !isInReplayMode && (
          <Button
            variant="secondary"
            size="sm"
            className="min-h-11! shrink-0 whitespace-nowrap max-sm:px-2.5"
            title="Take back your last move (Ctrl+Z or ⌘Z)"
            disabled={!canUndo}
            onClick={undoLastStep}
          >
            Undo
          </Button>
        )}
        <Button
          variant="secondary"
          size="sm"
          className="min-h-11! shrink-0 whitespace-nowrap max-sm:px-2.5"
          disabled={launchStage === 'creating'}
          onClick={() => {
            if (launchStage === 'checking') launch.cancel();
            resetSandboxEngine();
            resetGameUIState();
          }}
        >
          Change setup
        </Button>
      </GameTopBar>
      <div className="grid gap-2 px-3 empty:hidden lg:px-[max(1rem,4vw)]">
        {!resultOpen && launchProgress && <div className="sticky top-2 z-40">{launchProgress}</div>}
        {/* Screen reader live region for game announcements (accessibility parity with BackendGameHost) */}
        <ScreenReaderAnnouncer
          queue={announcementQueue}
          onAnnouncementSpoken={removeAnnouncement}
        />

        {sandboxStallWarning && (
          <StatusBanner
            variant="warning"
            actions={
              <>
                {developerToolsEnabled && (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={diagnosticsActions.copyAiTrace}
                  >
                    Copy AI trace
                  </Button>
                )}
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => setSandboxStallWarning(null)}
                >
                  Dismiss
                </Button>
              </>
            }
          >
            {sandboxStallWarning}
          </StatusBanner>
        )}

        {/* AI service fallback warning - shown when using local heuristics instead of service */}
        <AIServiceStatusBanner
          status={aiServiceState.status}
          message={aiServiceState.message}
          isServiceConfigured={aiServiceState.isServiceConfigured}
          onRetry={aiServiceActions.retryConnection}
          onDismiss={aiServiceActions.dismissMessage}
        />
      </div>

      {sandboxGameState && (
        <VictoryModal
          isOpen={resultOpen}
          key={sandboxGameState.id}
          viewModel={sandboxVictoryViewModel}
          onReview={
            sandboxEngine && sandboxGameState.moveHistory.length
              ? () =>
                  loadSandboxReview(
                    sandboxGameState,
                    (step) => sandboxEngine.getStateAtMoveIndex(step),
                    sandboxVictoryResult
                  )
              : undefined
          }
          gameEndExplanation={sandboxGameEndExplanation}
          isSandbox
          gameDurationMs={sandboxGameDurationMs}
          aiAverageThinkTimeMsByPlayer={sandboxAiAverageThinkTimeMsByPlayer}
          sessionRecord={humanSeat === undefined ? null : sandboxSessionRecord}
          onClose={dismissResult}
          onCancelRematchCheck={launchStage === 'checking' ? launch.cancel : undefined}
          onReturnToLobby={lifecycleActions.resetToSetup}
          onRematch={lifecycleActions.rematch}
          // Replay sharing
          onSubmitForTraining={handleSubmitForTraining}
          trainingSubmission={trainingSubmissionState}
        />
      )}

      <ChoiceDialog
        boardType={sandboxGameState?.boardType}
        choice={
          sandboxPendingChoice &&
          sandboxPendingChoice.type !== 'ring_elimination' &&
          sandboxPendingChoice.type !== 'region_order' &&
          sandboxPendingChoice.type !== 'line_reward_option'
            ? sandboxPendingChoice
            : null
        }
        deadline={null}
        onSelectOption={(choice, option) => {
          const resolver = sandboxChoiceResolverRef.current;
          if (resolver) {
            resolver({
              choiceId: choice.id,
              playerNumber: choice.playerNumber,
              choiceType: choice.type,
              selectedOption: option,
            } as PlayerChoiceResponseFor<PlayerChoice>);
            sandboxChoiceResolverRef.current = null;
          }
          setSandboxPendingChoice(null);
          // Bump sandbox state version so the AI turn loop
          // and any derived view models observe the post-
          // decision state (including advancing to an AI
          // turn after line/territory decisions).
          setSandboxStateVersion((v) => v + 1);
          scheduleFollowUp(choice);
        }}
      />

      {tableHud && (
        <main id="main-content">
          <GameTable
            viewModel={tableHud}
            nearPlayer={nearSeat ?? 1}
            board={
              sandboxBoardState &&
              sandboxBoardViewModel && (
                <SandboxBoardSection
                  boardState={sandboxBoardState}
                  liveSession={sandboxEngine}
                  boardViewModel={sandboxBoardViewModel}
                  selectedPosition={boardMarks.selected}
                  validTargets={boardMarks.targets}
                  isInReplayMode={isInReplayMode || isViewingHistory}
                  isViewingHistory={isViewingHistory && !isInReplayMode}
                  pendingAnimation={playback.animation ?? null}
                  claim={playback.claim}
                  leaving={playback.leaving}
                  replayAnimation={replayAnimation}
                  chainCapturePath={playback.playing ? undefined : chainCapturePath}
                  shakingCellKey={sandboxShakingCellKey}
                  overlays={{
                    showMovementGrid: overlays.showMovementGrid,
                    showLineOverlays: overlays.showLineOverlays,
                    showTerritoryOverlays: overlays.showTerritoryOverlays,
                  }}
                  decisionHighlights={boardMarks.highlights}
                  onCellClick={lastStack.press}
                  stackDrag={stackDrag}
                  onCellDoubleClick={handleSandboxCellDoubleClick}
                  onCellContextMenu={handleSandboxCellContextMenu}
                  onCellLongPress={handleSandboxCellContextMenu}
                  onClearSelection={canUnpick ? clearSandboxSelection : undefined}
                  onAnimationComplete={playback.onAnimationComplete}
                  onReplayAnimationComplete={() => setReplayAnimation(null)}
                  onShowBoardControls={() => setShowBoardControls(true)}
                />
              )
            }
            guide={renderGuide()}
            tools={
              <>
                {practice?.rulesSnippet && (
                  <section className="grid gap-1.5 pb-3">
                    <h2 className="text-xl">Scenario: {practice.name}</h2>
                    {practice.description && <p>{practice.description}</p>}
                    <p className="text-soft">{practice.rulesSnippet}</p>
                  </section>
                )}
                <SandboxGameTools
                  gameState={sandboxGameState}
                  config={config}
                  boardState={
                    sandboxBoardState
                      ? { type: sandboxBoardState.type, size: sandboxBoardState.size }
                      : null
                  }
                  isLoggedIn={!!user}
                  isBeginnerMode={isBeginnerMode}
                  developerToolsEnabled={developerToolsEnabled}
                  boardName={boardDisplayLabel}
                  ringGoal={tableHud?.victoryProgress?.ringElimination.threshold}
                  pointsGoal={tableHud?.victoryProgress?.points?.threshold}
                  territoryGoal={tableHud?.victoryProgress?.territory.threshold}
                  overlays={overlays}
                  isInReplayMode={isInReplayMode}
                  isViewingHistory={isViewingHistory}
                  historyViewIndex={historyViewIndex}
                  hasHistorySnapshots={hasHistorySnapshots}
                  showAdvancedSidebarPanels={showAdvancedSidebarPanels}
                  autoSaveGames={autoSaveGames}
                  gameSaveStatus={gameSaveStatus}
                  pendingLocalGames={pendingLocalGames}
                  syncState={syncState}
                  aiLadderHealth={aiTrackingState.aiLadderHealth}
                  aiLadderHealthError={aiTrackingState.aiLadderHealthError}
                  aiLadderHealthLoading={aiTrackingState.aiLadderHealthLoading}
                  evaluationHistory={sandboxEvaluationHistory}
                  evaluationError={sandboxEvaluationError}
                  isEvaluating={isSandboxAnalysisRunning}
                  eventLogViewModel={sandboxEventLogViewModel}
                  sandboxEngine={sandboxEngine}
                  onReplayStateChange={setReplayState}
                  onReplayModeChange={setIsInReplayMode}
                  onReplayAnimationChange={setReplayAnimation}
                  onForkFromReplay={handleForkFromReplay}
                  onHistoryIndexChange={(index) => {
                    setHistoryViewIndex(index);
                    if (sandboxGameState && index >= sandboxGameState.moveHistory.length) {
                      setIsViewingHistory(false);
                    }
                  }}
                  onExitHistoryView={() => {
                    setIsViewingHistory(false);
                    if (sandboxGameState) {
                      setHistoryViewIndex(sandboxGameState.moveHistory.length);
                    }
                  }}
                  onEnterHistoryView={() => setIsViewingHistory(true)}
                  onToggleMovementGrid={setShowMovementGrid}
                  onToggleValidTargets={setShowValidTargets}
                  {...(developerToolsEnabled && {
                    onToggleLineOverlays: setShowLineOverlays,
                    onToggleTerritoryOverlays: setShowTerritoryOverlays,
                  })}
                  onAdvancedPanelsToggle={setShowAdvancedSidebarPanels}
                  onToggleAutoSave={setAutoSaveGames}
                  onRefreshLadderHealth={aiTrackingActions.refreshLadderHealth}
                  onCopyLadderHealth={aiTrackingActions.copyLadderHealth}
                  onCopyAiTrace={diagnosticsActions.copyAiTrace}
                  onCopyAiMeta={diagnosticsActions.copyAiMeta}
                  onExportScenario={diagnosticsActions.exportScenarioJson}
                  onCopyTestFixture={diagnosticsActions.copyTestFixture}
                  onRequestEvaluation={requestSandboxEvaluation}
                  onSaveState={() => diagnosticsActions.setShowSaveStateDialog(true)}
                  onLoadScenario={() => setShowScenarioPicker(true)}
                  onDeveloperMode={(on) => setSandboxMode(on ? 'debug' : 'beginner')}
                />
              </>
            }
          />
        </main>
      )}

      <RingPlacementCountDialog
        isOpen={!!sandboxRingPlacementCountPrompt}
        maxCount={sandboxRingPlacementCountPrompt?.maxCount ?? 1}
        legalCounts={sandboxRingPlacementCountPrompt?.legalCounts}
        defaultCount={
          sandboxRingPlacementCountPrompt?.isStackPlacement
            ? 1
            : Math.min(2, sandboxRingPlacementCountPrompt?.maxCount ?? 1)
        }
        isStackPlacement={sandboxRingPlacementCountPrompt?.isStackPlacement ?? false}
        onClose={closeRingPlacementCountPrompt}
        onConfirm={confirmRingPlacementCountPrompt}
      />

      <LastStackDialog
        state={sandboxGameState}
        loss={lastStack.loss}
        onCancel={lastStack.cancel}
        onConfirm={lastStack.confirm}
      />

      <MoveChoiceDialog
        boardType={boardTypeValue}
        choices={sandboxRecoveryChoices}
        onChoose={resolveSandboxRecoveryChoice}
      />

      <TerritoryRegionChoiceDialog
        isOpen={!!sandboxTerritoryRegionPrompt}
        options={sandboxTerritoryRegionPrompt?.options ?? []}
        boardType={boardTypeValue}
        reasonFor={(spaces) =>
          sandboxGameState && whoIsMissing(sandboxGameState.board, spaces, nameOf)
        }
        onClose={closeTerritoryRegionPrompt}
        onConfirm={confirmTerritoryRegionPrompt}
      />

      {showBoardControls && (
        <BoardControlsOverlay mode="sandbox" onClose={() => setShowBoardControls(false)} />
      )}

      <ScenarioPickerModal
        key={`picker-${session.generation}`}
        isOpen={showScenarioPicker}
        onClose={() => setShowScenarioPicker(false)}
        onSelectScenario={handleLoadScenario}
        developerToolsEnabled={developerToolsEnabled}
      />

      <SaveStateDialog
        key={`save-${session.generation}`}
        isOpen={diagnosticsState.showSaveStateDialog}
        onClose={() => diagnosticsActions.setShowSaveStateDialog(false)}
        gameState={reviewPosition ?? sandboxGameState}
        // Only local history shares the live game's opening.
        getOpening={isInReplayMode && replayState ? undefined : getSavedOpening}
        onSaved={(scenario) => {
          toast.success(`Saved state: ${scenario.name}`);
        }}
      />

      {help.overlay && <TeachingOverlay {...help.overlay} position="bottom-right" />}
    </div>
  );
};
