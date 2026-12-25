import {
  mapPhaseToTimeoutPhase,
  classifyDecisionSurface,
  selectTimeoutMove,
} from './decisionTimeoutPolicy';
import { notifyPersonalLobbies } from '../websocket/personalLobby';
import { verifyHostedHistory } from '../services/hostedHistory';
import { matchesFinalScore, scorePosition } from '../../shared/engine/finalScore';
import { departedSeats, playsOnAfterDeparture } from '../../shared/engine/departures';
import { asOlderLastPlayerWin } from '../../shared/engine/turnStartLps';
import { isBeatenSeat } from './seatStatus';
import { readGameSnapshot, removedPlayers } from '../services/replayMetadata';
import { aiMoveTimeoutMs } from '../../shared/utils/aiTimeouts';
import { Server as SocketIOServer } from 'socket.io';
import { GameEngine, type PlayOnResult } from './GameEngine';
import { RulesBackendFacade, RulesResult } from './RulesBackendFacade';
import { PlayerInteractionManager } from './PlayerInteractionManager';
import { WebSocketInteractionHandler } from './WebSocketInteractionHandler';
import { DelegatingInteractionHandler } from './DelegatingInteractionHandler';
import { AIInteractionHandler } from './ai/AIInteractionHandler';
import {
  globalAIEngine,
  AIDiagnostics,
  type AIMoveResult,
  type AIMoveTelemetry,
  type AIMoveTelemetrySource,
} from './ai/AIEngine';
import { getOrCreateAIUser } from '../services/AIUserService';
import { PythonRulesClient } from '../services/PythonRulesClient';
import { GameSaveError } from './GameSaveError';
import {
  GamePersistenceService,
  type PendingOpponentDecision,
  type RestartClock,
} from '../services/GamePersistenceService';
import { getDatabaseClient } from '../database/connection';
import { logger } from '../utils/logger';
import { getMetricsService } from '../services/MetricsService';
import { orchestratorRollout } from '../services/OrchestratorRolloutService';
import { config } from '../config';
import {
  applyDecisionPhaseFixtureIfNeeded,
  type DecisionPhaseFixtureMetadata,
} from './testFixtures/decisionPhaseFixtures';
import type { AuthenticatedSocket } from '../websocket/server';
import {
  Move,
  Player,
  GameState,
  Position,
  AIProfile,
  BOARD_CONFIGS,
  positionsEqual,
  TimeControl,
  GameResult,
  GamePhase,
  MoveType,
  PlayerChoiceType,
  AIControlMode,
  AITacticType,
} from '../../shared/types/game';
import type { GameStatus as PrismaGameStatus } from '@prisma/client';
import type {
  DecisionAutoResolvedMeta,
  DecisionPhaseTimeoutWarningPayload,
  DecisionPhaseTimedOutPayload,
} from '../../shared/types/websocket';
import { randomUUID } from 'node:crypto';
import type { AIFallbackMeta, PositionEvaluationPayload } from '../../shared/types/websocket';
import { toAIFallbackMeta } from '../../shared/utils/aiFallbackText';
import type { LocalAIRng } from '../../shared/engine';
import { matchesCheckpoint, type CheckpointHash } from '../services/checkpointHash';
import { toClientState } from './clientState';
import { sendGameState } from './sendGameState';
import { SeededRNG } from '../../shared/utils/rng';
import { GameSessionStatus, deriveGameSessionStatus } from '../../shared/stateMachines/gameSession';
import {
  AIRequestState,
  idleAIRequest,
  markQueued,
  markInFlight,
  markFallbackLocal,
  markCompleted,
  markTimedOut,
  markFailed,
  markCanceled,
  isCancelable,
  isDeadlineExceeded,
  AIRequestCancelReason,
} from '../../shared/stateMachines/aiRequest';
import { runWithTimeout } from '../../shared/utils/timeout';
import { PASS_MOVE_TYPES } from '../../shared/validation/schemas';
import { createCancellationSource } from '../../shared/utils/cancellation';
import { getAIServiceClient, type AIServiceRequestOptions } from '../services/AIServiceClient';

/**
 * Aggregated AI quality diagnostics for a session
 */
export interface SessionAIDiagnostics {
  rulesServiceFailureCount: number;
  rulesShadowErrorCount: number;
  aiServiceFailureCount: number;
  aiFallbackMoveCount: number;
  aiQualityMode: 'normal' | 'fallbackLocalAI' | 'rulesServiceDegraded';
  lastMoveTelemetry: SessionAIMoveTelemetry | null;
}

export type SessionAIMoveTelemetrySource =
  | AIMoveTelemetrySource
  | 'legacy_uninstrumented'
  | 'emergency_first_valid_move';

export interface SessionAIMoveTelemetry {
  playerNumber: number;
  moveType: MoveType | null;
  source: SessionAIMoveTelemetrySource;
  aiTier: number;
  aiType: string;
  modelVersion: string | null;
  modelPath: string | null;
  modelSha256?: string | null;
  latencyMs: number;
  fallbackUsed: boolean;
  fallbackReason: string | null;
  recordedAt: string;
}

/**
 * Position with optional z coordinate that may be explicitly undefined
 * (compatible with Zod schema output under exactOptionalPropertyTypes).
 */
interface PositionWithOptionalZ {
  x: number;
  y: number;
  z?: number | undefined;
}

/**
 * Player move data payload received from WebSocket.
 * The position types are aligned with the Zod MoveSchema output.
 */
interface PlayerMoveData {
  position?:
    | string
    | { from?: PositionWithOptionalZ; to: PositionWithOptionalZ }
    | PositionWithOptionalZ;
  moveType: MoveType;
}

/**
 * Shape of internal engine state persisted for crash recovery.
 */
type PersistedInternalState = Partial<ReturnType<GameEngine['getInternalStateForPersistence']>>;

/**
 * Deserialized structure of the game.gameState JSON field.
 * This represents configuration stored at game creation time.
 */
interface PersistedGameStateSnapshot extends CheckpointHash {
  result?: GameResult;
  calibration?: { isCalibrationGame: boolean };
  _checkpoint?: number;
  _localOpponents?: string[];
  _pendingAI?: PendingOpponentDecision;
  _restartClock?: RestartClock;
  players?: Player[];
  aiOpponents?: {
    count: number;
    difficulty: number[];
    mode?: AIControlMode;
    aiType?: AITacticType;
    aiTypes?: AITacticType[];
    /** C2 per-seat persona names; indexed in the same order as `difficulty`. */
    personaIds?: (string | undefined)[];
  };
  rulesOptions?: GameState['rulesOptions'];
  fixture?: DecisionPhaseFixtureMetadata;
  /** Internal engine state for crash recovery */
  _internalState?: PersistedInternalState;
}

/**
 * Move type with optional decision-phase metadata attached during auto-resolution.
 */
type MoveWithAutoResolveMeta = Move & { decisionAutoResolved?: DecisionAutoResolvedMeta };

/**
 * GameSession manages a single game's lifecycle including:
 * - Game state management via GameEngine
 * - WebSocket communication
 * - AI turn handling with state machine tracking
 * - Player interaction handling
 * - Session status projection
 */
export class GameSession {
  public readonly gameId: string;
  private io: SocketIOServer;
  private gameEngine!: GameEngine;
  private rulesFacade!: RulesBackendFacade;
  private interactionManager!: PlayerInteractionManager;
  private wsHandler!: WebSocketInteractionHandler;
  private pythonRulesClient: PythonRulesClient;
  private userSockets: Map<string, string>; // userId -> socketId

  // Session status projection (derived from GameState)
  private sessionStatus: GameSessionStatus | null = null;

  // AI request state machine for current/last AI turn
  private persistedMoveCount = 0;
  private restartClock: RestartClock | undefined;
  /** What the saved game said about its age when this session loaded it. */
  private savedAt?: { startedAt: Date | null; updatedAt: Date; loadedAt: number };
  private finalResult?: GameResult;

  public getFinalResult(): GameResult | undefined {
    return this.finalResult;
  }

  /** Started before `time`, and changed no longer than `maxAgeMs` before it was loaded. */
  public wasUnderWay(time: number, maxAgeMs: number): boolean {
    const { startedAt, updatedAt, loadedAt } = this.savedAt ?? {};
    if (!startedAt || !updatedAt || loadedAt === undefined) return false;
    return startedAt.getTime() < time && loadedAt - updatedAt.getTime() <= maxAgeMs;
  }

  private persistenceFailed = false;

  public get needsReload(): boolean {
    return this.persistenceFailed;
  }

  private failSave(error: unknown): never {
    if (!this.persistenceFailed) {
      this.persistenceFailed = true;
      this.terminate('session_cleanup');
      logger.error('Discarding a session after a failed save', { gameId: this.gameId, error });
      this.io.to(this.gameId).emit('error', {
        type: 'error',
        code: 'INTERNAL_ERROR',
        message: new GameSaveError().message,
      });
    }
    throw new GameSaveError();
  }
  private aiHostId?: string;
  private calibrationGame = false;
  private pendingAI: PendingOpponentDecision | null = null;
  private savingOpponentDecision = false;
  private localOpponents = new Set<string>();
  private aiRequestState: AIRequestState = idleAIRequest;

  // AbortController for canceling in-flight AI requests
  private aiAbortController: AbortController | null = null;

  // Session-scoped cancellation source used to cooperatively cancel
  // long-lived async operations such as AI requests when the session
  // is terminated.
  private readonly sessionCancellationSource = createCancellationSource();

  // Aggregated diagnostics
  private diagnosticsSnapshot: SessionAIDiagnostics = {
    rulesServiceFailureCount: 0,
    rulesShadowErrorCount: 0,
    aiServiceFailureCount: 0,
    aiFallbackMoveCount: 0,
    aiQualityMode: 'normal',
    lastMoveTelemetry: null,
  };

  // Decision phase timeout tracking (per-session, per-active decision)
  // Same seat and phase can recur while an expired callback waits for the lock.
  private decisionTimeoutGeneration = 0;
  private decisionTimeoutMoveCount: number | undefined;
  private decisionTimeoutDeadlineMs: number | null = null;
  private decisionTimeoutPhase: GamePhase | null = null;
  private decisionTimeoutPlayer: number | null = null;
  private decisionTimeoutChoiceType: PlayerChoiceType | null = null;
  private decisionTimeoutChoiceKind: DecisionAutoResolvedMeta['choiceKind'] | null = null;
  private decisionTimeoutWarningHandle: NodeJS.Timeout | null = null;
  private decisionTimeoutHandle: NodeJS.Timeout | null = null;

  // Fixture metadata for test games (used for timeout overrides)
  private fixtureMetadata: DecisionPhaseFixtureMetadata | null = null;

  // Default AI request timeout (can be overridden via config)
  private readonly aiRequestTimeoutMs: number;

  // AI watchdog timer to detect stalled turns
  private aiWatchdogHandle: NodeJS.Timeout | null = null;
  private lastAITurnCheck = 0;

  // Mapping from playerId (UUID) to playerNumber for move replay
  private playerIdToNumber: Map<string, number> = new Map();

  // Lock callback for protecting concurrent state modifications (provided by GameSessionManager)
  private readonly withLock: <T>(operation: () => Promise<T>) => Promise<T>;

  constructor(
    gameId: string,
    io: SocketIOServer,
    pythonRulesClient: PythonRulesClient,
    userSockets: Map<string, string>,
    withLock?: <T>(operation: () => Promise<T>) => Promise<T>
  ) {
    this.gameId = gameId;
    this.io = io;
    this.pythonRulesClient = pythonRulesClient;
    this.userSockets = userSockets;
    this.aiRequestTimeoutMs = config.aiService?.requestTimeoutMs ?? 30000;
    // If no lock function provided, execute operations directly (fallback for tests)
    this.withLock = withLock ?? ((op) => op());
  }

  public async initialize(): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    // Load game from database
    const game = await prisma.game.findUnique({
      where: { id: this.gameId },
      include: {
        player1: { select: { id: true, username: true } },
        player2: { select: { id: true, username: true } },
        player3: { select: { id: true, username: true } },
        player4: { select: { id: true, username: true } },
        moves: {
          orderBy: { moveNumber: 'asc' },
        },
      },
    });

    if (!game) {
      throw new Error('Game not found');
    }
    // Read before this session changes the saved game itself.
    const { startedAt, updatedAt } = game;
    this.savedAt = { startedAt, updatedAt, loadedAt: Date.now() };

    // Optional AI opponents and per-game rules configuration (e.g., swap rule).
    // The gameState field is stored as JSON in Prisma and deserialized here.
    const rawGameState = game.gameState;
    const parsedGameState: unknown =
      typeof rawGameState === 'string' ? JSON.parse(rawGameState) : rawGameState;
    const gameStateSnapshot: PersistedGameStateSnapshot =
      parsedGameState && typeof parsedGameState === 'object' && !Array.isArray(parsedGameState)
        ? (parsedGameState as PersistedGameStateSnapshot)
        : {};
    await verifyHostedHistory(game, game.moves);
    const aiOpponents = gameStateSnapshot.aiOpponents;
    this.calibrationGame = gameStateSnapshot.calibration?.isCalibrationGame === true;
    if (
      this.calibrationGame &&
      (aiOpponents?.mode === 'local_heuristic' || gameStateSnapshot._localOpponents?.length)
    ) {
      throw new Error('Calibration game has a substituted opponent');
    }
    const rulesOptions = gameStateSnapshot.rulesOptions;

    // Create time control once (preserve legacy fallback shape when missing)
    let timeControl: TimeControl;
    let initialTimeMs = 600000;
    if (typeof game.timeControl === 'string') {
      timeControl = JSON.parse(game.timeControl) as TimeControl;
      if (
        typeof timeControl.initialTime === 'number' &&
        Number.isFinite(timeControl.initialTime) &&
        timeControl.initialTime >= 0
      ) {
        initialTimeMs = timeControl.initialTime * 1000;
      }
    } else if (game.timeControl && typeof game.timeControl === 'object') {
      timeControl = game.timeControl as unknown as TimeControl;
      if (
        typeof timeControl.initialTime === 'number' &&
        Number.isFinite(timeControl.initialTime) &&
        timeControl.initialTime >= 0
      ) {
        initialTimeMs = timeControl.initialTime * 1000;
      }
    } else {
      timeControl = { type: 'rapid', initialTime: 600000, increment: 0 };
    }

    // Create players array
    const players: Player[] = [];
    const boardConfig = BOARD_CONFIGS[game.boardType as keyof typeof BOARD_CONFIGS];
    if (!boardConfig) {
      throw new Error(`Unsupported board type: ${String(game.boardType)}`);
    }
    const effectiveRingsPerPlayer = rulesOptions?.ringsPerPlayer ?? boardConfig.ringsPerPlayer;

    const removed = removedPlayers(game);
    [game.player1, game.player2, game.player3, game.player4].forEach((user, i) => {
      const seat = i + 1;
      const person = user ?? removed.get(seat);
      if (!person) return;
      if (seat === 1) this.aiHostId = person.id;
      players.push(this.createPlayer(person, seat, effectiveRingsPerPlayer, initialTimeMs));
      this.playerIdToNumber.set(person.id, seat);
    });

    if (aiOpponents && aiOpponents.count > 0) {
      const startingNumber = players.length + 1;
      const maxSlots = game.maxPlayers ?? 2;
      const aiCount = Math.min(aiOpponents.count, maxSlots - players.length);

      for (let i = 0; i < aiCount; i++) {
        const playerNumber = startingNumber + i;
        const difficulty = aiOpponents.difficulty?.[i] ?? 5;
        // Use per-player AI type from aiTypes array if available, falling back to shared aiType
        const aiType = aiOpponents.aiTypes?.[i] ?? aiOpponents.aiType;
        // C2 per-seat persona. Untrusted string here; AIEngine.coercePersonaId
        // validates against the 4-name allow-list before applying.
        const personaId = aiOpponents.personaIds?.[i];
        const aiProfile: AIProfile = {
          difficulty,
          mode: aiOpponents.mode ?? 'service',
          ...(aiType && { aiType }),
          ...(personaId && { personaId }),
        };

        players.push({
          id: `ai-${this.gameId}-${playerNumber}`,
          username:
            aiProfile.mode === 'local_heuristic' ? 'Local AI (weaker)' : `AI (Level ${difficulty})`,
          playerNumber,
          type: 'ai',
          isReady: true,
          timeRemaining: initialTimeMs,
          ringsInHand: effectiveRingsPerPlayer,
          eliminatedRings: 0,
          territorySpaces: 0,
          aiDifficulty: difficulty,
          aiProfile,
        });
      }
    }

    for (const player of players) {
      if (player.aiProfile?.mode === 'local_heuristic') this.localOpponents.add(player.id);
    }

    // Setup interaction handlers
    const getTargetForPlayer = (playerNumber: number): string | undefined => {
      const player = (this.gameEngine?.getGameState().players ?? players).find(
        (p) => p.playerNumber === playerNumber
      );
      if (!player || player.type !== 'human') return undefined;
      // The per-user default may point at a different game in another tab.
      // Only send the prompt to this seat's socket in this game's room.
      const room = this.io.sockets.adapter.rooms.get(this.gameId);
      if (!room) return undefined;
      const preferred = this.userSockets.get(player.id);
      const belongs = (id: string) =>
        (this.io.sockets.sockets.get(id) as AuthenticatedSocket | undefined)?.userId === player.id;
      if (preferred && room.has(preferred) && belongs(preferred)) return preferred;
      return Array.from(room).find(belongs);
    };

    this.wsHandler = new WebSocketInteractionHandler(
      this.io,
      this.gameId,
      getTargetForPlayer,
      30_000,
      'announced'
    );

    // RR-FIX-2026-01-18: Broadcast intermediate game state before showing choice UI.
    // This ensures the board updates visually (e.g., piece moved) while the player
    // is deciding (e.g., which territory to claim).
    this.wsHandler.onBeforeChoice = async (choice) => {
      // Use the intermediate state from the choice if available, otherwise fall back
      // to the current engine state (which may be stale during decision processing)
      const intermediateState = choice.intermediateState ?? this.gameEngine?.getGameState();
      if (!intermediateState) {
        logger.warn('No intermediate state available for choice broadcast', {
          gameId: this.gameId,
          choiceType: choice.type,
        });
        return;
      }

      logger.info('Broadcasting intermediate state before choice', {
        gameId: this.gameId,
        choiceType: choice.type,
        playerNumber: choice.playerNumber,
        hasIntermediateState: !!choice.intermediateState,
        moveCount: intermediateState.moveHistory?.length,
      });

      // Broadcast the intermediate state to all clients in the room
      const room = this.io.sockets.adapter.rooms.get(this.gameId);
      if (room) {
        for (const socketId of room) {
          const socket = this.io.sockets.sockets.get(socketId) as AuthenticatedSocket | undefined;
          if (!socket) continue;

          // RR-FIX-2026-01-18: During intermediate state broadcast (before a choice),
          // we should NOT send valid moves because:
          // 1. The player is about to be prompted for a decision, not a game move
          // 2. The engine's internal state (mustMoveFromStackKey) may not match the
          //    intermediate state, causing incorrect valid moves to be calculated
          // Send empty array to prevent stale/incorrect moves from being displayed.
          const validMoves: Move[] = [];

          const transportState = toClientState(intermediateState);

          const payload = {
            type: 'game_update' as const,
            data: {
              gameId: this.gameId,
              gameState: transportState,
              validMoves,
            },
            timestamp: new Date().toISOString(),
          };

          sendGameState(socket, payload);
        }
      }
    };

    const aiHandler = new AIInteractionHandler(this.sessionCancellationSource.token);
    const delegatingHandler = new DelegatingInteractionHandler(
      this.wsHandler,
      aiHandler,
      (playerNumber: number) => {
        const player = (this.gameEngine?.getGameState().players ?? players).find(
          (p) => p.playerNumber === playerNumber
        );
        return player?.type ?? 'human';
      }
    );

    this.interactionManager = new PlayerInteractionManager(delegatingHandler);

    // Derive the per-game RNG seed from the persisted Game row when available.
    // This keeps backend GameState.rngSeed aligned with the database and the
    // Python AI service, which both treat this seed as the canonical RNG root.
    const rngSeed = typeof game.rngSeed === 'number' ? game.rngSeed : undefined;

    // Create game engine with timeout callback to handle clock expiration
    this.gameEngine = new GameEngine(
      this.gameId,
      game.boardType as keyof typeof BOARD_CONFIGS,
      players,
      timeControl,
      game.isRated,
      this.interactionManager,
      // Use the persisted per-game RNG seed when available so backend
      // GameState.rngSeed matches the database and AI service expectations.
      rngSeed,
      rulesOptions,
      false, // replayMode
      // Keep the timer check, terminal write and notification in the same
      // critical section as ordinary moves and resignations.
      (result) => this.handleTimeoutResult(this.gameEngine.getGameState(), result),
      this.withLock
    );

    // Decide which engine path to use for this session based on
    // orchestrator rollout feature flags and user targeting.
    this.configureEngineSelection(players);

    this.gameEngine.enableMoveDrivenDecisionPhases();

    let replayedResult: GameResult | undefined;
    // Rebuild before starting clocks or allowing players to submit new moves.
    if (game.moves.length) {
      const history = game.moves.map((row) => {
        const move = GamePersistenceService.deserializeMove(row);
        if (!move.player) move.player = this.playerIdToNumber.get(row.playerId) ?? 0;
        return move;
      });
      replayedResult = await this.gameEngine.recoverMoves(history);
      this.persistedMoveCount = history.length;
      const state = this.gameEngine.getGameState();
      if (gameStateSnapshot._checkpoint !== undefined) {
        if (
          gameStateSnapshot._checkpoint !== history.length ||
          !matchesCheckpoint(
            gameStateSnapshot,
            game.status === 'completed'
              ? asOlderLastPlayerWin(state, gameStateSnapshot.result)
              : state
          )
        ) {
          throw new Error('Checkpoint does not match replay');
        }
        if (gameStateSnapshot._internalState) {
          this.gameEngine.restorePendingLeavers(gameStateSnapshot._internalState.pendingLeavers);
          this.gameEngine.verifyInternalStateAfterReplay(
            gameStateSnapshot._internalState,
            game.status === 'completed'
          );
        }
        this.gameEngine.restorePlayerClocks(gameStateSnapshot.players ?? []);
      }
    } else if (gameStateSnapshot._checkpoint) {
      throw new Error('Checkpoint is missing move history');
    }

    const recovered = this.gameEngine.getGameState();
    this.chooseAIHost(recovered);
    const clock = gameStateSnapshot._restartClock;
    if (clock !== undefined && game.status === 'active') {
      const actor = recovered.players.find((p) => p.playerNumber === recovered.currentPlayer);
      if (
        !clock ||
        !actor ||
        actor.type !== 'human' ||
        clock.checkpoint !== game.moves.length ||
        clock.playerNumber !== actor.playerNumber ||
        clock.playerId !== actor.id ||
        !Number.isFinite(clock.timeRemaining) ||
        clock.timeRemaining < 0 ||
        clock.timeRemaining > actor.timeRemaining
      ) {
        throw new Error('Invalid saved running clock');
      }
      actor.timeRemaining = clock.timeRemaining;
      this.gameEngine.restorePlayerClocks(recovered.players);
      this.restartClock = clock;
    }
    for (const id of gameStateSnapshot._localOpponents ?? []) {
      if (!recovered.players.some((p) => p.id === id && p.type === 'ai'))
        throw new Error('Invalid saved local opponent');
      this.localOpponents.add(id);
      this.gameEngine.setLocalOpponent(id);
    }
    if (game.status === 'active' && gameStateSnapshot._pendingAI !== undefined) {
      const pending = gameStateSnapshot._pendingAI;
      const offer = pending?.offer;
      const player = recovered.players.find((p) => p.playerNumber === recovered.currentPlayer);
      if (
        !offer ||
        !this.aiHostId ||
        offer.hostId !== this.aiHostId ||
        typeof offer.offerId !== 'string' ||
        !offer.offerId ||
        typeof offer.reason !== 'string' ||
        pending.checkpoint !== this.persistedMoveCount ||
        player?.type !== 'ai' ||
        player.id !== pending.playerId ||
        this.localOpponents.has(player.id) ||
        offer.playerNumber !== player.playerNumber ||
        offer.aiTier !== (player.aiProfile?.difficulty ?? player.aiDifficulty ?? 5) ||
        Boolean(offer.retryOnly) !== this.calibrationGame
      ) {
        throw new Error('Saved opponent offer does not match replay');
      }
      this.pendingAI = pending;
    }
    // Nobody could finish a game that was closed without a result: see openGames.ts.
    const closed: GameResult | undefined =
      game.status === 'abandoned' && !game.outcome && !game.winnerId
        ? { reason: 'abandonment', finalScore: scorePosition(recovered) }
        : undefined;
    const result = gameStateSnapshot.result ?? replayedResult ?? closed;
    if (result) {
      if (!['completed', 'abandoned', 'finished'].includes(game.status))
        throw new Error('Terminal result in a live game');
      this.gameEngine.restoreRecordedResult(result, replayedResult, game.status === 'abandoned');
      const final = readGameSnapshot(game.finalState);
      // A removed account is no longer stored as the winner either.
      const winnerId =
        recovered.players.find(
          (p) =>
            p.type === 'human' && p.playerNumber === result.winner && !removed.has(p.playerNumber)
        )?.id ?? null;
      if (
        (game.winnerId !== undefined && game.winnerId !== winnerId) ||
        ('winner' in final && final.winner !== result.winner)
      )
        throw new Error('Saved winner disagrees with terminal result');
      if (
        game.outcome &&
        game.outcome !== (result.reason === 'game_completed' ? 'draw' : result.reason)
      )
        throw new Error('Saved outcome disagrees with terminal result');
      if (game.finalScore != null && !matchesFinalScore(game.finalScore, result.finalScore))
        throw new Error('Saved score disagrees with terminal result');
      // External results can occur before any action. The last move
      // checkpoint necessarily predates the clock stopping in that case.
      if (final.players !== undefined)
        this.gameEngine.restorePlayerClocks(final.players as Player[]);
      this.finalResult = result;
    }

    // In non-production environments, apply any configured decision-phase
    // fixture overlays after historical moves have been replayed. This
    // allows specialized test fixtures to start directly in a decision
    // phase (for example line_processing) without affecting production
    // game lifecycles.
    if (config.isTest || config.isDevelopment) {
      const fixtureApplied = applyDecisionPhaseFixtureIfNeeded(this.gameEngine, gameStateSnapshot);
      if (fixtureApplied && gameStateSnapshot.fixture) {
        this.fixtureMetadata = gameStateSnapshot.fixture as DecisionPhaseFixtureMetadata;
      }
    }

    this.rulesFacade = new RulesBackendFacade(this.gameEngine, this.pythonRulesClient);

    // Seat configuration is shared across sessions. A rejected restore must not
    // replace another session's settings or leave seats behind for a retry.
    if (game.moves.length || gameStateSnapshot._localOpponents?.length) {
      this.refreshAISeats(this.gameEngine.getGameState());
    } else {
      for (const { type, playerNumber, aiProfile } of players) {
        if (type !== 'ai' || !aiProfile) continue;
        try {
          globalAIEngine.createAIFromProfile(playerNumber, aiProfile, this.gameId);
        } catch (err) {
          logger.error('Failed to configure AI player', {
            gameId: this.gameId,
            playerNumber,
            difficulty: aiProfile.difficulty,
            error: (err as Error).message,
          });
        }
      }
    }

    // Auto-start logic - handle both waiting games AND active AI games that need initialization
    // AI games are created with status 'active' (see game.ts), but still need startGame() and AI turn
    const hasAIPlayers = players.some((p) => p.type === 'ai');
    const needsInitialization =
      (game.status === 'waiting' || game.status === 'active') &&
      this.gameEngine.getGameState().gameStatus !== 'completed';

    // Diagnostic: log auto-start decision factors
    logger.info('Auto-start check', {
      gameId: this.gameId,
      dbStatus: game.status,
      hasAIPlayers,
      needsInitialization,
      playerCount: players.length,
      maxPlayers: game.maxPlayers,
      playerTypes: players.map((p) => ({ num: p.playerNumber, type: p.type })),
    });

    if (needsInitialization && players.length >= (game.maxPlayers ?? 2)) {
      const allReady = players.every((p) => p.isReady);
      if (allReady) {
        try {
          // Only update DB status if transitioning from waiting (AI games are already active)
          if (game.status === 'waiting') {
            await prisma.game.update({
              where: {
                id: this.gameId,
                status: 'waiting',
                player1Id: game.player1?.id ?? null,
                player2Id: game.player2?.id ?? null,
                player3Id: game.player3?.id ?? null,
                player4Id: game.player4?.id ?? null,
              },
              data: {
                status: 'active' as PrismaGameStatus,
                startedAt: new Date(),
              },
            });
          }
          const startGameResult = this.gameEngine.startGame();
          const afterStartState = this.gameEngine.getGameState();
          if (game.status === 'waiting' && afterStartState.gameStatus === 'active') {
            notifyPersonalLobbies(
              this.io,
              players.filter((p) => p.type === 'human').map((p) => p.id)
            );
          }
          logger.info('Game started during init', {
            gameId: this.gameId,
            startGameResult,
            gameStatus: afterStartState.gameStatus,
            currentPlayer: afterStartState.currentPlayer,
            currentPhase: afterStartState.currentPhase,
          });

          // The socket join sends the durable snapshot first and triggers
          // any AI turn after the player is actually in the room.
        } catch (err) {
          logger.error('Failed to auto-start game', {
            gameId: this.gameId,
            error: (err as Error).message,
          });
          // Never publish a session built from seats that changed during initialization.
          this.terminate('session_cleanup');
          throw err;
        }
      }
    }

    // Compute initial session status
    this.recomputeSessionStatus();

    // Schedule initial decision-phase timeout (if applicable) based on
    // the reconstructed game state. This ensures that games resumed in a
    // decision phase – including test fixtures – get appropriate timeout
    // handling even before any new moves are made.
    if (this.finalResult) return;
    if (!this.pendingAI) this.scheduleDecisionPhaseTimeout(this.gameEngine.getGameState());

    // Start AI watchdog to detect and recover from stalled AI turns
    this.startAIWatchdog();

    logger.info('GameSession initialized', {
      gameId: this.gameId,
      status: this.sessionStatus?.kind,
      playerCount: players.length,
    });
  }

  private createPlayer(
    dbPlayer: { id: string; username: string | null },
    playerNumber: number,
    ringsPerPlayer: number,
    initialTimeMs: number
  ): Player {
    return {
      id: dbPlayer.id,
      username: dbPlayer.username ?? `Player ${playerNumber}`,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: initialTimeMs,
      ringsInHand: ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    };
  }

  /**
   * Configure which rules engine variant to use for this session
   * (legacy, orchestrator adapter, or shadow) using the centralized
   * OrchestratorRolloutService.
   *
   * Phase A – Backend orchestrator-only path:
   * - The TurnEngineAdapter / shared orchestrator is now the only production
   *   backend turn-processing path whenever the global
   *   config.featureFlags.orchestrator.adapterEnabled flag is true.
   * - We no longer toggle the GameEngine's adapter on a per-session basis;
   *   per-session engineSelection is used solely for metrics and for deciding
   *   whether to run additional shadow comparisons (for example, Python or
   *   legacy pipelines) in diagnostics lanes.
   *
   * See docs/architecture/ORCHESTRATOR_ROLLOUT_PLAN.md (Phase A – Backend orchestrator-only).
   */
  private configureEngineSelection(players: Player[]): void {
    // Prefer a human player for targeting; fall back to undefined.
    const primaryHuman = players.find((p) => p.type === 'human');
    const userId = primaryHuman?.id;

    const decision = orchestratorRollout.selectEngine(this.gameId, userId);

    // Adapter enablement is now controlled globally via
    // config.featureFlags.orchestrator.adapterEnabled (FSM is canonical).

    // Record a rollout session selection metric for observability.
    getMetricsService().recordOrchestratorSession(decision.engine, decision.reason);

    logger.info('Engine selection for game session', {
      gameId: this.gameId,
      engine: decision.engine,
      reason: decision.reason,
      targetedUserId: userId,
    });
  }

  private refreshAISeats(state: GameState): void {
    globalAIEngine.clearGame(this.gameId);
    for (const player of state.players) {
      if (player.type === 'ai' && player.aiProfile) {
        globalAIEngine.createAIFromProfile(
          player.playerNumber,
          {
            ...player.aiProfile,
            ...(this.localOpponents.has(player.id) && { mode: 'local_heuristic' as const }),
          },
          this.gameId
        );
      }
    }
  }

  public getGameState(): GameState {
    return this.gameEngine.getGameState({ liveClocks: true });
  }

  public async broadcastCurrentState(): Promise<void> {
    await this.broadcastUpdate({ success: true });
  }

  public getValidMoves(playerNumber: number): Move[] {
    return this.gameEngine.getValidMoves(playerNumber);
  }

  public getInteractionHandler(): WebSocketInteractionHandler {
    return this.wsHandler;
  }

  /**
   * Get the current session status snapshot
   */
  getSessionStatusSnapshot(): GameSessionStatus | null {
    return this.sessionStatus;
  }

  /**
   * Get the last AI request state (for testing/diagnostics)
   */
  getLastAIRequestStateForTesting(): AIRequestState {
    return this.aiRequestState;
  }

  /**
   * Get aggregated AI diagnostics snapshot (for testing/diagnostics)
   */
  getAIDiagnosticsSnapshotForTesting(): SessionAIDiagnostics {
    return {
      ...this.diagnosticsSnapshot,
      lastMoveTelemetry: this.diagnosticsSnapshot.lastMoveTelemetry
        ? { ...this.diagnosticsSnapshot.lastMoveTelemetry }
        : null,
    };
  }

  /**
   * Recompute session status from current game state
   */
  recomputeSessionStatus(state?: GameState, result?: GameResult): void {
    const gameState = state ?? this.gameEngine?.getGameState();
    if (!gameState) {
      return;
    }

    const previousKind = this.sessionStatus?.kind;
    this.sessionStatus = deriveGameSessionStatus(gameState, result);
    const newKind = this.sessionStatus.kind;

    // Track status transitions for metrics
    if (previousKind !== newKind) {
      getMetricsService().recordGameSessionStatusTransition(previousKind ?? 'none', newKind);
      getMetricsService().updateGameSessionStatusCurrent(previousKind ?? null, newKind);

      logger.info('Game session status changed', {
        gameId: this.gameId,
        from: previousKind,
        to: newKind,
      });
    }
  }

  /**
   * Update aggregated diagnostics for a player
   *
   * NOTE: Shadow mode has been removed. FSM is now canonical.
   * pythonEvalFailures now used instead of pythonShadowErrors.
   */
  updateDiagnostics(playerNumber: number): void {
    // Get rules facade diagnostics
    const rulesDiag = this.rulesFacade?.getDiagnostics?.() ?? {
      pythonEvalFailures: 0,
      pythonBackendFallbacks: 0,
    };

    // Get AI engine diagnostics for this player
    const aiDiag: AIDiagnostics = globalAIEngine.getDiagnostics(playerNumber, this.gameId) ?? {
      serviceFailureCount: 0,
      localFallbackCount: 0,
    };

    this.diagnosticsSnapshot = {
      rulesServiceFailureCount: rulesDiag.pythonEvalFailures,
      rulesShadowErrorCount: 0, // Shadow mode removed - FSM is canonical
      aiServiceFailureCount: aiDiag.serviceFailureCount,
      aiFallbackMoveCount: aiDiag.localFallbackCount,
      aiQualityMode: this.computeAIQualityMode(rulesDiag, aiDiag),
      lastMoveTelemetry: this.diagnosticsSnapshot.lastMoveTelemetry,
    };
  }

  private computeAIQualityMode(
    rulesDiag: { pythonEvalFailures: number },
    aiDiag: AIDiagnostics
  ): 'normal' | 'fallbackLocalAI' | 'rulesServiceDegraded' {
    // NOTE: Shadow mode removed - now checking pythonEvalFailures instead
    if (rulesDiag.pythonEvalFailures > 0) {
      return 'rulesServiceDegraded';
    }
    if (aiDiag.localFallbackCount > 0) {
      return 'fallbackLocalAI';
    }
    return 'normal';
  }

  public async handlePlayerMove(
    socket: AuthenticatedSocket,
    moveData: PlayerMoveData
  ): Promise<void> {
    if (!socket.userId) throw new Error('Socket not authenticated');

    await this.handlePlayerMoveForUser(socket.userId, moveData);
  }

  /**
   * HTTP harness entry point for applying a move on behalf of a specific
   * authenticated userId. This mirrors the semantics of the WebSocket
   * player_move path but is transport-agnostic so that Express routes
   * can reuse the same domain pipeline.
   */
  public async handlePlayerMoveFromHttp(
    userId: string,
    moveData: PlayerMoveData
  ): Promise<RulesResult> {
    return this.handlePlayerMoveForUser(userId, moveData);
  }

  /**
   * Core move application pipeline shared by both WebSocket and HTTP
   * transports. This method performs:
   *
   * - Database/game-status validation
   * - GameState lookup and player vs spectator authorization
   * - Wire-level position -> engine Move conversion
   * - RulesBackendFacade.applyMove (including orchestrator/shadow handling)
   * - Persistence, broadcast, and AI turn chaining
   */
  private async handlePlayerMoveForUser(
    userId: string,
    moveData: PlayerMoveData
  ): Promise<RulesResult> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');

    const game = await prisma.game.findUnique({
      where: { id: this.gameId },
      select: { status: true },
    });
    if (!game) throw new Error('Game not found');
    if (game.status !== 'active') throw new Error('Game is not active');

    if (this.persistenceFailed) throw new GameSaveError();
    const currentState = this.gameEngine.getGameState();
    const player = currentState.players.find((p) => p.id === userId);
    if (!player) {
      // Check if user is a spectator
      if (currentState.spectators.includes(userId)) {
        throw new Error('Spectators cannot make moves');
      }
      throw new Error('Current user is not a player in this game');
    }

    let from: Position | undefined;
    let to: Position | undefined;
    let placementCount: number | undefined;
    let placedOnStack: boolean | undefined;
    let captureTarget: Position | undefined;

    if (typeof moveData.position === 'string') {
      try {
        const parsed: unknown = JSON.parse(moveData.position);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error('Parsed move position is not an object');
        }
        const parsedObj = parsed as Record<string, unknown>;
        from = parsedObj.from as Position | undefined;
        to = (parsedObj.to as Position | undefined) ?? (parsedObj as unknown as Position);
        // Extract placement-specific fields for ring placement moves
        placementCount =
          typeof parsedObj.placementCount === 'number' ? parsedObj.placementCount : undefined;
        placedOnStack =
          typeof parsedObj.placedOnStack === 'boolean' ? parsedObj.placedOnStack : undefined;
        // Extract capture-specific fields for capture moves
        captureTarget = parsedObj.captureTarget as Position | undefined;
      } catch (err) {
        logger.warn('Failed to parse move.position payload', {
          gameId: this.gameId,
          rawPosition: moveData.position,
          error: (err as Error).message,
        });
        throw new Error('Invalid move position payload');
      }
    } else if (moveData.position && typeof moveData.position === 'object') {
      const parsed = moveData.position as
        | {
            from?: Position;
            to?: Position;
            placementCount?: number;
            placedOnStack?: boolean;
            captureTarget?: Position;
          }
        | Position;
      if ('from' in parsed || 'to' in parsed) {
        const posObj = parsed as {
          from?: Position;
          to?: Position;
          placementCount?: number;
          placedOnStack?: boolean;
          captureTarget?: Position;
        };
        from = posObj.from;
        to = (posObj.to as Position | undefined) ?? (posObj as unknown as Position | undefined);
        placementCount = posObj.placementCount;
        placedOnStack = posObj.placedOnStack;
        captureTarget = posObj.captureTarget;
      } else {
        to = parsed as Position;
      }
    }

    if (!to) throw new Error('Move destination is required');

    const engineMove = {
      player: player.playerNumber,
      type: moveData.moveType as Move['type'],
      from,
      to,
      placementCount,
      placedOnStack,
      captureTarget,
      thinkTime: 0,
    } as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>;

    let result: RulesResult;
    if (moveData.moveType === 'recovery_slide') {
      // Older clients only send coordinates. Never choose the first payer
      // or free window for them. Current clients send player_move_by_id.
      const choices = this.gameEngine
        .getValidMoves(player.playerNumber)
        .filter(
          (m) =>
            m.type === 'recovery_slide' &&
            from &&
            m.from &&
            positionsEqual(m.from, from) &&
            positionsEqual(m.to, to)
        );
      if (choices.length !== 1) {
        throw new Error('Invalid or ambiguous recovery choice. Select the exact recovery move.');
      }
      result = await this.rulesFacade.applyMoveById(player.playerNumber, choices[0].id);
    } else if ((PASS_MOVE_TYPES as readonly MoveType[]).includes(moveData.moveType)) {
      // Never take the sender's word that there is nothing to do.
      const pass = this.gameEngine
        .getValidMoves(player.playerNumber)
        .find((m) => m.type === moveData.moveType);
      if (!pass) throw new Error('This step cannot be passed now');
      result = await this.rulesFacade.applyMoveById(player.playerNumber, pass.id);
    } else {
      result = await this.rulesFacade.applyMove(engineMove);
    }
    if (!result.success) {
      logger.warn('Engine rejected move', {
        gameId: this.gameId,
        userId,
        reason: result.error,
      });
      throw new Error(result.error || 'Invalid move');
    }

    await this.persistMove(userId, result);
    await this.broadcastUpdate(result);

    // Skip AI turn if game is over - prevents unnecessary processing after victory
    if (!result.gameResult) {
      await this.maybePerformAITurn();
    }

    return result;
  }

  public async handlePlayerMoveById(socket: AuthenticatedSocket, moveId: string): Promise<void> {
    const prisma = getDatabaseClient();
    if (!prisma) throw new Error('Database not available');
    if (!socket.userId) throw new Error('Socket not authenticated');

    const game = await prisma.game.findUnique({
      where: { id: this.gameId },
      select: { status: true },
    });
    if (!game) throw new Error('Game not found');
    if (game.status !== 'active') throw new Error('Game is not active');

    if (this.persistenceFailed) throw new GameSaveError();
    const currentState = this.gameEngine.getGameState();
    const userId = socket.userId;
    const player = currentState.players.find((p) => p.id === userId);
    if (!player) {
      // Check if user is a spectator
      if (currentState.spectators.includes(userId)) {
        throw new Error('Spectators cannot make moves');
      }
      throw new Error('Current user is not a player in this game');
    }

    const result = await this.rulesFacade.applyMoveById(player.playerNumber, moveId);
    if (!result.success) {
      logger.warn('Engine rejected move by id', {
        gameId: this.gameId,
        userId,
        moveId,
        reason: result.error,
      });
      throw new Error(result.error || 'Invalid move selection');
    }

    await this.persistMove(userId, result);
    await this.broadcastUpdate(result);

    // Skip AI turn if game is over - prevents unnecessary processing after victory
    if (!result.gameResult) {
      await this.maybePerformAITurn();
    }
  }

  /**
   * Handle a clean resignation initiated by a specific userId (for example
   * via the HTTP /games/:gameId/leave route when the game is active).
   * Returns null when nothing was done, and 'plays_on' when the others continue.
   */
  public async handlePlayerResignationByUserId(
    userId: string
  ): Promise<GameResult | 'plays_on' | null> {
    if (this.persistenceFailed) throw new GameSaveError();
    const currentState = this.gameEngine.getGameState();
    if (currentState.gameStatus !== 'active') {
      return null;
    }

    const player = currentState.players.find((p) => p.id === userId && p.type === 'human');
    if (!player || isBeatenSeat(currentState, player.playerNumber)) {
      return null;
    }
    if (playsOnAfterDeparture(currentState)) return this.playOnWithout(player.playerNumber);

    const engineResult = this.gameEngine.resignPlayer(player.playerNumber);
    if (!engineResult.success) return null;
    const updatedState = this.gameEngine.getGameState();

    await this.finishGameWithResult(updatedState, engineResult.gameResult);
    await this.broadcastUpdate(engineResult);

    return engineResult.gameResult;
  }

  /** RR-CANON-R185: remove this player's rings and let the others play on. */
  private async playOnWithout(playerNumber: number): Promise<GameResult | 'plays_on' | null> {
    const result = await this.gameEngine.playOnWithout(playerNumber);
    if (!result.success) return null;
    await this.publishDeparture(this.gameEngine.getGameState(), playerNumber, result);
    return result.gameResult ?? 'plays_on';
  }

  private async publishDeparture(
    state: GameState,
    playerNumber: number,
    result: PlayOnResult
  ): Promise<void> {
    // An open question about a computer that does not answer was put to one
    // player, perhaps this one. Ask that computer again, and if need be ask anew.
    if (this.pendingAI) {
      await this.saveOpponentDecision(this.pendingAI, 'retry');
      this.pendingAI = null;
      this.diagnosticsSnapshot.lastMoveTelemetry = null;
    }
    this.chooseAIHost(state);
    if (state.moveHistory.length === this.persistedMoveCount) {
      // Waits for the turn in progress. Saved now, so that a restart cannot lose it.
      try {
        await GamePersistenceService.saveInternalState(
          this.gameId,
          this.persistedMoveCount,
          this.gameEngine.getInternalStateForPersistence()
        );
      } catch (error) {
        this.failSave(error);
      }
    } else {
      this.cancelInFlightAIRequest('manual');
      const leaver = state.players.find((p) => p.playerNumber === playerNumber);
      await this.persistMove(leaver?.id ?? '', result);
    }
    await this.broadcastUpdate(result);
    if (!result.gameResult) this.queueAITurn();
  }

  /** Whether this player has left, but only once the turn in progress is complete. */
  isLeaving(playerNumber: number): boolean {
    return this.gameEngine.getPendingLeavers().includes(playerNumber);
  }

  /** The human who answers questions about the computer players: the first who has not left. */
  private chooseAIHost(state: GameState): void {
    if (!playsOnAfterDeparture(state)) return;
    const left = [...departedSeats(state), ...this.gameEngine.getPendingLeavers()];
    const host = state.players.find((p) => p.type === 'human' && !left.includes(p.playerNumber));
    if (host) this.aiHostId = host.id;
    else delete this.aiHostId;
  }

  /** Every player still in the game is a computer, because the people left or were beaten. */
  private onlyComputersPlay(): boolean {
    const state = this.gameEngine.getGameState();
    return (
      departedSeats(state).length > 0 &&
      state.players.every((p) => p.type === 'ai' || isBeatenSeat(state, p.playerNumber))
    );
  }

  /**
   * Computer turns run under the game lock and continue one after another. Run the
   * next one on its own when nobody may be made to wait for it: whoever just left,
   * and people who only watch the computers finish the game.
   */
  private queueAITurn(): void {
    void this.withLock(() => this.maybePerformAITurn()).catch((error: unknown) => {
      // The watchdog starts the turn again.
      logger.warn('Could not start the next computer turn', {
        gameId: this.gameId,
        error: error instanceof Error ? error.message : String(error),
      });
    });
  }

  /**
   * Handle game-level abandonment after a player's reconnect window has
   * expired while an opponent is connected. When awardWinToOpponent is true,
   * a remaining opponent is credited as the winner via
   * GameEngine.abandonPlayer, or with three or four players the others play
   * on. It is false only for unrated games of three or four from before the
   * others could play on, which end without a winner.
   */
  public async handleAbandonmentForDisconnectedPlayer(
    playerNumber: number,
    awardWinToOpponent: boolean
  ): Promise<GameResult | 'plays_on' | null> {
    if (this.persistenceFailed) throw new GameSaveError();
    const currentState = this.gameEngine.getGameState();
    if (currentState.gameStatus !== 'active') {
      return null;
    }

    if (!currentState.players.some((p) => p.playerNumber === playerNumber && p.type === 'human')) {
      return null;
    }
    if (isBeatenSeat(currentState, playerNumber)) return null;
    if (awardWinToOpponent && playsOnAfterDeparture(currentState))
      return this.playOnWithout(playerNumber);
    const engineResult = awardWinToOpponent
      ? this.gameEngine.abandonPlayer(playerNumber)
      : this.gameEngine.abandonGameAsDraw();
    if (!engineResult.success) return null;

    const updatedState = this.gameEngine.getGameState();

    await this.finishGameWithResult(updatedState, engineResult.gameResult);
    await this.broadcastUpdate(engineResult);

    return engineResult.gameResult;
  }

  private async persistMove(playerId: string, result: RulesResult): Promise<void> {
    const updatedState = this.gameEngine.getGameState();
    const pending = updatedState.moveHistory.slice(this.persistedMoveCount);
    if (pending.length) {
      try {
        const rows = await Promise.all(
          pending.map(async (move) => {
            // The initiating player's ID is authoritative for a swap, which changes seats.
            const actor = updatedState.players.find((p) => p.playerNumber === move.player);
            const id =
              move.type === 'swap_sides' || !actor
                ? playerId
                : actor.type === 'ai'
                  ? (await getOrCreateAIUser()).id
                  : actor.id;
            return { gameId: this.gameId, playerId: id, moveNumber: move.moveNumber, move };
          })
        );
        await GamePersistenceService.commitTurn(
          this.gameId,
          rows,
          updatedState,
          this.gameEngine.getInternalStateForPersistence(),
          [...this.localOpponents],
          result.gameResult,
          ...(this.restartClock ? [this.restartClock] : [])
        );
        this.restartClock = undefined;
        this.persistedMoveCount = updatedState.moveHistory.length;
        if (pending.some((move) => move.type === 'swap_sides')) this.refreshAISeats(updatedState);
      } catch (error) {
        // Never turn a write failure into a second AI move.
        this.failSave(error);
      }
    }

    if (result.gameResult) {
      if (pending.length) this.cancelInFlightAIRequest('game_terminated');
      else await this.finishGameWithResult(updatedState, result.gameResult);
    }
  }

  // Only terminations without a new move use this path. A move-driven
  // result is already durable when commitTurn returns.
  private async finishGameWithResult(state: GameState, gameResult: GameResult): Promise<void> {
    this.cancelInFlightAIRequest('game_terminated');
    const winnerPlayerNumber = gameResult.winner;
    let winnerId: string | null = null;

    if (winnerPlayerNumber !== undefined) {
      const winnerPlayer = state.players.find(
        (p) => p.playerNumber === winnerPlayerNumber && p.type === 'human'
      );
      winnerId = winnerPlayer?.id ?? null;
    }

    try {
      await GamePersistenceService.finishGame(
        this.gameId,
        winnerId,
        state,
        gameResult,
        ...(this.restartClock ? [this.restartClock] : [])
      );
      this.restartClock = undefined;
    } catch (error) {
      this.failSave(error);
    }
  }

  /**
   * Handle clock timeout result from GameEngine.
   * This is called when a player's clock expires - we need to persist
   * the game result and broadcast to all connected clients.
   */
  private async handleTimeoutResult(
    state: GameState,
    result: { success: boolean; gameResult?: GameResult }
  ): Promise<void> {
    if (this.sessionCancellationSource.token.isCanceled) return;
    const recorded = state.moveHistory[this.persistedMoveCount];
    if (result.success && recorded && playsOnAfterDeparture(state)) {
      logger.info('Player timed out', { gameId: this.gameId, player: recorded.player });
      try {
        await this.publishDeparture(state, recorded.player, result);
      } catch (err) {
        logger.error('Failed to handle timeout result', {
          gameId: this.gameId,
          error: err instanceof Error ? err.message : String(err),
        });
      }
      return;
    }
    if (!result.gameResult) {
      logger.warn('Timeout result missing gameResult', { gameId: this.gameId });
      return;
    }

    logger.info('Player timed out - ending game', {
      gameId: this.gameId,
      winner: result.gameResult.winner,
      reason: result.gameResult.reason,
    });

    try {
      await this.finishGameWithResult(state, result.gameResult);
      await this.broadcastUpdate(result as RulesResult);
    } catch (err) {
      logger.error('Failed to handle timeout result', {
        gameId: this.gameId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private async broadcastUpdate(
    result: RulesResult,
    decisionMeta?: DecisionAutoResolvedMeta | null
  ): Promise<void> {
    const updatedState = this.getGameState();

    if (result.gameResult) {
      this.finalResult = result.gameResult;
      this.io.to(this.gameId).emit('game_over', {
        type: 'game_over',
        data: {
          gameId: this.gameId,
          gameState: toClientState(updatedState),
          gameResult: result.gameResult,
        },
        timestamp: new Date().toISOString(),
      });

      // Update session status for game completion
      notifyPersonalLobbies(
        this.io,
        updatedState.players.filter((p) => p.type === 'human').map((p) => p.id)
      );
      this.recomputeSessionStatus(updatedState, result.gameResult);

      // Game is over – clear any pending decision-phase timeout.
      this.resetDecisionPhaseTimeout();

      // Game is over – stop the AI watchdog interval so it does not keep polling.
      if (this.aiWatchdogHandle) {
        clearInterval(this.aiWatchdogHandle);
        this.aiWatchdogHandle = null;
      }

      // Game is over – cancel any in-flight player choices so UI and
      // decision Promises don't linger past the terminal state.
      this.wsHandler?.cancelAllChoices();
    } else {
      // Broadcast state to all connected clients in the room
      // For active players, we include their valid moves
      // For spectators, validMoves is empty
      const room = this.io.sockets.adapter.rooms.get(this.gameId);
      if (room) {
        for (const socketId of room) {
          const socket = this.io.sockets.sockets.get(socketId) as AuthenticatedSocket | undefined;
          if (!socket) continue;

          const isPlayer = updatedState.players.some((p) => p.id === socket.userId);
          // Only send valid moves to the active player
          const isActivePlayer =
            updatedState.gameStatus === 'active' &&
            isPlayer &&
            updatedState.players.find((p) => p.id === socket.userId)?.playerNumber ===
              updatedState.currentPlayer;
          const validMoves = isActivePlayer
            ? this.gameEngine.getValidMoves(updatedState.currentPlayer)
            : [];

          const transportState = toClientState(updatedState);

          const aiFallback = this.getAIFallbackMeta();
          const payload = {
            type: 'game_update' as const,
            data: {
              gameId: this.gameId,
              gameState: transportState,
              validMoves,
              ...((decisionMeta || aiFallback) && {
                meta: {
                  ...(decisionMeta && {
                    diffSummary: {
                      decisionAutoResolved: decisionMeta,
                    },
                  }),
                  ...(aiFallback && { aiFallback }),
                },
              }),
            },
            timestamp: new Date().toISOString(),
          };

          sendGameState(socket, payload);
        }
      }

      // Update session status
      this.recomputeSessionStatus(updatedState);
      this.lastAITurnCheck = Date.now();

      // (Re)schedule decision-phase timeout based on the new state.
      this.scheduleDecisionPhaseTimeout(updatedState);

      // Best-effort analysis-mode position evaluation stream. This is gated
      // behind a feature flag so that operators can disable it entirely if
      // needed without affecting core gameplay.
      if (this.isAnalysisModeEnabled()) {
        void this.evaluateAndBroadcastPosition(updatedState);
      }
    }
  }

  /**
   * Check whether AI analysis mode (position evaluation streaming) is enabled
   * for this process.
   */
  private isAnalysisModeEnabled(): boolean {
    return !!config.featureFlags?.analysisMode?.enabled;
  }

  /**
   * Call the Python AI service to evaluate the current position for all
   * players and broadcast the result as a best-effort WebSocket event.
   *
   * Failures are logged but intentionally do not affect gameplay.
   */
  private async evaluateAndBroadcastPosition(state: GameState): Promise<void> {
    try {
      const aiClient = getAIServiceClient();
      const response = await aiClient.evaluatePositionMulti(state);
      if (this.sessionCancellationSource.token.isCanceled) {
        return;
      }

      const payload: PositionEvaluationPayload = {
        type: 'position_evaluation',
        data: {
          gameId: this.gameId,
          moveNumber: response.move_number,
          boardType: (response.board_type as GameState['boardType']) ?? state.boardType,
          perPlayer: response.per_player,
          engineProfile: response.engine_profile,
          evaluationScale: response.evaluation_scale,
        },
        timestamp: response.generated_at,
      };

      this.io.to(this.gameId).emit('position_evaluation', payload);
    } catch (err) {
      logger.warn('Failed to emit position evaluation', {
        gameId: this.gameId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  /**
   * Create a deterministic RNG for backend local AI decisions based on the
   * canonical GameState.rngSeed. This mirrors the seeding used by AIEngine so
   * that for a fixed rngSeed and game configuration, fallback and decision
   * phases are reproducible across runs.
   */
  private createLocalAIRng(state: GameState, playerNumber: number): LocalAIRng {
    const baseSeed = typeof state.rngSeed === 'number' ? state.rngSeed : 0;
    const mixed = (baseSeed ^ (playerNumber * 0x9e3779b1)) >>> 0;
    const rng = new SeededRNG(mixed);
    return () => rng.next();
  }

  private async saveOpponentDecision(
    pending: PendingOpponentDecision,
    action: 'offer' | 'local' | 'retry'
  ): Promise<void> {
    this.savingOpponentDecision = true;
    try {
      await GamePersistenceService.saveOpponentDecision(this.gameId, pending, action);
    } catch (error) {
      this.failSave(error);
    } finally {
      this.savingOpponentDecision = false;
    }
  }

  private async offerLocalOpponent(state: GameState, reason: string): Promise<boolean> {
    const player = state.players.find((p) => p.playerNumber === state.currentPlayer);
    if (player?.type !== 'ai' || !this.aiHostId || this.localOpponents.has(player.id)) return false;
    if (this.pendingAI || this.savingOpponentDecision) return true;
    const pending: PendingOpponentDecision = {
      checkpoint: state.moveHistory.length,
      playerId: player.id,
      offer: {
        offerId: randomUUID(),
        hostId: this.aiHostId,
        ...(this.calibrationGame && { retryOnly: true }),
        playerNumber: player.playerNumber,
        aiTier: player.aiProfile?.difficulty ?? player.aiDifficulty ?? 5,
        reason,
      },
    };
    await this.saveOpponentDecision(pending, 'offer');
    if (this.sessionCancellationSource.token.isCanceled) return true;
    this.pendingAI = pending;
    this.aiRequestState = idleAIRequest;
    await this.broadcastUpdate({ success: true });
    this.resetDecisionPhaseTimeout();
    return true;
  }

  /** Called under the game lock. Retry discards the old move. */
  public async respondToAIFallback(
    userId: string,
    offerId: string,
    action: 'local' | 'retry'
  ): Promise<boolean> {
    const state = this.gameEngine.getGameState();
    const pending = this.pendingAI;
    const offer = pending?.offer;
    const player = state.players.find((p) => p.playerNumber === state.currentPlayer);
    if (
      !pending ||
      !offer ||
      this.savingOpponentDecision ||
      this.persistenceFailed ||
      this.sessionCancellationSource.token.isCanceled ||
      pending.playerId !== player?.id ||
      pending.checkpoint !== state.moveHistory.length ||
      offer.offerId !== offerId ||
      (this.calibrationGame && action !== 'retry') ||
      userId !== this.aiHostId ||
      state.gameStatus !== 'active' ||
      player?.type !== 'ai' ||
      player.playerNumber !== offer.playerNumber
    )
      return false;
    await this.saveOpponentDecision(pending, action);
    if (this.sessionCancellationSource.token.isCanceled) return false;
    this.pendingAI = null;
    this.diagnosticsSnapshot.lastMoveTelemetry = null;
    if (action === 'local') {
      this.localOpponents.add(player.id);
      this.gameEngine.setLocalOpponent(player.id);
      globalAIEngine.createAIFromProfile(
        player.playerNumber,
        {
          difficulty: offer.aiTier,
          mode: 'local_heuristic',
        },
        this.gameId
      );
    }
    await this.broadcastUpdate({ success: true });
    await this.maybePerformAITurn();
    return true;
  }

  public async maybePerformAITurn(): Promise<void> {
    if (
      this.pendingAI ||
      this.savingOpponentDecision ||
      this.persistenceFailed ||
      this.sessionCancellationSource.token.isCanceled
    )
      return;
    try {
      const state = this.gameEngine.getGameState();
      if (state.gameStatus !== 'active') return;

      const currentPlayerNumber = state.currentPlayer;
      const currentPlayer = state.players.find((p) => p.playerNumber === currentPlayerNumber);

      if (!currentPlayer || currentPlayer.type !== 'ai') return;

      const localRng = this.createLocalAIRng(state, currentPlayerNumber);

      const level = currentPlayer.aiProfile?.difficulty ?? currentPlayer.aiDifficulty;
      const timeoutMs =
        aiMoveTimeoutMs(level, this.aiRequestTimeoutMs) + ((level ?? 0) >= 7 ? 5000 : 0);
      // Cancel any in-flight request from previous turn
      this.cancelInFlightAIRequest('manual');

      // Start new AI request lifecycle
      this.aiRequestState = markQueued(Date.now(), timeoutMs);

      let aiConfig = globalAIEngine.getAIConfig(currentPlayerNumber, this.gameId);
      if (!aiConfig) {
        const difficulty = currentPlayer.aiDifficulty ?? 5;
        globalAIEngine.createAI(currentPlayerNumber, difficulty, undefined, this.gameId);
        aiConfig = globalAIEngine.getAIConfig(currentPlayerNumber, this.gameId);
      }

      logger.info('Starting AI turn', {
        gameId: this.gameId,
        playerNumber: currentPlayerNumber,
        phase: state.currentPhase,
      });

      const controller = new AbortController();
      this.aiAbortController = controller;
      const turnToken = state.moveHistory.length;
      const isStale = () => {
        const now = this.gameEngine.getGameState();
        return (
          controller.signal.aborted ||
          this.aiAbortController !== controller ||
          now.gameStatus !== 'active' ||
          now.currentPlayer !== currentPlayerNumber ||
          now.moveHistory.length !== turnToken
        );
      };

      // Transition to in_flight
      this.aiRequestState = markInFlight(this.aiRequestState, Date.now(), timeoutMs);

      let result: RulesResult;
      let applied = false;
      let appliedMoveType: Move['type'] | undefined;

      try {
        if (
          (state.currentPhase === 'line_processing' ||
            state.currentPhase === 'territory_processing') &&
          (this.localOpponents.has(currentPlayer.id) ||
            this.gameEngine.getValidMoves(currentPlayerNumber).length === 1)
        ) {
          const decisionCandidates = this.gameEngine.getValidMoves(currentPlayerNumber);
          if (decisionCandidates.length === 0) {
            this.aiRequestState = idleAIRequest;
            this.aiAbortController = null;
            return;
          }

          const selected = globalAIEngine.chooseLocalMoveFromCandidates(
            currentPlayerNumber,
            state,
            decisionCandidates,
            localRng
          );

          if (!selected) {
            this.aiRequestState = idleAIRequest;
            this.aiAbortController = null;
            return;
          }

          const {
            id: _id,
            timestamp: _timestamp,
            moveNumber: _moveNumber,
            ...rest
          } = selected as Move;
          const engineMove = rest as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>;
          appliedMoveType = engineMove.type;

          result = await this.rulesFacade.applyMove(engineMove);
        } else {
          // Get AI move with timeout
          const aiMoveResult = await this.getAIMoveResultWithTimeout(
            currentPlayerNumber,
            state,
            timeoutMs,
            {
              token: this.sessionCancellationSource.token,
              signal: controller.signal,
            }
          );
          const aiMove = aiMoveResult.move;

          // Check if request was canceled during execution
          if (isStale()) {
            return;
          }

          if (
            aiMoveResult.telemetry.fallbackUsed &&
            (await this.offerLocalOpponent(
              state,
              aiMoveResult.telemetry.fallbackReason ?? 'service_unavailable'
            ))
          )
            return;
          if (!aiMove) {
            this.rememberAIMoveTelemetry(currentPlayerNumber, null, aiMoveResult.telemetry);
            await this.handleNoMoveFromService(currentPlayerNumber, state);
            return;
          }

          const { id: _id2, timestamp: _timestamp2, moveNumber: _moveNumber2, ...rest } = aiMove;
          const engineMove = rest as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>;
          appliedMoveType = engineMove.type;
          this.rememberAIMoveTelemetry(
            currentPlayerNumber,
            appliedMoveType,
            aiMoveResult.telemetry
          );

          result = await this.rulesFacade.applyMove(engineMove);
        }

        if (!result.success) {
          logger.warn('Engine rejected AI move', {
            gameId: this.gameId,
            playerNumber: currentPlayerNumber,
            reason: result.error,
          });
          await this.handleServiceMoveRejected(currentPlayerNumber, state, result.error);
          return;
        }

        applied = true;
        // Mark completed
        this.aiRequestState = markCompleted(this.aiRequestState);
        getMetricsService().recordAITurnRequestTerminal('completed');

        // Persist AI move
        await this.persistAIMove(currentPlayerNumber, appliedMoveType, result);

        // Update diagnostics
        this.updateDiagnostics(currentPlayerNumber);

        // Broadcast update
        await this.broadcastUpdate(result);

        logger.info('AI move processed and applied', {
          gameId: this.gameId,
          playerNumber: currentPlayerNumber,
          moveType: appliedMoveType,
          aiMoveTelemetry: this.diagnosticsSnapshot.lastMoveTelemetry,
          aiDiagnostics: this.diagnosticsSnapshot,
        });

        // Skip AI turn if game is over - prevents delay before victory modal
        if (result.gameResult) {
          logger.info('Game ended after AI move, skipping further AI processing', {
            gameId: this.gameId,
            gameResult: result.gameResult,
          });
          return;
        }

        // Recursively check for next AI turn
        if (this.onlyComputersPlay()) this.queueAITurn();
        else await this.maybePerformAITurn();
      } catch (error) {
        if (applied) throw error;
        if (this.persistenceFailed || isStale() || this.sessionCancellationSource.token.isCanceled)
          return;
        // Check if this was a timeout
        if (
          isDeadlineExceeded(this.aiRequestState) ||
          (error as { isTimeout?: boolean } | null)?.isTimeout
        ) {
          controller.abort();
          this.aiRequestState = markTimedOut(this.aiRequestState);
          getMetricsService().recordAITurnRequestTerminal('timed_out');
          getMetricsService().recordAIFallback('timeout');

          // After markTimedOut, aiRequestState.kind is 'timed_out' which has durationMs
          const timedOutState = this.aiRequestState as { kind: 'timed_out'; durationMs: number };
          logger.warn('AI request timed out', {
            gameId: this.gameId,
            playerNumber: currentPlayerNumber,
            durationMs: timedOutState.durationMs,
          });

          if (await this.offerLocalOpponent(state, 'timeout')) return;
          // Try local fallback after timeout
          await this.handleNoMoveFromService(currentPlayerNumber, state);
        } else {
          // Some other error - extract aiErrorType if available from error object
          const errorObj = error as { aiErrorType?: string } | null;
          const errorType = errorObj?.aiErrorType ?? 'unknown';
          this.aiRequestState = markFailed(
            'AI_SERVICE_ERROR',
            errorType,
            this.aiRequestState,
            Date.now()
          );

          getMetricsService().recordAITurnRequestTerminal('failed', 'AI_SERVICE_ERROR', errorType);

          logger.error('AI turn failed', {
            gameId: this.gameId,
            playerNumber: currentPlayerNumber,
            error: error instanceof Error ? error.message : String(error),
          });

          if (await this.offerLocalOpponent(state, errorType)) return;
          // Try local fallback after error
          await this.handleNoMoveFromService(currentPlayerNumber, state);
        }
      } finally {
        if (this.aiAbortController === controller) this.aiAbortController = null;
      }
    } catch (error) {
      logger.error('Error during AI turn', {
        gameId: this.gameId,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /**
   * Get AI move with timeout.
   *
   * This wraps the AI engine call in the shared runWithTimeout helper so that
   * the timeout semantics are centralized alongside other Tier 3 async flows.
   * The state machine still owns the authoritative view of deadlines via
   * aiRequestState.deadlineAt; on timeout we surface a synthetic error and
   * let the caller map it to the explicit `timed_out` terminal state using
   * the existing isDeadlineExceeded/markTimedOut logic.
   */
  private async getAIMoveResultWithTimeout(
    playerNumber: number,
    state: GameState,
    timeoutMs: number,
    options?: AIServiceRequestOptions
  ): Promise<AIMoveResult> {
    const result = await runWithTimeout(
      async () => {
        const telemetryCapableEngine = globalAIEngine as typeof globalAIEngine & {
          getAIMoveWithTelemetry?: (
            playerNumber: number,
            gameState: GameState,
            rng?: undefined,
            options?: AIServiceRequestOptions
          ) => Promise<AIMoveResult>;
        };

        if (typeof telemetryCapableEngine.getAIMoveWithTelemetry === 'function') {
          return telemetryCapableEngine.getAIMoveWithTelemetry(
            playerNumber,
            state,
            undefined,
            options
          );
        }

        const move = await globalAIEngine.getAIMove(playerNumber, state, undefined, options);

        return {
          move,
          telemetry: this.buildLegacyAIMoveTelemetry(playerNumber, state),
        };
      },
      {
        timeoutMs,
        ...(options?.token && { token: options.token }),
      }
    );

    if (result.kind === 'ok') {
      return (
        result.value ?? {
          move: null,
          telemetry: this.buildLegacyAIMoveTelemetry(playerNumber, state),
        }
      );
    }

    if (result.kind === 'timeout') {
      const error: Error & { isTimeout?: boolean } = new Error('AI request timeout');
      // Mark as a timeout-specific error so future callers that choose to
      // inspect the error object (for example metrics) can distinguish it
      // from generic failures, even though GameSession currently relies on
      // the state-machine deadline for timeout detection.
      error.isTimeout = true;
      throw error;
    }

    if (result.kind === 'canceled') {
      const error: Error & { cancellationReason?: unknown } = new Error('AI request canceled');
      error.cancellationReason = result.cancellationReason;
      throw error;
    }

    // Exhaustiveness guard – TimedOperationOutcome is a closed union. If we
    // land here, the helper's API has changed and this method should be
    // updated accordingly.
    throw new Error('Unhandled TimedOperationResult outcome in getAIMoveResultWithTimeout');
  }

  /**
   * Handle when service returns a move that's rejected by rules engine
   */
  private async handleServiceMoveRejected(
    playerNumber: number,
    state: GameState,
    error: string | undefined
  ): Promise<void> {
    if (await this.offerLocalOpponent(state, 'move_rejected')) return;
    logger.warn('Service move rejected by rules engine, trying fallback', {
      gameId: this.gameId,
      playerNumber,
      error,
    });

    // Transition to fallback_local
    this.aiRequestState = markFallbackLocal(this.aiRequestState);
    getMetricsService().recordAIFallback('move_rejected');

    // Try local fallback using a deterministic RNG derived from the
    // canonical GameState.rngSeed so fallback behaviour is reproducible.
    const fallbackRng = this.createLocalAIRng(state, playerNumber);
    const fallbackMove = globalAIEngine.getLocalFallbackMove(playerNumber, state, fallbackRng);

    if (fallbackMove) {
      const result = await this.rulesFacade.applyMove(fallbackMove);

      if (result.success) {
        this.rememberAIMoveTelemetry(
          playerNumber,
          fallbackMove.type,
          this.buildSyntheticFallbackTelemetry(
            playerNumber,
            state,
            'move_rejected',
            'local_heuristic'
          )
        );
        this.aiRequestState = markCompleted(this.aiRequestState);
        getMetricsService().recordAITurnRequestTerminal('completed');

        await this.persistAIMove(playerNumber, fallbackMove.type, result);
        await this.broadcastUpdate(result);

        // Skip AI turn if game is over
        if (!result.gameResult) {
          await this.maybePerformAITurn();
        }
      } else {
        // Both service and fallback failed
        await this.handleAIFatalFailure(playerNumber, 'Fallback move also rejected');
      }
    } else {
      await this.handleAIFatalFailure(playerNumber, 'No fallback move available');
    }
  }

  /**
   * Handle when service returns no move
   */
  private async handleNoMoveFromService(playerNumber: number, state: GameState): Promise<void> {
    if (await this.offerLocalOpponent(state, 'no_move')) return;
    logger.warn('No move from AI service, trying fallback', {
      gameId: this.gameId,
      playerNumber,
    });

    // Transition to fallback_local
    this.aiRequestState = markFallbackLocal(this.aiRequestState);
    getMetricsService().recordAIFallback('no_move');

    // Try local fallback using a deterministic RNG derived from the
    // canonical GameState.rngSeed so fallback behaviour is reproducible.
    const fallbackRng = this.createLocalAIRng(state, playerNumber);
    const fallbackMove = globalAIEngine.getLocalFallbackMove(playerNumber, state, fallbackRng);

    if (fallbackMove) {
      const result = await this.rulesFacade.applyMove(fallbackMove);

      if (result.success) {
        this.rememberAIMoveTelemetry(
          playerNumber,
          fallbackMove.type,
          this.buildSyntheticFallbackTelemetry(playerNumber, state, 'no_move', 'local_heuristic')
        );
        this.aiRequestState = markCompleted(this.aiRequestState);
        getMetricsService().recordAITurnRequestTerminal('completed');

        await this.persistAIMove(playerNumber, fallbackMove.type, result);
        await this.broadcastUpdate(result);

        // Skip AI turn if game is over
        if (!result.gameResult) {
          await this.maybePerformAITurn();
        }
      } else {
        await this.handleAIFatalFailure(playerNumber, 'Fallback move rejected');
      }
    } else {
      await this.handleAIFatalFailure(playerNumber, 'No fallback move available');
    }
  }

  /**
   * Handle fatal AI failure (both service and fallback failed)
   *
   * As a last resort, tries to apply any valid move to prevent the game from stalling.
   */
  private async handleAIFatalFailure(playerNumber: number, reason: string): Promise<void> {
    this.aiRequestState = markFailed(
      'AI_SERVICE_OVERLOADED',
      'both_service_and_fallback_failed',
      this.aiRequestState,
      Date.now()
    );

    getMetricsService().recordAITurnRequestTerminal(
      'failed',
      'AI_SERVICE_OVERLOADED',
      'both_service_and_fallback_failed'
    );

    logger.error('AI fatal failure - both service and fallback failed', {
      gameId: this.gameId,
      playerNumber,
      reason,
    });

    // Update diagnostics
    this.updateDiagnostics(playerNumber);

    // Last resort recovery: pick the first valid move and apply it
    // This prevents the game from stalling indefinitely when AI fails
    try {
      const validMoves = this.gameEngine.getValidMoves(playerNumber);
      if (validMoves.length > 0) {
        const emergencyMove = validMoves[0];
        logger.warn('AI fatal failure recovery: applying first valid move', {
          gameId: this.gameId,
          playerNumber,
          moveType: emergencyMove.type,
        });

        const result = await this.rulesFacade.applyMove(emergencyMove);
        if (result.success) {
          this.rememberAIMoveTelemetry(
            playerNumber,
            emergencyMove.type,
            this.buildSyntheticFallbackTelemetry(
              playerNumber,
              this.gameEngine.getGameState(),
              'both_service_and_fallback_failed',
              'emergency_first_valid_move'
            )
          );
          await this.persistAIMove(playerNumber, emergencyMove.type, result);
          await this.broadcastUpdate(result);

          // Skip AI turn if game is over
          if (!result.gameResult) {
            await this.maybePerformAITurn();
          }
        } else {
          logger.error('AI fatal failure recovery move rejected', {
            gameId: this.gameId,
            playerNumber,
            error: result.error,
          });
        }
      } else {
        logger.error('AI fatal failure: no valid moves available for recovery', {
          gameId: this.gameId,
          playerNumber,
        });
      }
    } catch (recoveryError) {
      logger.error('AI fatal failure recovery failed', {
        gameId: this.gameId,
        playerNumber,
        error: recoveryError instanceof Error ? recoveryError.message : String(recoveryError),
      });
    }
  }

  /**
   * Player-facing downgrade notice for the latest AI move, or null when that
   * move was served by the engine its level promises.
   */
  public getAIFallbackMeta(): AIFallbackMeta | null {
    if (this.pendingAI) return this.pendingAI.offer;
    return toAIFallbackMeta(this.diagnosticsSnapshot.lastMoveTelemetry);
  }

  private rememberAIMoveTelemetry(
    playerNumber: number,
    moveType: MoveType | null,
    telemetry: AIMoveTelemetry | SessionAIMoveTelemetry
  ): void {
    const snapshot: SessionAIMoveTelemetry =
      'recordedAt' in telemetry
        ? { ...telemetry, playerNumber, moveType }
        : {
            playerNumber,
            moveType,
            source: telemetry.source,
            aiTier: telemetry.aiTier,
            aiType: telemetry.aiType,
            modelVersion: telemetry.modelVersion,
            modelPath: telemetry.modelPath,
            modelSha256: telemetry.modelSha256 ?? null,
            latencyMs: telemetry.latencyMs,
            fallbackUsed: telemetry.fallbackUsed,
            fallbackReason: telemetry.fallbackReason,
            recordedAt: new Date().toISOString(),
          };

    this.diagnosticsSnapshot = {
      ...this.diagnosticsSnapshot,
      lastMoveTelemetry: snapshot,
    };
  }

  private buildLegacyAIMoveTelemetry(playerNumber: number, state: GameState): AIMoveTelemetry {
    const config = globalAIEngine.getAIConfig(playerNumber, this.gameId);
    const aiPlayer = state.players.find((player) => player.playerNumber === playerNumber);

    return {
      modelVersion: null,
      modelPath: null,
      aiTier: config?.difficulty ?? aiPlayer?.aiProfile?.difficulty ?? aiPlayer?.aiDifficulty ?? 0,
      latencyMs: this.getCurrentAIRequestLatencyMs(),
      fallbackUsed: false,
      fallbackReason: null,
      aiType: String(config?.aiType ?? aiPlayer?.aiProfile?.aiType ?? 'unknown'),
      source: 'python_service',
    };
  }

  private buildSyntheticFallbackTelemetry(
    playerNumber: number,
    state: GameState,
    fallbackReason: string | null,
    source: SessionAIMoveTelemetrySource,
    fallbackUsed: boolean = true
  ): SessionAIMoveTelemetry {
    const config = globalAIEngine.getAIConfig(playerNumber, this.gameId);
    const aiPlayer = state.players.find((player) => player.playerNumber === playerNumber);
    const aiTier =
      config?.difficulty ?? aiPlayer?.aiProfile?.difficulty ?? aiPlayer?.aiDifficulty ?? 0;
    const aiType = String(config?.aiType ?? aiPlayer?.aiProfile?.aiType ?? 'unknown');

    return {
      playerNumber,
      moveType: null,
      source,
      aiTier,
      aiType,
      modelVersion: null,
      modelPath: null,
      latencyMs: this.getCurrentAIRequestLatencyMs(),
      fallbackUsed,
      fallbackReason,
      recordedAt: new Date().toISOString(),
    };
  }

  private getCurrentAIRequestLatencyMs(now: number = Date.now()): number {
    switch (this.aiRequestState.kind) {
      case 'queued':
      case 'in_flight':
      case 'fallback_local':
        return Math.max(0, now - this.aiRequestState.requestedAt);
      case 'completed':
        return this.aiRequestState.latencyMs ?? 0;
      case 'timed_out':
      case 'failed':
      case 'canceled':
        return this.aiRequestState.durationMs ?? 0;
      case 'idle':
      default:
        return 0;
    }
  }

  /**
   * Persist AI move to database using GamePersistenceService
   */
  private async persistAIMove(
    _playerNumber: number,
    _moveType: Move['type'] | undefined,
    result: RulesResult
  ): Promise<void> {
    try {
      const aiUser = await getOrCreateAIUser();
      await this.persistMove(aiUser.id, result);
    } catch (error) {
      this.failSave(error);
    }
  }
  /**
   * Cancel any in-flight AI request
   */
  cancelInFlightAIRequest(reason: AIRequestCancelReason): void {
    if (isCancelable(this.aiRequestState)) {
      this.aiRequestState = markCanceled(reason, this.aiRequestState);

      getMetricsService().recordAITurnRequestTerminal('canceled', 'none', reason);

      if (this.aiAbortController) {
        this.aiAbortController.abort();
        this.aiAbortController = null;
      }

      logger.info('AI request canceled', {
        gameId: this.gameId,
        reason,
      });
    }
  }

  /** Stop local work immediately. Save a running human balance only after
   * in-flight writes finish. Downtime costs neither player any time. */
  suspendForRestart(): (() => Promise<void>) | undefined {
    const clock = this.gameEngine?.runningHumanClock();
    this.stopLocalWork('session_cleanup');
    if (!clock || this.fixtureMetadata) return;
    return async () => {
      if (
        this.persistenceFailed ||
        this.finalResult ||
        this.persistedMoveCount !== clock.checkpoint
      )
        return;
      const state = this.gameEngine.getGameState();
      if (state.gameStatus !== 'active' || state.moveHistory.length !== clock.checkpoint) return;
      await GamePersistenceService.saveRestartClock(this.gameId, state, clock, this.restartClock);
    };
  }

  private stopLocalWork(reason: AIRequestCancelReason): void {
    // Cooperatively cancel any session-scoped async work (e.g. AI turns)
    // before updating local state machines and timers.
    this.sessionCancellationSource.cancel(reason);
    this.gameEngine?.stopClocks?.();

    // Cancel any in-flight AI request
    this.cancelInFlightAIRequest(reason);

    // Clear any active decision-phase timeout timers so that no further
    // auto-resolution or warning events fire after session termination.
    this.resetDecisionPhaseTimeout();

    // Cancel any in-flight player choices so pending WebSocket timers and
    // decision Promises do not linger after session teardown/suspension.
    this.wsHandler?.cancelAllChoices?.();

    // Clear the AI watchdog interval to prevent timer leaks
    if (this.aiWatchdogHandle) {
      clearInterval(this.aiWatchdogHandle);
      this.aiWatchdogHandle = null;
    }

    // Drop this game's AI seats from the shared engine (they are keyed by
    // game id, so nothing else is affected).
    globalAIEngine.clearGame(this.gameId);
  }

  /**
   * Terminate the session and cancel any pending operations
   */
  terminate(reason: AIRequestCancelReason = 'session_cleanup'): void {
    this.stopLocalWork(reason);
    // An invalid checkpoint can abort initialization before there is an
    // engine. Cleanup must preserve the original error.
    const state = this.gameEngine?.getGameState?.();
    if (state?.gameStatus === 'active') {
      // Mark as abnormal termination
      getMetricsService().recordGameSessionStatusTransition(
        this.sessionStatus?.kind ?? 'active_turn',
        'abandoned'
      );
      getMetricsService().recordAbnormalTermination(reason);
    }

    logger.info('GameSession terminated', {
      gameId: this.gameId,
      reason,
    });
  }

  // ===================
  // Decision Phase Timeout API
  // ===================

  /**
   * Get remaining time for current decision phase timeout.
   * Returns null if no timeout is active.
   */
  getDecisionPhaseRemainingMs(): number | null {
    if (this.decisionTimeoutDeadlineMs == null) {
      return null;
    }
    const remaining = this.decisionTimeoutDeadlineMs - Date.now();
    return remaining > 0 ? remaining : 0;
  }

  /**
   * Reset/clear the current decision phase timeout.
   */
  resetDecisionPhaseTimeout(): void {
    this.decisionTimeoutGeneration++;
    this.decisionTimeoutMoveCount = undefined;
    if (this.decisionTimeoutWarningHandle) {
      clearTimeout(this.decisionTimeoutWarningHandle);
      this.decisionTimeoutWarningHandle = null;
    }
    if (this.decisionTimeoutHandle) {
      clearTimeout(this.decisionTimeoutHandle);
      this.decisionTimeoutHandle = null;
    }

    this.decisionTimeoutDeadlineMs = null;
    this.decisionTimeoutPhase = null;
    this.decisionTimeoutPlayer = null;
    this.decisionTimeoutChoiceType = null;
    this.decisionTimeoutChoiceKind = null;
  }

  /**
   * Inspect the latest GameState and (re)schedule decision-phase timeout
   * timers when the active player is a human and the phase exposes
   * canonical decision moves.
   */
  private scheduleDecisionPhaseTimeout(state: GameState): void {
    // Always clear any previous timers first.
    this.resetDecisionPhaseTimeout();

    if (state.gameStatus !== 'active') {
      return;
    }

    const phase = state.currentPhase;
    const timeoutPhase = mapPhaseToTimeoutPhase(phase);
    if (!timeoutPhase) {
      return;
    }

    const currentPlayerNumber = state.currentPlayer;
    const currentPlayer = state.players.find((p) => p.playerNumber === currentPlayerNumber);
    if (!currentPlayer || currentPlayer.type !== 'human') {
      return;
    }

    const allMoves = this.gameEngine.getValidMoves(currentPlayerNumber);

    const classification = classifyDecisionSurface(phase, allMoves);
    if (!classification) {
      return;
    }

    const { choiceType, choiceKind } = classification;

    const now = Date.now();
    // Use fixture timeout override if available (for E2E testing), otherwise use global config
    const timeoutMs =
      this.fixtureMetadata?.shortTimeoutMs ?? config.decisionPhaseTimeouts.defaultTimeoutMs;
    const warningBeforeMs =
      this.fixtureMetadata?.shortWarningBeforeMs ??
      config.decisionPhaseTimeouts.warningBeforeTimeoutMs;

    const generation = this.decisionTimeoutGeneration;
    this.decisionTimeoutMoveCount = state.moveHistory?.length;
    this.decisionTimeoutDeadlineMs = now + timeoutMs;
    this.decisionTimeoutPhase = phase;
    this.decisionTimeoutPlayer = currentPlayerNumber;
    this.decisionTimeoutChoiceType = choiceType;
    this.decisionTimeoutChoiceKind = choiceKind;

    const warningDelay = timeoutMs - warningBeforeMs;

    if (warningDelay > 0) {
      this.decisionTimeoutWarningHandle = setTimeout(() => {
        if (generation === this.decisionTimeoutGeneration) this.emitDecisionPhaseTimeoutWarning();
      }, warningDelay);
    }

    this.decisionTimeoutHandle = setTimeout(() => {
      void this.handleDecisionPhaseTimedOut(generation);
    }, timeoutMs);

    logger.info('Scheduled decision phase timeout', {
      gameId: this.gameId,
      playerNumber: currentPlayerNumber,
      phase,
      timeoutMs,
      warningBeforeMs,
      fixtureOverride: !!this.fixtureMetadata?.shortTimeoutMs,
    });
  }

  /**
   * Emit a warning event shortly before the decision timeout elapses.
   */
  private emitDecisionPhaseTimeoutWarning(): void {
    if (
      this.wsHandler?.getPendingCount?.() ||
      this.decisionTimeoutDeadlineMs == null ||
      this.decisionTimeoutPlayer == null ||
      !this.decisionTimeoutPhase
    ) {
      return;
    }

    const timeoutPhase = mapPhaseToTimeoutPhase(this.decisionTimeoutPhase);
    if (!timeoutPhase) {
      return;
    }

    const remainingMs = Math.max(0, this.decisionTimeoutDeadlineMs - Date.now());

    const payload: DecisionPhaseTimeoutWarningPayload = {
      type: 'decision_phase_timeout_warning',
      data: {
        gameId: this.gameId,
        playerNumber: this.decisionTimeoutPlayer,
        phase: timeoutPhase,
        remainingMs,
      },
      timestamp: new Date().toISOString(),
    };

    this.io.to(this.gameId).emit('decision_phase_timeout_warning', payload);

    logger.info('Emitted decision phase timeout warning', {
      gameId: this.gameId,
      playerNumber: this.decisionTimeoutPlayer,
      phase: timeoutPhase,
      remainingMs,
    });
  }

  /**
   * Handle an expired decision-phase timeout by auto-selecting a canonical
   * Move for the active human player, applying it, persisting it, emitting
   * timeout events, and broadcasting an update with decisionAutoResolved
   * metadata attached.
   *
   * Selection MUST be deterministic across hosts. To avoid depending on
   * incidental getValidMoves() ordering, we derive a stable sort key from
   * geometric fields on the candidate Moves (lines, regions, stacks, or
   * capture geometry) and then pick the lexicographically-smallest
   * candidate. This keeps auto-resolution behaviour reproducible and
   * aligned with orchestrator traces (see P18.3-1 §3.1.2 / §6.4).
   */
  private async handleDecisionPhaseTimedOut(
    generation = this.decisionTimeoutGeneration
  ): Promise<void> {
    const phase = this.decisionTimeoutPhase;
    const player = this.decisionTimeoutPlayer;
    const choiceType = this.decisionTimeoutChoiceType;
    const choiceKind = this.decisionTimeoutChoiceKind;
    const stale = () =>
      generation !== this.decisionTimeoutGeneration ||
      this.persistenceFailed ||
      this.sessionCancellationSource.token.isCanceled;
    if (stale() || phase == null || player == null || !choiceType || !choiceKind) return;

    // A nested WebSocket prompt has an announced default and deadline of its
    // own. Wait for the enclosing move to complete or abort before deciding.
    const retry = () => {
      if (stale()) return;
      this.decisionTimeoutHandle = setTimeout(() => {
        void this.handleDecisionPhaseTimedOut(generation);
      }, 1000);
    };
    let entered = false;
    try {
      if (this.wsHandler?.getPendingCount?.()) return retry();
      await this.withLock(async () => {
        entered = true;
        if (stale()) return;
        if (this.wsHandler?.getPendingCount?.()) return retry();
        const count = this.decisionTimeoutMoveCount;
        this.resetDecisionPhaseTimeout();
        await this.handleDecisionPhaseTimedOutLocked(phase, player, choiceType, choiceKind, count);
      });
    } catch (error) {
      // Timer callbacks have no request to catch their rejection. Only a
      // failure *before* lock entry can be retried without repeating a move.
      logger.error('Decision timeout failed', {
        gameId: this.gameId,
        entered,
        error: error instanceof Error ? error.message : String(error),
      });
      if (!entered) retry();
    }
  }

  /**
   * Lock-protected implementation of decision phase timeout handling.
   * Called by handleDecisionPhaseTimedOut after acquiring the game lock.
   */
  private async handleDecisionPhaseTimedOutLocked(
    phaseSnapshot: GamePhase,
    playerSnapshot: number,
    choiceTypeSnapshot: PlayerChoiceType,
    choiceKindSnapshot: DecisionAutoResolvedMeta['choiceKind'],
    expectedMoveCount: number | undefined
  ): Promise<void> {
    const state = this.gameEngine.getGameState();
    if (expectedMoveCount !== undefined && expectedMoveCount !== state.moveHistory?.length) return;
    if (state.gameStatus !== 'active') {
      return;
    }

    if (state.currentPlayer !== playerSnapshot) {
      return;
    }

    if (state.currentPhase !== phaseSnapshot) {
      return;
    }

    const timeoutPhase = mapPhaseToTimeoutPhase(state.currentPhase);
    if (!timeoutPhase) {
      return;
    }

    const currentPlayer = state.players.find((p) => p.playerNumber === playerSnapshot);
    if (!currentPlayer || currentPlayer.type !== 'human') {
      return;
    }

    const allMoves = this.gameEngine.getValidMoves(playerSnapshot);
    const classification = classifyDecisionSurface(state.currentPhase, allMoves);
    if (!classification) {
      return;
    }

    const selected = selectTimeoutMove(allMoves, classification.candidateTypes);
    if (!selected) {
      return;
    }

    // Record a move rejection signal for a human decision that timed out and
    // was auto-resolved by the host rather than explicitly chosen by the
    // player. This feeds the ringrift_moves_rejected_total metric used by
    // the Rules Correctness dashboard.
    getMetricsService().recordMoveRejected('decision_timeout_auto_rejected');

    // Applying one decision may also resolve later choices. Only the first new
    // move belongs to this deadline.
    const decisionIndex = state.moveHistory.length;
    let result: RulesResult;
    try {
      result = await this.rulesFacade.applyMoveById(playerSnapshot, selected.id);
    } catch (err) {
      logger.error('Failed to apply auto-resolved decision move', {
        gameId: this.gameId,
        playerNumber: playerSnapshot,
        moveId: selected.id,
        error: err instanceof Error ? err.message : String(err),
      });
      return;
    }

    if (!result.success) {
      logger.warn('Engine rejected auto-resolved decision move', {
        gameId: this.gameId,
        playerNumber: playerSnapshot,
        moveId: selected.id,
        reason: result.error,
      });
      return;
    }

    const updatedState = this.gameEngine.getGameState();
    const decisionMove = updatedState.moveHistory[decisionIndex];
    const player = updatedState.players.find((p) => p.playerNumber === playerSnapshot);

    const decisionMeta: DecisionAutoResolvedMeta = {
      choiceType: choiceTypeSnapshot,
      choiceKind: choiceKindSnapshot,
      actingPlayerNumber: playerSnapshot,
      resolvedMoveId: selected.id,
      reason: 'timeout',
    };

    if (decisionMove) {
      // Attach decision auto-resolve metadata directly to the canonical Move
      // so that GamePersistenceService.serializeMoveData can persist it into
      // moveData.decisionAutoResolved for later history reconstruction.
      (decisionMove as MoveWithAutoResolveMeta).decisionAutoResolved = decisionMeta;
    }

    if (updatedState.moveHistory.length > 0 && player) {
      // Persist as a normal human move attributed to the player.
      await this.persistMove(player.id, result);
    }

    const timeoutPayload: DecisionPhaseTimedOutPayload = {
      type: 'decision_phase_timed_out',
      data: {
        gameId: this.gameId,
        playerNumber: playerSnapshot,
        phase: timeoutPhase,
        autoSelectedMoveId: selected.id,
        reason: `Decision timeout: auto-selected ${selected.type}`,
      },
      timestamp: new Date().toISOString(),
    };

    this.io.to(this.gameId).emit('decision_phase_timed_out', timeoutPayload);

    await this.broadcastUpdate(result, decisionMeta);

    logger.info('Auto-resolved decision phase after timeout', {
      gameId: this.gameId,
      playerNumber: playerSnapshot,
      phase: timeoutPhase,
      moveId: selected.id,
    });

    // After an auto-resolved human move, AI may need to act next (if game isn't over)
    if (!result.gameResult) {
      await this.maybePerformAITurn();
    }
  }

  /**
   * Start the AI watchdog timer that periodically checks for stalled AI turns.
   * This helps recover from cases where the AI turn logic silently fails.
   */
  private startAIWatchdog(): void {
    // Clear any existing watchdog
    if (this.aiWatchdogHandle) {
      clearInterval(this.aiWatchdogHandle);
    }

    // Check every 10 seconds for stalled AI turns
    this.aiWatchdogHandle = setInterval(() => {
      void this.checkAIWatchdog();
    }, 10000);
    // Don't keep the process alive for the watchdog (unref absent under Jest fake timers)
    this.aiWatchdogHandle.unref?.();

    this.lastAITurnCheck = Date.now();
  }

  /**
   * Check if an AI turn appears to be stalled and trigger recovery if needed.
   */
  private async checkAIWatchdog(): Promise<void> {
    if (
      this.pendingAI ||
      this.savingOpponentDecision ||
      this.persistenceFailed ||
      this.sessionCancellationSource.token.isCanceled
    ) {
      // Time spent waiting for a person (or storing their decision) isn't a stalled search.
      this.lastAITurnCheck = Date.now();
      return;
    }
    try {
      const state = this.gameEngine.getGameState();
      if (state.gameStatus !== 'active') {
        return;
      }

      const currentPlayer = state.players.find((p) => p.playerNumber === state.currentPlayer);
      if (!currentPlayer || currentPlayer.type !== 'ai') {
        // Not an AI turn - reset the check timer
        this.lastAITurnCheck = Date.now();
        return;
      }

      // Check if AI turn has been going for too long (15+ seconds without activity)
      const now = Date.now();
      const requestActive = Boolean(this.aiRequestState && isCancelable(this.aiRequestState));
      const aiRequestAge = now - this.lastAITurnCheck;

      // If no AI request is currently in flight (idle or terminal state from a prior turn)
      // and it has been >15s since turn activity, recover under the game lock.
      const isStalled = !requestActive && aiRequestAge > 15000;

      if (isStalled) {
        logger.warn('[AI Watchdog] AI turn appears stalled, triggering maybePerformAITurn', {
          gameId: this.gameId,
          playerNumber: state.currentPlayer,
          phase: state.currentPhase,
          aiRequestAge,
          aiRequestKind: this.aiRequestState?.kind,
        });

        this.lastAITurnCheck = now;
        await this.withLock(async () => {
          if (
            this.pendingAI ||
            this.savingOpponentDecision ||
            this.persistenceFailed ||
            this.sessionCancellationSource.token.isCanceled
          ) {
            return;
          }
          const lockedState = this.gameEngine.getGameState();
          if (lockedState.gameStatus !== 'active') return;
          const lockedPlayer = lockedState.players.find(
            (p) => p.playerNumber === lockedState.currentPlayer
          );
          if (!lockedPlayer || lockedPlayer.type !== 'ai') return;
          if (this.aiRequestState && isCancelable(this.aiRequestState)) return;
          await this.maybePerformAITurn();
        });
      }
    } catch (err) {
      logger.error('[AI Watchdog] Error checking AI turn status', {
        gameId: this.gameId,
        error: (err as Error).message,
      });
    }
  }
}
