/**
 * AI Engine - Manages AI Players and Move Selection
 * Delegates to Python AI microservice for move generation
 */

import { servedModel } from '../../services/servedModel';
import {
  GameState,
  Move,
  AIProfile,
  AITacticType,
  AIControlMode,
  LineOrderChoice,
  LineRewardChoice,
  RingEliminationChoice,
  RegionOrderChoice,
  CaptureDirectionChoice,
  positionToString,
} from '../../../shared/types/game';
import { throwIfAborted, type CancellationToken } from '../../../shared/utils/cancellation';
import {
  getAIServiceClient,
  AIType as ServiceAIType,
  type PersonaId,
  type AIServiceRequestOptions,
  type MoveResponse,
} from '../../services/AIServiceClient';
import { logger } from '../../utils/logger';
import { BoardManager } from '../BoardManager';
import { RuleEngine } from '../RuleEngine';
import { getValidMoves as getSharedValidMoves } from '../../../shared/engine/orchestration/turnOrchestrator';
import {
  chooseLocalMoveFromCandidates as chooseSharedLocalMoveFromCandidates,
  LocalAIRng,
} from '../../../shared/engine/localAIMoveSelection';
import { matchServiceMove } from '../../../shared/engine/serviceMove';
import { SeededRNG } from '../../../shared/utils/rng';
import {
  aiMoveLatencyHistogram,
  aiFallbackCounter,
  aiFallbackMovesCounter,
} from '../../utils/rulesParityMetrics';
import { getMetricsService } from '../../services/MetricsService';

export enum AIType {
  RANDOM = 'random',
  HEURISTIC = 'heuristic',
  MINIMAX = 'minimax',
  MCTS = 'mcts',
  DESCENT = 'descent',
  POLICY_ONLY = 'policy_only',
  GUMBEL_MCTS = 'gumbel_mcts',
  IG_GMO = 'ig_gmo',
}

export interface AIConfig {
  difficulty: number;
  /** Optional search-budget hint in milliseconds. Must not be used to add artificial delay after a move is chosen. */
  thinkTime?: number;
  randomness?: number;
  /** Tactical engine chosen for this AI config. */
  aiType?: AIType;
  /**
   * True only when the caller chose aiType explicitly. Otherwise aiType is
   * Node's generic preset, used for local fallback and labels, and is NOT
   * sent to the Python service, which picks the engine from its own
   * board-aware ladder. Sending the generic preset overrode that ladder
   * (e.g. hex8 levels 3, 5 and 8 got another engine than the ladder's).
   */
  aiTypeExplicit?: boolean;
  /** How this AI makes decisions about moves/choices. */
  mode?: AIControlMode;
  /**
   * Optional C2 persona override. Forwarded to the Python /ai/move
   * service as `persona_id`; the Python server honors it only when
   * `RINGRIFT_PERSONAS_ENABLED` is on. Default undefined = use the
   * ladder's default heuristic profile (balanced-equivalent).
   */
  personaId?: PersonaId;
}

/**
 * Lightweight per-player diagnostics for AI service usage. These counters are
 * incremented when the Python AI service fails or when the engine falls back
 * to local heuristics, and can be queried by tests and orchestration layers
 * to detect degraded AI quality modes.
 */
export interface AIDiagnostics {
  /** Number of times the AI service call failed for this player. */
  serviceFailureCount: number;
  /**
   * Number of times a local fallback move was generated because the AI
   * service was unavailable or failed. Note that this is counted at the
   * selection layer; downstream rules validation may still reject the move.
   */
  localFallbackCount: number;
}

export type AIMoveTelemetrySource =
  | 'python_service'
  | 'local_heuristic'
  | 'random'
  | 'single_legal_move'
  | 'no_legal_moves';

export interface AIMoveTelemetry {
  /** Served NN architecture/checkpoint version when known. Null for non-NN and fallback paths. */
  modelVersion: string | null;
  /** Served checkpoint/model path or identifier when the AI service reports one. */
  modelPath: string | null;
  modelSha256?: string | null;
  /** Numeric difficulty tier requested for this move. */
  aiTier: number;
  /** End-to-end server-side selection latency for this move. */
  latencyMs: number;
  /** True when the selected move came from local fallback rather than the intended Python service. */
  fallbackUsed: boolean;
  /** Structured reason for fallback, when fallbackUsed is true. */
  fallbackReason: string | null;
  /** Intended or served AI type for this move. */
  aiType: string;
  /** Move source used by the server after service/fallback decisions. */
  source: AIMoveTelemetrySource;
}

export interface AIMoveResult {
  move: Move | null;
  telemetry: AIMoveTelemetry;
}

/**
 * Canonical difficulty presets for the TypeScript backend. This table is kept
 * in lockstep with the Python service's difficulty ladder defined in
 * `ai-service/app/main.py` so that a given numeric difficulty corresponds to
 * the same underlying AI engine and coarse behaviour on both sides.
 *
 * Think times are conceptual per-move search budgets only. Hosts and engines
 * must never use `thinkTime` to insert artificial wall-clock delay after a
 * move has been selected; simpler engines are expected to ignore it entirely.
 */
export const AI_DIFFICULTY_PRESETS: Record<number, Partial<AIConfig> & { profileId: string }> = {
  1: {
    aiType: AIType.RANDOM,
    randomness: 0.5,
    thinkTime: 150,
    profileId: 'v1-random-1',
  },
  2: {
    aiType: AIType.HEURISTIC,
    randomness: 0.3,
    thinkTime: 200,
    profileId: 'v1-heuristic-2',
  },
  3: {
    aiType: AIType.MINIMAX,
    randomness: 0.15,
    thinkTime: 1800,
    profileId: 'v1-minimax-3',
  },
  4: {
    aiType: AIType.MINIMAX,
    randomness: 0.08,
    thinkTime: 2800,
    profileId: 'v1-minimax-4-nnue',
  },
  5: {
    aiType: AIType.DESCENT,
    randomness: 0.05,
    thinkTime: 4000,
    profileId: 'ringrift_best_sq8_2p',
  },
  6: {
    aiType: AIType.DESCENT,
    randomness: 0.02,
    thinkTime: 5500,
    profileId: 'ringrift_best_sq8_2p',
  },
  7: {
    aiType: AIType.MCTS,
    randomness: 0.0,
    thinkTime: 7500,
    profileId: 'v1-mcts-7',
  },
  // Levels 8-10: the level 7 search with more time. The Python ladder
  // (ai-service/app/config/ladder_config.py) decides the search per board;
  // square8 2-player levels 7-10 are descent there, and hex8 2-player levels
  // 9-10 are Gumbel MCTS.
  8: {
    aiType: AIType.MCTS,
    randomness: 0.0,
    thinkTime: 14400,
    profileId: 'v1-mcts-7',
  },
  9: {
    aiType: AIType.MCTS,
    randomness: 0.0,
    thinkTime: 19200,
    profileId: 'v1-mcts-7',
  },
  10: {
    aiType: AIType.MCTS,
    randomness: 0.0,
    thinkTime: 28800,
    profileId: 'v1-mcts-7',
  },
};

export class AIEngine {
  /**
   * AI configs keyed by `${gameId}#${playerNumber}` (or the bare player
   * number for legacy callers that pass no game id). This engine is a
   * process-wide singleton, so keying by seat alone let one game's AI
   * settings overwrite another's (two games with an AI as player 2 shared
   * one difficulty).
   */
  private aiConfigs: Map<string, AIConfig> = new Map();

  /**
   * Internal per-player diagnostics map keyed by playerNumber. This is kept
   * private to avoid accidental mutation; callers access a cloned snapshot
   * via getDiagnostics(...).
   */
  private diagnostics: Map<string, AIDiagnostics> = new Map();

  private seatKey(playerNumber: number, gameId?: string | null): string {
    return gameId ? `${gameId}#${playerNumber}` : String(playerNumber);
  }

  /**
   * Key for a seat's state: game-scoped when this game configured the seat,
   * else the legacy unscoped key (callers that created the AI without a
   * game id keep working).
   */
  private resolvedSeatKey(playerNumber: number, gameId?: string | null): string {
    const scoped = this.seatKey(playerNumber, gameId);
    return gameId && this.aiConfigs.has(scoped) ? scoped : String(playerNumber);
  }

  /** Game-scoped config first, then a legacy unscoped one. */
  private lookupConfig(playerNumber: number, gameId?: string | null): AIConfig | undefined {
    return (
      (gameId ? this.aiConfigs.get(this.seatKey(playerNumber, gameId)) : undefined) ??
      this.aiConfigs.get(String(playerNumber))
    );
  }

  /**
   * Create/configure an AI player
   * @param playerNumber - The player number for this AI
   * @param difficulty - Difficulty level (1-10)
   * @param type - AI type (optional, auto-selected based on difficulty if not provided)
   */
  createAI(playerNumber: number, difficulty: number = 5, type?: AIType, gameId?: string): void {
    // Backwards-compatible wrapper around createAIFromProfile.
    const profile: AIProfile = {
      difficulty,
      mode: 'service',
      ...(type && { aiType: this.mapAITypeToTactic(type) }),
    };

    this.createAIFromProfile(playerNumber, profile, gameId);
  }

  /**
   * Configure an AI player from a rich AIProfile. This is the
   * preferred entry point for new code paths.
   */
  createAIFromProfile(playerNumber: number, profile: AIProfile, gameId?: string): void {
    const difficulty = profile.difficulty;

    // Validate difficulty (reject NaN, Infinity, non-integers, and out-of-range values)
    if (!Number.isInteger(difficulty) || difficulty < 1 || difficulty > 10) {
      throw new Error('AI difficulty must be between 1 and 10');
    }

    const basePreset = AI_DIFFICULTY_PRESETS[difficulty] ?? AI_DIFFICULTY_PRESETS[5];

    const aiType = profile.aiType
      ? this.mapAITacticToAIType(profile.aiType)
      : (basePreset.aiType ?? this.selectAITypeForDifficulty(difficulty));

    const config: AIConfig = {
      difficulty,
      aiType,
      aiTypeExplicit: Boolean(profile.aiType),
      mode: profile.mode ?? 'service',
    };

    if (typeof basePreset.randomness === 'number') {
      config.randomness = basePreset.randomness;
    }

    if (typeof basePreset.thinkTime === 'number') {
      config.thinkTime = basePreset.thinkTime;
    }

    // C2: validate and store the optional persona selector. Unknown
    // values are silently dropped here — the server-side Python
    // validator also rejects them — so a bad client input cannot make
    // the AI crash mid-game; it just falls back to the default profile.
    const normalizedPersona = this.coercePersonaId(profile.personaId);
    if (normalizedPersona !== undefined) {
      config.personaId = normalizedPersona;
    }

    this.aiConfigs.set(this.seatKey(playerNumber, gameId), config);

    logger.info('AI player configured from profile', {
      playerNumber,
      difficulty,
      aiType,
      mode: config.mode,
      personaId: config.personaId ?? null,
    });
  }

  /**
   * Normalize an external persona string into a {@link PersonaId} or undefined.
   * Accepts the 4 registered names; rejects everything else (including
   * casing variants and whitespace) so the wire payload to the Python
   * service is always one of the canonical forms.
   */
  private coercePersonaId(raw: string | undefined): PersonaId | undefined {
    if (raw === undefined || raw === null) return undefined;
    if (typeof raw !== 'string') return undefined;
    const ALLOWED: readonly PersonaId[] = ['balanced', 'aggressive', 'territorial', 'defensive'];
    return ALLOWED.includes(raw as PersonaId) ? (raw as PersonaId) : undefined;
  }

  /**
   * Get an AI config by player number (defensive shallow clone so callers
   * cannot mutate the singleton's stored configuration).
   */
  getAIConfig(playerNumber: number, gameId?: string): AIConfig | undefined {
    const config = this.lookupConfig(playerNumber, gameId);
    return config ? { ...config } : undefined;
  }

  /**
   * Remove an AI player and any associated per-seat diagnostics.
   */
  removeAI(playerNumber: number, gameId?: string): boolean {
    const key = this.seatKey(playerNumber, gameId);
    this.diagnostics.delete(key);
    return this.aiConfigs.delete(key);
  }

  /**
   * Get move from AI player via Python microservice.
   * Preserves the historical API by returning only the selected move. New
   * production observability callers should use getAIMoveWithTelemetry().
   *
   * @param playerNumber - The player number
   * @param gameState - Current game state
   * @param rng - Optional RNG hook used by local fallback paths. When
   *   provided, this is threaded through to getLocalAIMove so that test
   *   harnesses and parity tools can keep sandbox and backend AI on the
   *   same deterministic RNG stream.
   */
  async getAIMove(
    playerNumber: number,
    gameState: GameState,
    rng?: LocalAIRng,
    options?: AIServiceRequestOptions
  ): Promise<Move | null> {
    const result = await this.getAIMoveWithTelemetry(playerNumber, gameState, rng, options);
    return result.move;
  }

  /**
   * Get move from AI player with server-side telemetry that says which model
   * answered, whether local fallback fired, and how long selection took.
   *
   * @param playerNumber - The player number
   * @param gameState - Current game state
   * @param rng - Optional RNG hook used by local fallback paths. When
   *   provided, this is threaded through to getLocalAIMove so that test
   *   harnesses and parity tools can keep sandbox and backend AI on the
   *   same deterministic RNG stream.
   */
  async getAIMoveWithTelemetry(
    playerNumber: number,
    gameState: GameState,
    rng?: LocalAIRng,
    options?: AIServiceRequestOptions
  ): Promise<AIMoveResult> {
    throwIfAborted(options?.signal);
    options?.token?.throwIfCanceled?.();
    const config = this.lookupConfig(playerNumber, gameState.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    const metrics = getMetricsService();
    const requestStart = performance.now();
    const difficultyLabel = String(config.difficulty ?? 'n/a');
    const effectiveRng: LocalAIRng =
      rng ?? this.createDeterministicLocalRng(gameState, playerNumber);
    const configuredAiType = config.aiType ?? this.selectAITypeForDifficulty(config.difficulty);
    const configuredAiTypeLabel = String(configuredAiType);

    // Get valid moves for validation
    // The shared orchestrator's list is the one hosted games validate against;
    // the older RuleEngine list had no skip_capture, so an AI that declined an
    // optional capture was rejected and fell back to a weaker AI.
    let validMoves = getSharedValidMoves(gameState);

    // Layer in the swap_sides meta-move (pie rule) for Player 2 when
    // enabled, mirroring backend GameEngine.shouldOfferSwapSidesMetaMove.
    if (this.shouldOfferSwapSidesForGameState(gameState)) {
      const alreadyHasSwap = validMoves.some((m) => m.type === 'swap_sides');

      if (!alreadyHasSwap) {
        const moveNumber = gameState.moveHistory.length + 1;
        const swapMove: Move = {
          id: `swap_sides-${moveNumber}`,
          type: 'swap_sides',
          player: 2,
          to: { x: 0, y: 0 },
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber,
        } as Move;

        validMoves = [...validMoves, swapMove];
      }
    }

    if (validMoves.length === 0) {
      logger.warn('No valid moves available for AI player', { playerNumber });
      return {
        move: null,
        telemetry: this.buildNonFallbackTelemetry(
          config,
          requestStart,
          configuredAiTypeLabel,
          'no_legal_moves'
        ),
      };
    }

    // If only one move is available, return it immediately
    if (validMoves.length === 1) {
      logger.info('Single valid move for AI player', {
        playerNumber,
        moveType: validMoves[0].type,
      });
      return {
        move: validMoves[0],
        telemetry: this.buildNonFallbackTelemetry(
          config,
          requestStart,
          configuredAiTypeLabel,
          'single_legal_move'
        ),
      };
    }

    let lastError: Error | null = null;
    let fallbackReason: string | null = config.mode === 'service' ? null : 'local_mode';

    // Classify the configured AI type up-front so every fallback site in
    // this method can label metrics and log lines consistently. This is the
    // tier's INTENDED AI type — what we would be using if the service call
    // succeeded — not the eventual fallback engine. Makes "D10 should be
    // the level 7 search, not local heuristic" easy to alert on.

    // Level 1: Try Python AI service (if mode is 'service')
    if (config.mode === 'service') {
      try {
        const serviceAIType = this.serviceAITypeFor(config);
        const response = await getAIServiceClient().getAIMove(
          gameState,
          playerNumber,
          config.difficulty,
          serviceAIType,
          undefined,
          options,
          config.personaId
        );

        throwIfAborted(options?.signal);
        options?.token?.throwIfCanceled?.();
        const normalizedMove = this.normalizeServiceMove(response.move, gameState, playerNumber);

        // Validate that the AI service returned a move that's in the valid moves list
        if (normalizedMove) {
          const matched = this.findMatchingValidMove(normalizedMove, validMoves);
          const isValid = matched !== undefined;

          if (isValid) {
            logger.info('AI move generated via remote service', {
              playerNumber,
              moveType: normalizedMove.type,
              evaluation: response.evaluation,
              thinkingTime: response.thinking_time_ms,
              aiType: response.ai_type,
            });
            return {
              move: matched,
              telemetry: this.buildServiceTelemetry(
                response,
                config,
                requestStart,
                configuredAiTypeLabel
              ),
            };
          } else {
            logger.warn('Remote AI service returned invalid move', {
              playerNumber,
              suggestedMove: normalizedMove,
              validMoveCount: validMoves.length,
            });
            fallbackReason = 'validation_failed';
            aiFallbackCounter.labels('validation_failed').inc();
            aiFallbackMovesCounter
              .labels('validation_failed', configuredAiTypeLabel, difficultyLabel)
              .inc();
            getMetricsService().recordAIFallback('validation_failed');
          }
        } else {
          // Service did not return a usable move; fall back to local heuristics.
          fallbackReason = 'no_move_from_service';
          aiFallbackCounter.labels('no_move_from_service').inc();
          aiFallbackMovesCounter
            .labels('no_move_from_service', configuredAiTypeLabel, difficultyLabel)
            .inc();
          getMetricsService().recordAIFallback('no_move_from_service');
        }
      } catch (error) {
        // A superseded turn must not run a local fallback or count as an outage.
        throwIfAborted(options?.signal);
        options?.token?.throwIfCanceled?.();
        lastError = error as Error;

        // Classify the failure reason using the structured aiErrorType set by
        // AIServiceClient so Prometheus can track why we fall back.
        const errorWithType = error as Error & { aiErrorType?: string };
        const errorType = errorWithType.aiErrorType;
        let reason: string;
        switch (errorType) {
          case 'connection_refused':
            reason = 'connection_refused';
            break;
          case 'timeout':
            reason = 'timeout';
            break;
          case 'service_unavailable':
            reason = 'service_unavailable';
            break;
          case 'server_error':
            reason = 'server_error';
            break;
          case 'client_error':
            reason = 'client_error';
            break;
          case 'overloaded':
            reason = 'overloaded';
            break;
          default:
            if (error instanceof Error && error.message.includes('Circuit breaker is open')) {
              reason = 'circuit_open';
            } else {
              reason = 'python_error';
            }
        }

        aiFallbackCounter.labels(reason).inc();
        aiFallbackMovesCounter.labels(reason, configuredAiTypeLabel, difficultyLabel).inc();
        getMetricsService().recordAIFallback(reason);
        fallbackReason = reason;

        logger.warn('Remote AI service failed, falling back to local heuristics', {
          error: error instanceof Error ? error.message : 'Unknown error',
          playerNumber,
          difficulty: config.difficulty,
          tier: difficultyLabel,
          configuredAiType: configuredAiTypeLabel,
          reason,
        });

        // Record the service failure for diagnostics
        const diag = this.getOrCreateDiagnostics(playerNumber, gameState.id);
        diag.serviceFailureCount += 1;
      }
    }

    // Level 2: Local heuristic AI
    try {
      const heuristicStart = performance.now();
      const localMove = this.selectLocalHeuristicMove(gameState, validMoves, effectiveRng);

      if (localMove) {
        const duration = performance.now() - heuristicStart;
        aiMoveLatencyHistogram.labels('heuristic', difficultyLabel).observe(duration);
        const totalDuration = performance.now() - requestStart;
        metrics.recordAIRequest('fallback');
        metrics.recordAIRequestLatencyMs(totalDuration, 'fallback');

        const diag = this.getOrCreateDiagnostics(playerNumber, gameState.id);
        diag.localFallbackCount += 1;

        logger.info('AI move selected via local heuristics (fallback)', {
          playerNumber,
          moveType: localMove.type,
          fallback: config.mode === 'service',
        });
        const telemetry = this.buildFallbackTelemetry(
          config,
          requestStart,
          configuredAiTypeLabel,
          fallbackReason ?? 'local_mode',
          'local_heuristic'
        );
        this.logAIMoveFallback(playerNumber, gameState, localMove, telemetry);
        return { move: localMove, telemetry };
      }
    } catch (error) {
      lastError = error as Error;
      fallbackReason = fallbackReason ?? 'local_heuristic_failed';
      logger.error('Local heuristic AI failed, falling back to random', {
        error: error instanceof Error ? error.message : 'Unknown error',
        playerNumber,
      });
    }

    // Level 3: Random selection (last resort)
    logger.warn('All AI methods failed, selecting random valid move', {
      playerNumber,
      validMoveCount: validMoves.length,
      lastError: lastError?.message,
    });

    const totalDuration = performance.now() - requestStart;
    metrics.recordAIRequest('fallback');
    metrics.recordAIRequestLatencyMs(totalDuration, 'fallback');

    const rawRng = effectiveRng();
    const clampedRng = Number.isFinite(rawRng)
      ? Math.min(Math.max(rawRng, 0), 1 - Number.EPSILON)
      : 0;
    const randomIndex = Math.min(
      validMoves.length - 1,
      Math.max(0, Math.floor(clampedRng * validMoves.length))
    );
    const randomMove = validMoves[randomIndex];
    const telemetry = this.buildFallbackTelemetry(
      config,
      requestStart,
      configuredAiTypeLabel,
      fallbackReason ?? 'all_methods_failed',
      'random'
    );
    this.logAIMoveFallback(playerNumber, gameState, randomMove, telemetry);
    return { move: randomMove, telemetry };
  }

  private buildServiceTelemetry(
    response: MoveResponse,
    config: AIConfig,
    requestStart: number,
    configuredAiTypeLabel: string
  ): AIMoveTelemetry {
    const { modelVersion, modelPath, modelSha256, fallbackReason } = servedModel(response);

    return {
      modelVersion,
      modelPath,
      modelSha256,
      aiTier: config.difficulty,
      latencyMs: Math.round(performance.now() - requestStart),
      fallbackUsed: fallbackReason !== null || response.fallback_used === true,
      fallbackReason,
      aiType: response.ai_type ?? configuredAiTypeLabel,
      source: 'python_service',
    };
  }

  private buildNonFallbackTelemetry(
    config: AIConfig,
    requestStart: number,
    configuredAiTypeLabel: string,
    source: 'single_legal_move' | 'no_legal_moves'
  ): AIMoveTelemetry {
    return {
      modelVersion: null,
      modelPath: null,
      aiTier: config.difficulty,
      latencyMs: Math.round(performance.now() - requestStart),
      fallbackUsed: false,
      fallbackReason: null,
      aiType: configuredAiTypeLabel,
      source,
    };
  }

  private buildFallbackTelemetry(
    config: AIConfig,
    requestStart: number,
    configuredAiTypeLabel: string,
    fallbackReason: string,
    source: 'local_heuristic' | 'random'
  ): AIMoveTelemetry {
    return {
      modelVersion: null,
      modelPath: null,
      aiTier: config.difficulty,
      latencyMs: Math.round(performance.now() - requestStart),
      fallbackUsed: true,
      fallbackReason,
      aiType: configuredAiTypeLabel,
      source,
    };
  }

  private logAIMoveFallback(
    playerNumber: number,
    gameState: GameState,
    move: Move | null,
    telemetry: AIMoveTelemetry
  ): void {
    logger.warn('AI move fallback used', {
      event: 'ai_move_fallback',
      gameId: gameState.id,
      playerNumber,
      moveType: move?.type ?? null,
      modelVersion: telemetry.modelVersion,
      modelPath: telemetry.modelPath,
      aiTier: telemetry.aiTier,
      latencyMs: telemetry.latencyMs,
      fallbackUsed: telemetry.fallbackUsed,
      fallbackReason: telemetry.fallbackReason,
      aiType: telemetry.aiType,
      source: telemetry.source,
    });
  }

  /**
   * Determine whether the given GameState should expose a swap_sides
   * meta-move (pie rule) for Player 2, mirroring the gate in
   * GameEngine.shouldOfferSwapSidesMetaMove.
   */
  private shouldOfferSwapSidesForGameState(state: GameState): boolean {
    // Config gating: swap_sides is only offered when explicitly enabled
    // via state.rulesOptions.swapRuleEnabled. When the flag is absent or
    // false, the pie rule is considered disabled.
    if (!state.rulesOptions?.swapRuleEnabled) {
      return false;
    }

    if (state.gameStatus !== 'active') return false;
    if (state.players.length !== 2) return false;
    if (state.currentPlayer !== 2) return false;

    // Only in interactive phases.
    if (
      state.currentPhase !== 'ring_placement' &&
      state.currentPhase !== 'movement' &&
      state.currentPhase !== 'capture' &&
      state.currentPhase !== 'chain_capture'
    ) {
      return false;
    }

    if (state.moveHistory.length === 0) return false;

    const hasSwapMove = state.moveHistory.some((m) => m.type === 'swap_sides');
    if (hasSwapMove) return false;

    const hasP1Move = state.moveHistory.some((m) => m.player === 1);
    const hasP2Move = state.moveHistory.some((m) => m.player === 2 && m.type !== 'swap_sides');

    // Exactly: at least one move from P1, none from P2 yet (excluding swap_sides).
    return hasP1Move && !hasP2Move;
  }

  /**
   * Validate that a move is in the list of valid moves
   */
  private findMatchingValidMove(move: Move, validMoves: Move[]): Move | undefined {
    return matchServiceMove(move, validMoves);
  }

  /**
   * Select a move using local heuristics from the valid moves list
   */
  private selectLocalHeuristicMove(
    gameState: GameState,
    validMoves: Move[],
    rng: LocalAIRng
  ): Move | null {
    if (validMoves.length === 0) {
      return null;
    }

    // Use the shared chooseLocalMoveFromCandidates for consistent heuristics
    return chooseSharedLocalMoveFromCandidates(gameState.currentPlayer, gameState, validMoves, rng);
  }

  /**
   * Create a deterministic RNG for local fallback paths when callers do not
   * supply an explicit RNG. This RNG is derived solely from the per-game
   * GameState.rngSeed and the player number so that for a fixed seed and game
   * configuration, local fallback behaviour is reproducible.
   */
  private createDeterministicLocalRng(gameState: GameState, playerNumber: number): LocalAIRng {
    const baseSeed = typeof gameState.rngSeed === 'number' ? gameState.rngSeed : 0;
    const mixed = (baseSeed ^ (playerNumber * 0x9e3779b1)) >>> 0;
    const seeded = new SeededRNG(mixed);
    return () => seeded.next();
  }

  /**
   * Generate a move using local heuristics when the AI service is unavailable.
   * Uses RuleEngine to find valid moves and selects one randomly. The
   * optional rng parameter allows test harnesses and parity tools to share
   * a deterministic RNG stream with other AI callers (e.g. sandbox AI).
   */
  private normalizePositionKeyForBoard(
    pos: { x: number; y: number; z?: number },
    boardType: GameState['boardType']
  ): string {
    if (boardType === 'hex8' || boardType === 'hexagonal') {
      const z = typeof pos.z === 'number' ? pos.z : -pos.x - pos.y;
      return `${pos.x},${pos.y},${z}`;
    }
    return positionToString(pos);
  }

  private normalizeStackKeyStringForBoard(key: string, boardType: GameState['boardType']): string {
    if (boardType === 'hex8' || boardType === 'hexagonal') {
      const parts = key.split(',').map((part) => Number(part.trim()));
      if (parts.length === 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
        return `${parts[0]},${parts[1]},${-parts[0] - parts[1]}`;
      }
    }
    return key;
  }

  private getLocalAIMove(playerNumber: number, gameState: GameState, rng: LocalAIRng): Move | null {
    try {
      const boardManager = new BoardManager(gameState.boardType);
      const ruleEngine = new RuleEngine(boardManager, gameState.boardType);

      let validMoves = ruleEngine.getValidMoves(gameState);

      // Enforce the canonical "must move placed stack" rule when available.
      // GameEngine/TurnEngine track the origin stack via mustMoveFromStackKey;
      // RuleEngine itself is stateless, so we need to apply this constraint
      // here before handing moves to the shared local-selection policy.
      if (
        gameState.currentPhase === 'movement' ||
        gameState.currentPhase === 'capture' ||
        gameState.currentPhase === 'chain_capture'
      ) {
        const mustMoveFromStackKey = gameState.mustMoveFromStackKey;

        if (mustMoveFromStackKey) {
          const normalizedMustMoveKey = this.normalizeStackKeyStringForBoard(
            mustMoveFromStackKey,
            gameState.boardType
          );
          validMoves = validMoves.filter((m) => {
            const isMovementOrCaptureMove =
              m.type === 'move_stack' ||
              m.type === 'overtaking_capture' ||
              m.type === 'continue_capture_segment';

            if (!isMovementOrCaptureMove) {
              return true;
            }

            if (!m.from) {
              return false;
            }

            return (
              this.normalizePositionKeyForBoard(m.from, gameState.boardType) ===
              normalizedMustMoveKey
            );
          });
        } else {
          // Backwards-compatible fallback for older fixtures/states that do
          // not populate mustMoveFromStackKey: infer the must-move origin
          // from the last place_ring move by the current player.
          const lastMove = gameState.moveHistory[gameState.moveHistory.length - 1];

          if (
            lastMove &&
            lastMove.type === 'place_ring' &&
            lastMove.player === gameState.currentPlayer &&
            lastMove.to
          ) {
            const placedKey = this.normalizePositionKeyForBoard(lastMove.to, gameState.boardType);
            validMoves = validMoves.filter((m) => {
              const isMovementOrCaptureMove =
                m.type === 'move_stack' ||
                m.type === 'overtaking_capture' ||
                m.type === 'continue_capture_segment';

              if (!isMovementOrCaptureMove) {
                return true;
              }

              if (!m.from) {
                return false;
              }

              return this.normalizePositionKeyForBoard(m.from, gameState.boardType) === placedKey;
            });
          }
        }
      }

      if (validMoves.length === 0) {
        return null;
      }

      // Delegate to the shared selection policy so that local fallback and
      // any external harnesses can share the same move preferences. When
      // an explicit rng is provided, it is threaded through so parity
      // harnesses can keep backend and sandbox AI on the same RNG stream.
      return this.chooseLocalMoveFromCandidates(playerNumber, gameState, validMoves, rng);
    } catch (error) {
      logger.error('Failed to generate local AI move', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      return null;
    }
  }

  /**
   * Public wrapper around the local heuristic move generator used by the
   * service fallback path. This allows orchestrators such as GameSession
   * to explicitly request a purely local move when the Python AI service
   * has failed or produced invalid moves, without re-entering the service
   * code path.
   */
  public getLocalFallbackMove(
    playerNumber: number,
    gameState: GameState,
    rng?: LocalAIRng
  ): Move | null {
    const effectiveRng = rng ?? this.createDeterministicLocalRng(gameState, playerNumber);
    const move = this.getLocalAIMove(playerNumber, gameState, effectiveRng);

    if (move) {
      const diag = this.getOrCreateDiagnostics(playerNumber, gameState.id);
      diag.localFallbackCount += 1;

      // Record that this move was generated via the explicit local fallback
      // path after service degradation (e.g. repeated Python AI failures or
      // rules-engine rejections of service moves).
      aiFallbackCounter.labels('service_degraded').inc();
      // #86: derive tier context from aiConfigs instead of emitting
      // 'unknown' for every service_degraded fallback. Falls back to
      // 'unknown' only when the player has no configured AI (test harness
      // or unconfigured seat) so per-tier alerts stay accurate.
      const cfg = this.lookupConfig(playerNumber, gameState.id);
      const aiTypeLabel = cfg?.aiType ? String(cfg.aiType) : 'unknown';
      const difficultyLabel = cfg?.difficulty != null ? String(cfg.difficulty) : 'unknown';
      aiFallbackMovesCounter.labels('service_degraded', aiTypeLabel, difficultyLabel).inc();
    }

    return move;
  }

  /**
   * Shared local-selection policy used by the fallback path and test
   * harnesses. Given a set of already-legal moves (typically from
   * GameEngine.getValidMoves or RuleEngine.getValidMoves), prefer moves
   * that are more likely to make structural progress before falling back
   * to a pure random choice.
   */
  public chooseLocalMoveFromCandidates(
    playerNumber: number,
    gameState: GameState,
    candidates: Move[],
    rng: LocalAIRng
  ): Move | null {
    const selectedMove = chooseSharedLocalMoveFromCandidates(
      playerNumber,
      gameState,
      candidates,
      rng
    );

    if (selectedMove) {
      logger.info('Local AI fallback move generated', {
        playerNumber,
        moveType: selectedMove.type,
      });
    }

    return selectedMove;
  }

  /** Accept the historical one-ring default. Never turn an explicit invalid
   * count into a different move and report it as the requested search. */
  private normalizeServiceMove(
    move: Move | null,
    gameState: GameState,
    playerNumber: number
  ): Move | null {
    if (!move) {
      return null;
    }

    // Defensive: if board/players are missing (e.g. in unit tests that
    // mock GameState), return the move as-is.
    if (!gameState.board || !Array.isArray(gameState.players)) {
      return move;
    }

    const normalized: Move = { ...move };

    // Normalise any historical 'place' type to the canonical
    // 'place_ring'.
    if ((normalized.type as string) === 'place') {
      normalized.type = 'place_ring';
    }

    if (normalized.type !== 'place_ring') {
      return normalized;
    }

    const playerState = gameState.players.find((p) => p.playerNumber === playerNumber);
    const ringsInHand = playerState?.ringsInHand ?? 0;

    if (!normalized.to) return null;
    const stackKey = this.normalizePositionKeyForBoard(normalized.to, gameState.boardType);
    const occupied = Boolean(
      (
        gameState.board.stacks.get(stackKey) ??
        gameState.board.stacks.get(positionToString(normalized.to))
      )?.rings.length
    );
    const count = normalized.placementCount ?? 1;
    if (!Number.isInteger(count) || count < 1 || count > Math.min(occupied ? 1 : 3, ringsInHand))
      return null;
    return { ...normalized, placedOnStack: occupied, placementCount: count };
  }

  /**
   * Evaluate a position from an AI's perspective via Python microservice
   */
  async evaluatePosition(playerNumber: number, gameState: GameState): Promise<number> {
    const config = this.lookupConfig(playerNumber, gameState.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    try {
      const response = await getAIServiceClient().evaluatePosition(gameState, playerNumber);

      logger.debug('Position evaluated', {
        playerNumber,
        score: response.score,
      });

      return response.score;
    } catch (error) {
      logger.error('Failed to evaluate position from service', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      throw error;
    }
  }

  /**
   * Ask the AI service to choose a line_reward_option for an AI-controlled
   * player. This is the service-backed analogue of the local heuristic in
   * AIInteractionHandler and keeps all remote AI behaviour behind this
   * façade.
   */
  async getLineRewardChoice(
    playerNumber: number,
    gameState: GameState | null,
    options: LineRewardChoice['options'],
    gameId?: string
  ): Promise<LineRewardChoice['options'][number]> {
    if (!Array.isArray(options) || options.length === 0) {
      throw new Error('line_reward_option choice options cannot be empty');
    }
    const config = this.lookupConfig(playerNumber, gameId ?? gameState?.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    try {
      const serviceAIType = this.serviceAITypeFor(config);
      const response = await getAIServiceClient().getLineRewardChoice(
        gameState,
        playerNumber,
        config.difficulty,
        serviceAIType,
        options
      );

      logger.info('AI line_reward_option choice generated', {
        playerNumber,
        difficulty: response.difficulty,
        aiType: response.aiType,
        selectedOption: response.selectedOption,
      });

      return response.selectedOption;
    } catch (error) {
      logger.error('Failed to get line_reward_option choice from service', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      throw error;
    }
  }

  /**
   * Ask the AI service to choose a ring_elimination option for an
   * AI-controlled player. This mirrors the TypeScript
   * AIInteractionHandler heuristic (smallest capHeight, then
   * smallest totalHeight) but keeps the remote call behind this
   * façade so callers do not need to know about the Python
   * service directly.
   */
  async getRingEliminationChoice(
    playerNumber: number,
    gameState: GameState | null,
    options: RingEliminationChoice['options'],
    requestOptions?: { token?: CancellationToken },
    gameId?: string
  ): Promise<RingEliminationChoice['options'][number]> {
    if (!Array.isArray(options) || options.length === 0) {
      throw new Error('ring_elimination choice options cannot be empty');
    }
    const config = this.lookupConfig(playerNumber, gameId ?? gameState?.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    try {
      const serviceAIType = this.serviceAITypeFor(config);
      const response = await getAIServiceClient().getRingEliminationChoice(
        gameState,
        playerNumber,
        config.difficulty,
        serviceAIType,
        options,
        requestOptions
      );

      logger.info('AI ring_elimination choice generated', {
        playerNumber,
        difficulty: response.difficulty,
        aiType: response.aiType,
        selectedOption: response.selectedOption,
      });

      return response.selectedOption;
    } catch (error) {
      logger.error('Failed to get ring_elimination choice from service', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      throw error;
    }
  }

  /**
   * Ask the AI service to choose a region_order option for an
   * AI-controlled player. This mirrors the TypeScript
   * AIInteractionHandler heuristic (largest region by size, with
   * additional context from GameState) but keeps the remote call
   * behind this façade so callers do not need to know about the
   * Python service directly.
   */
  async getRegionOrderChoice(
    playerNumber: number,
    gameState: GameState | null,
    options: RegionOrderChoice['options'],
    requestOptions?: { token?: CancellationToken },
    gameId?: string
  ): Promise<RegionOrderChoice['options'][number]> {
    if (!Array.isArray(options) || options.length === 0) {
      throw new Error('region_order choice options cannot be empty');
    }
    const config = this.lookupConfig(playerNumber, gameId ?? gameState?.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    try {
      const serviceAIType = this.serviceAITypeFor(config);
      const response = await getAIServiceClient().getRegionOrderChoice(
        gameState,
        playerNumber,
        config.difficulty,
        serviceAIType,
        options,
        requestOptions
      );

      logger.info('AI region_order choice generated', {
        playerNumber,
        difficulty: response.difficulty,
        aiType: response.aiType,
        selectedOption: response.selectedOption,
      });

      return response.selectedOption;
    } catch (error) {
      logger.error('Failed to get region_order choice from service', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      throw error;
    }
  }

  /**
   * Ask the AI service to choose a line_order option for an
   * AI-controlled player. This mirrors the TypeScript
   * AIInteractionHandler heuristic (prefer longest line) but keeps
   * the remote call behind this façade so callers do not need to
   * know about the Python service directly.
   */
  async getLineOrderChoice(
    playerNumber: number,
    gameState: GameState | null,
    options: LineOrderChoice['options'],
    requestOptions?: { token?: CancellationToken },
    gameId?: string
  ): Promise<LineOrderChoice['options'][number]> {
    if (!Array.isArray(options) || options.length === 0) {
      throw new Error('line_order choice options cannot be empty');
    }
    const config = this.lookupConfig(playerNumber, gameId ?? gameState?.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    try {
      const serviceAIType = this.serviceAITypeFor(config);
      const response = await getAIServiceClient().getLineOrderChoice(
        gameState,
        playerNumber,
        config.difficulty,
        serviceAIType,
        options,
        requestOptions
      );

      logger.info('AI line_order choice generated', {
        playerNumber,
        difficulty: response.difficulty,
        aiType: response.aiType,
        selectedOption: response.selectedOption,
      });

      return response.selectedOption;
    } catch (error) {
      logger.error('Failed to get line_order choice from service', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      throw error;
    }
  }

  /**
   * Ask the AI service to choose a capture_direction option for an
   * AI-controlled player. This mirrors the TypeScript
   * AIInteractionHandler heuristic (prefer highest capturedCapHeight,
   * then central landingPosition) but keeps the remote call behind
   * this façade.
   */
  async getCaptureDirectionChoice(
    playerNumber: number,
    gameState: GameState | null,
    options: CaptureDirectionChoice['options'],
    requestOptions?: { token?: CancellationToken },
    gameId?: string
  ): Promise<CaptureDirectionChoice['options'][number]> {
    if (!Array.isArray(options) || options.length === 0) {
      throw new Error('capture_direction choice options cannot be empty');
    }
    const config = this.lookupConfig(playerNumber, gameId ?? gameState?.id);

    if (!config) {
      throw new Error(`No AI configuration found for player number ${playerNumber}`);
    }

    try {
      const serviceAIType = this.serviceAITypeFor(config);
      const response = await getAIServiceClient().getCaptureDirectionChoice(
        gameState,
        playerNumber,
        config.difficulty,
        serviceAIType,
        options,
        requestOptions
      );

      logger.info('AI capture_direction choice generated', {
        playerNumber,
        difficulty: response.difficulty,
        aiType: response.aiType,
        selectedOption: response.selectedOption,
      });

      return response.selectedOption;
    } catch (error) {
      logger.error('Failed to get capture_direction choice from service', {
        playerNumber,
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      throw error;
    }
  }

  /**
   * Check if a player is controlled by AI
   */
  isAIPlayer(playerNumber: number, gameId?: string): boolean {
    return this.lookupConfig(playerNumber, gameId) !== undefined;
  }

  /**
   * Get all AI player numbers
   */
  getAllAIPlayerNumbers(gameId?: string): number[] {
    const prefix = gameId ? `${gameId}#` : null;
    return Array.from(this.aiConfigs.keys())
      .filter((key) => (prefix ? key.startsWith(prefix) : !key.includes('#')))
      .map((key) => Number(key.slice(key.lastIndexOf('#') + 1)));
  }

  /** Forget every AI seat and diagnostic for one game (call when it ends). */
  clearGame(gameId: string): void {
    const prefix = `${gameId}#`;
    for (const key of Array.from(this.aiConfigs.keys())) {
      if (key.startsWith(prefix)) this.aiConfigs.delete(key);
    }
    for (const key of Array.from(this.diagnostics.keys())) {
      if (key.startsWith(prefix)) this.diagnostics.delete(key);
    }
  }
  /**
   * Clear all AI players
   */
  clearAll(): void {
    this.aiConfigs.clear();
    this.diagnostics.clear();
  }

  /**
   * Get a snapshot of diagnostics for a given AI-controlled player. The
   * returned object is a shallow clone so callers cannot mutate the
   * internal counters directly.
   */
  getDiagnostics(playerNumber: number, gameId?: string): AIDiagnostics | undefined {
    const diag = this.diagnostics.get(this.resolvedSeatKey(playerNumber, gameId));
    return diag
      ? {
          serviceFailureCount: diag.serviceFailureCount,
          localFallbackCount: diag.localFallbackCount,
        }
      : undefined;
  }

  /**
   * Internal helper: ensure a diagnostics record exists for the given
   * player and return it.
   */
  private getOrCreateDiagnostics(playerNumber: number, gameId?: string | null): AIDiagnostics {
    const key = this.resolvedSeatKey(playerNumber, gameId);
    let diag = this.diagnostics.get(key);
    if (!diag) {
      diag = { serviceFailureCount: 0, localFallbackCount: 0 };
      this.diagnostics.set(key, diag);
    }
    return diag;
  }

  /**
   * Check AI service health
   */
  async checkServiceHealth(): Promise<boolean> {
    try {
      return await getAIServiceClient().healthCheck();
    } catch (error) {
      logger.error('AI service health check failed', { error });
      return false;
    }
  }

  /**
   * Clear AI service cache
   */
  async clearServiceCache(): Promise<void> {
    try {
      await getAIServiceClient().clearCache();
      logger.info('AI service cache cleared');
    } catch (error) {
      logger.error('Failed to clear AI service cache', { error });
      throw error;
    }
  }

  /**
   * Auto-select AI type based on difficulty level.
   *
   * This is a thin wrapper over the canonical AI_DIFFICULTY_PRESETS table so
   * that both Python and TypeScript resolve difficulty→engine in the same way.
   */
  private serviceAITypeFor(config: AIConfig) {
    return config.aiTypeExplicit && config.aiType
      ? this.mapInternalTypeToServiceType(config.aiType)
      : undefined;
  }

  private selectAITypeForDifficulty(difficulty: number): AIType {
    const safe = Number.isFinite(difficulty) ? Math.round(difficulty) : 5;
    const clamped = safe < 1 ? 1 : safe > 10 ? 10 : safe;
    const preset = AI_DIFFICULTY_PRESETS[clamped] ?? AI_DIFFICULTY_PRESETS[5];
    return preset.aiType ?? AIType.HEURISTIC;
  }

  /** Map shared AITacticType values onto the internal AIType enum. */
  private mapAITacticToAIType(tactic: AITacticType): AIType {
    switch (tactic) {
      case 'random':
        return AIType.RANDOM;
      case 'heuristic':
        return AIType.HEURISTIC;
      case 'minimax':
        return AIType.MINIMAX;
      case 'mcts':
        return AIType.MCTS;
      case 'descent':
        return AIType.DESCENT;
      case 'policy_only':
        return AIType.POLICY_ONLY;
      case 'gumbel_mcts':
        return AIType.GUMBEL_MCTS;
      case 'ig_gmo':
        return AIType.IG_GMO;
      default: {
        // Exhaustive check so that adding a new AITacticType forces this
        // mapping to be updated.
        const exhaustiveCheck: never = tactic;
        throw new Error(`Unhandled AITacticType in mapAITacticToAIType: ${exhaustiveCheck}`);
      }
    }
  }

  /** Map internal AIType to the shared AITacticType union. */
  private mapAITypeToTactic(type: AIType): AITacticType {
    switch (type) {
      case AIType.RANDOM:
        return 'random';
      case AIType.HEURISTIC:
        return 'heuristic';
      case AIType.MINIMAX:
        return 'minimax';
      case AIType.MCTS:
        return 'mcts';
      case AIType.DESCENT:
        return 'descent';
      case AIType.POLICY_ONLY:
        return 'policy_only';
      case AIType.GUMBEL_MCTS:
        return 'gumbel_mcts';
      case AIType.IG_GMO:
        return 'ig_gmo';
      default: {
        // Exhaustive check so that adding a new AIType forces this mapping
        // (and downstream service wiring) to be updated.
        const exhaustiveCheck: never = type;
        throw new Error(`Unhandled AIType in mapAITypeToTactic: ${exhaustiveCheck}`);
      }
    }
  }

  /**
   * Map the internal AIType enum used by the server onto the AIType enum
   * understood by the Python AI service. This indirection keeps the
   * wire-level contract stable even if the server or service introduce
   * additional implementation-specific variants in future.
   */
  private mapInternalTypeToServiceType(type: AIType): ServiceAIType {
    switch (type) {
      case AIType.RANDOM:
        return ServiceAIType.RANDOM;
      case AIType.HEURISTIC:
        return ServiceAIType.HEURISTIC;
      case AIType.MINIMAX:
        return ServiceAIType.MINIMAX;
      case AIType.MCTS:
        return ServiceAIType.MCTS;
      case AIType.DESCENT:
        return ServiceAIType.DESCENT;
      case AIType.POLICY_ONLY:
        return ServiceAIType.POLICY_ONLY;
      case AIType.GUMBEL_MCTS:
        return ServiceAIType.GUMBEL_MCTS;
      case AIType.IG_GMO:
        return ServiceAIType.IG_GMO;
      default: {
        const exhaustiveCheck: never = type;
        throw new Error(`Unhandled AIType in mapInternalTypeToServiceType: ${exhaustiveCheck}`);
      }
    }
  }

  /**
   * Get a human-friendly description for a given difficulty level.
   *
   * This is intentionally coarse-grained and should stay in sync with the
   * canonical ladder described in AI_ARCHITECTURE.md and
   * AI_DIFFICULTY_PRESETS above. The wording is kept honest about actual
   * strength (no promises of "perfect" or "optimal" play).
   */
  static getAIDescription(difficulty: number): string {
    const descriptions: Record<number, string> = {
      1: 'Level 1 – Beginner: Random AI that plays legal but weak moves',
      2: 'Level 2 – Easy: Heuristic AI with simple patterns and clear weaknesses',
      3: 'Level 3 – Minimax: Shallow search (heuristic evaluation only)',
      4: 'Level 4 – Minimax: Neural/NNUE evaluation for stronger tactics',
      5: 'Level 5 – Descent: Neural search with stronger global planning',
      6: 'Level 6 – Descent: Neural search with higher budget',
      7: 'Level 7 – Tree search with a large budget',
      8: 'Level 8 – The level 7 search with 1.5x its time',
      9: 'Level 9 – Twice the time of level 7; Gumbel MCTS on two-player hex8',
      10: 'Level 10 – The level 9 search with 1.5x its time',
    };

    return descriptions[difficulty] || 'Unknown difficulty level';
  }

  /**
   * Get recommended difficulty for player skill level
   */
  static getRecommendedDifficulty(
    skillLevel: 'beginner' | 'intermediate' | 'advanced' | 'expert'
  ): number {
    const recommendations = {
      beginner: 2, // Easy
      intermediate: 4, // Medium
      advanced: 6, // Hard
      expert: 8, // Expert
    };

    return recommendations[skillLevel];
  }
}

/**
 * Singleton instance for global AI engine
 */
export const globalAIEngine = new AIEngine();
