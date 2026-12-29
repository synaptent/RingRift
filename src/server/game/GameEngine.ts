import {
  isLastPlayerWithRings,
  startsNextTurn,
  trackTurnStartLps,
  hasRealActionAtTurnStart,
} from '../../shared/engine/turnStartLps';
import { isDeepStrictEqual } from 'node:util';
import { matchesFinalScore, scorePosition } from '../../shared/engine/finalScore';
import { rankingForResult } from '../../shared/engine/finalRanking';
import { winnerAfterDeparture } from '../../shared/engine/departureWinner';
import { departedSeats, isDeparture, playsOnAfterDeparture } from '../../shared/engine/departures';
import { atTurnBoundary } from '../../shared/engine/recordedDeparture';
import { countRingsInPlayForPlayer } from '../../shared/engine/core';
import type {
  GameState,
  Move,
  Player,
  BoardType,
  TimeControl,
  Position,
  RingStack,
  GameHistoryEntry,
} from '../../shared/engine';
import {
  BOARD_CONFIGS,
  positionToString,
  calculateCapHeight,
  computeRingEliminationVictoryThreshold,
  computeTerritoryVictoryMinimum,
  computeProgressSnapshot,
  summarizeBoard,
  hashGameState,
  filterProcessableTerritoryRegions,
  replaceMapContents,
  replaceArrayContents,
  applyForcedEliminationForPlayer,
  // Capture aggregate helpers (global enumeration)
  enumerateAllCaptureMoves as enumerateAllCaptureMovesAggregate,
  // LPS helpers
  createLpsTrackingState,
  type LpsTrackingState,
  LPS_DEFAULT_REQUIRED_ROUNDS,
  // Type guards for move narrowing
  isCaptureMove,
  // Swap sides (pie rule) helpers
  shouldOfferSwapSides,
  validateSwapSidesMove,
  applySwapSidesIdentitySwap,
} from '../../shared/engine';
import type {
  GameResult,
  RingEliminationChoice,
  RegionOrderChoice,
  PlayerChoice,
  PlayerChoiceResponseFor,
} from '../../shared/types/game';
import { chooseLineDecisionMove } from '../../shared/engine/lineDecisionChoices';
import { hasBoardCoordinates, isValidPosition } from '../../shared/engine/validators/utils';
import { getValidMoves as getSharedValidMoves } from '../../shared/engine/orchestration/turnOrchestrator';
import { BoardManager } from './BoardManager';
import { RuleEngine } from './RuleEngine';
import { PlayerInteractionManager } from './PlayerInteractionManager';
import { ClockManager, type ClockManagerConfig } from './managers/ClockManager';
import {
  getChainCaptureContinuationInfo,
  ChainCaptureState,
  updateChainCaptureStateAfterCapture,
} from '../../shared/engine/aggregates/CaptureAggregate';
import {
  PerTurnState,
  advanceGameForCurrentPlayer,
  TurnEngineDeps,
  TurnEngineHooks,
} from './turn/TurnEngine';
import { orchestratorRollout } from '../services/OrchestratorRolloutService';
import { getMetricsService } from '../services/MetricsService';
import {
  TurnEngineAdapter,
  StateAccessor,
  DecisionHandler,
  EventEmitter as AdapterEventEmitter,
  AdapterMoveResult,
} from './turn/TurnEngineAdapter';
import { flagEnabled, debugLog } from '../../shared/utils/envFlags';
import { logger } from '../utils/logger';

/**
 * Backend `GameEngine` host over the shared rules engine.
 *
 * This class is responsible for orchestration, persistence, and
 * interaction/wiring only; **it must not introduce new rules semantics**.
 * All move legality, phase transitions, capture/territory/line/victory
 * semantics should flow through the shared engine helpers/aggregates under
 * `src/shared/engine/**` as documented in
 * `docs/rules/RULES_ENGINE_SURFACE_AUDIT.md` (§0 Rules Entry Surfaces).
 */

/**
 * Internal state for enforcing mandatory chain captures during the capture phase.
 *
 * This is intentionally kept out of the wire-level GameState so we can evolve
 * the representation without breaking clients. It is roughly modeled after the
 * Rust engine's `ChainCaptureState` and is used only inside GameEngine.
 *
 * The concrete shape is shared with the CaptureAggregate module; we keep the
 * Ts* aliases here to preserve existing semantics and comments while
 * centralising the implementation.
 */
type TsChainCaptureState = ChainCaptureState;

// Deterministic identifier helper for moves and choice payloads.
// This deliberately avoids any RNG so that core engine behaviour
// remains fully deterministic (RR‑CANON R190).
function generateUUID(...parts: Array<string | number | undefined>): string {
  return parts
    .filter((part) => part !== undefined)
    .map((part) => String(part))
    .join('|');
}

type DepartureResult =
  { success: false; gameResult?: never } | { success: true; gameResult: GameResult };

/** No gameResult: the game goes on without the player who left. */
export type PlayOnResult = { success: boolean; gameResult?: GameResult };

export class GameEngine {
  private gameState: GameState;
  private boardManager: BoardManager;
  private ruleEngine: RuleEngine;
  private clockManager: ClockManager;
  private interactionManager: PlayerInteractionManager | undefined;
  private debugCheckpointHook: ((label: string, state: GameState) => void) | undefined;
  /**
   * Per-turn placement state: when a ring placement occurs, we track that
   * fact and remember which stack must be moved this turn. This mirrors
   * the sandbox engine's per-turn fields but remains internal to the
   * backend engine.
   */
  private hasPlacedThisTurn: boolean = false;
  private mustMoveFromStackKey: string | undefined;
  /**
   * Internal chain capture state, used to enforce mandatory continuation of
   * captures once started. When defined, only additional overtaking captures
   * from `currentPosition` are legal until no options remain.
   */
  private chainCaptureState: TsChainCaptureState | undefined;
  /**
   * Internal flag used only in move-driven decision phases to indicate
   * that the current player has processed at least one disconnected
   * territory region in the current territory_processing cycle and
   * therefore must perform mandatory self-elimination via an explicit
   * eliminate_rings_from_stack Move. This prevents the backend from
   * surfacing spurious elimination decisions (and auto-applying them
   * in stepAutomaticPhasesForTesting) in territory_processing states
   * where no region has ever been processed.
   */
  private pendingTerritorySelfElimination: boolean = false;
  /**
   * Internal flag used only in move-driven decision phases to indicate
   * that the current player has processed an exact-length or overlength
   * line with Option 1 reward and must now perform mandatory ring
   * elimination via an explicit eliminate_rings_from_stack Move. This
   * prevents the backend from bypassing the unified Move model for line
   * reward eliminations.
   */
  private pendingLineRewardElimination: boolean = false;

  /**
   * Internal helper flag for the 2-player pie rule (swap_sides).
   * We rely primarily on moveHistory shape for gating, but this flag
   * can be used for additional future diagnostics if needed.
   */
  private _swapSidesApplied: boolean = false;

  /**
   * Last-Player-Standing (R172) tracking state. Mirrors sandbox LPS tracking
   * so backend hosts can evaluate LPS victories (including recovery as a
   * real action).
   */
  private _lpsState: LpsTrackingState;

  /** Returns true if the swap sides (pie rule) has been applied in this game. */
  public get swapSidesApplied(): boolean {
    return this._swapSidesApplied;
  }

  /**
   * Returns a lightweight summary of LPS tracking state for client display.
   * Per RR-CANON-R172, LPS victory requires 3 consecutive rounds where only
   * one player has real actions available.
   */
  public getLpsTrackingSummary(): GameState['lpsTracking'] {
    return {
      roundIndex: this._lpsState.roundIndex,
      consecutiveExclusiveRounds: this._lpsState.consecutiveExclusiveRounds,
      consecutiveExclusivePlayer: this._lpsState.consecutiveExclusivePlayer,
    };
  }

  /**
   * When true, the engine operates in replay mode:
   * - Auto-processing of single-option decisions is disabled.
   * - The decision loop is broken immediately when a decision is required.
   * - This allows the replay driver to supply explicit decision moves from
   *   a recording.
   */
  private readonly replayMode: boolean;
  private recovering = false;
  /** Recorded moves still to come during recovery. */
  private recordedMovesLeft = 0;
  /** Seats that resigned or were removed during another player's turn (RR-CANON-R185). */
  private pendingLeavers: number[] = [];
  private resolvingBlockedMoves = false;

  /**
   * Optional callback invoked when a player's clock expires.
   * GameSession uses this to broadcast the game end result to clients.
   */
  private onTimeoutCallback?: (result: {
    success: boolean;
    gameResult?: GameResult;
  }) => void | Promise<void>;

  constructor(
    gameId: string,
    boardType: BoardType,
    players: Player[],
    timeControl: TimeControl,
    isRated: boolean = true,
    interactionManager?: PlayerInteractionManager,
    rngSeed?: number,
    rulesOptions?: GameState['rulesOptions'],
    replayMode: boolean = false,
    onTimeout?: (result: { success: boolean; gameResult?: GameResult }) => void | Promise<void>,
    withClockLock?: ClockManagerConfig['withLock']
  ) {
    this.replayMode = replayMode;
    if (onTimeout) {
      this.onTimeoutCallback = onTimeout;
    }
    this.boardManager = new BoardManager(boardType);
    this.ruleEngine = new RuleEngine(this.boardManager, boardType);
    this.interactionManager = interactionManager;

    // Initialize clock manager with forfeit callback
    this.clockManager = new ClockManager({
      ...(withClockLock && { withLock: withClockLock }),
      onTimeout: async (playerNumber) => {
        if (
          this.gameState.currentPlayer !== playerNumber ||
          !this.gameState.players.some((p) => p.playerNumber === playerNumber && p.type === 'human')
        )
          return;
        const result = playsOnAfterDeparture(this.gameState)
          ? await this.playOnWithout(playerNumber, 'timeout')
          : this.forfeitGame(playerNumber.toString());
        if (result.success) await this.onTimeoutCallback?.(result);
      },
    });

    const boardConfig = BOARD_CONFIGS[boardType];
    const effectiveRingsPerPlayer = rulesOptions?.ringsPerPlayer ?? boardConfig.ringsPerPlayer;
    const effectiveLpsRoundsRequired =
      rulesOptions?.lpsRoundsRequired ?? LPS_DEFAULT_REQUIRED_ROUNDS;

    this.gameState = {
      id: gameId,
      boardType,
      ...(typeof rngSeed === 'number' ? { rngSeed } : {}),
      board: this.boardManager.createBoard(),
      players: players.map((p, index) => ({
        ...p,
        playerNumber: index + 1,
        timeRemaining: timeControl.initialTime * 1000, // Convert to milliseconds
        // Preserve isReady from input (GameSession sets it), only default AI to ready if not set
        isReady: p.isReady ?? p.type === 'ai',
      })),
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      moveHistory: [],
      history: [],
      timeControl,
      spectators: [],
      gameStatus: 'waiting',
      createdAt: new Date(),
      lastMoveAt: new Date(),
      isRated,
      // Optional per-game rules configuration (e.g., swap rule / pie rule).
      // When omitted, hosts should treat this as "use defaults".
      ...(rulesOptions ? { rulesOptions } : {}),
      maxPlayers: players.length,
      totalRingsInPlay: effectiveRingsPerPlayer * players.length,
      totalRingsEliminated: 0,
      // Per RR-CANON-R061: victoryThreshold = round((2/3) × ownStartingRings + (1/3) × opponentsCombinedStartingRings)
      // Simplified: round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
      victoryThreshold: computeRingEliminationVictoryThreshold(
        effectiveRingsPerPlayer,
        players.length
      ),
      territoryVictoryThreshold: Math.floor(boardConfig.totalSpaces / 2) + 1,
      territoryVictoryMinimum: computeTerritoryVictoryMinimum(
        boardConfig.totalSpaces,
        players.length,
        rulesOptions
      ),
      lpsRoundsRequired: effectiveLpsRoundsRequired,
    };

    // Internal no-op hook to keep selected helpers referenced so that
    // ts-node/TypeScript with noUnusedLocals can compile the server in
    // dev without stripping them. This has no behavioural effect.
    this._debugUseInternalHelpers();

    // Initialise LPS tracking state (R172) mirroring sandbox behaviour.
    this._lpsState = createLpsTrackingState();
  }

  /**
   * Test-only helper: register a debug checkpoint hook used by parity and
   * diagnostic harnesses to capture GameState snapshots at key points inside
   * makeMove / decision processing. When unset, all debugCheckpoint calls
   * are no-ops and have zero runtime cost.
   */
  public setDebugCheckpointHook(
    hook: ((label: string, state: GameState) => void) | undefined
  ): void {
    this.debugCheckpointHook = hook;
  }

  /**
   * Apply the pie-rule style colour/seat swap for a 2-player game.
   *
   * Semantics:
   * - Only legal once, for Player 2, at the start of their first
   *   interactive turn after Player 1 has completed a full turn.
   * - Board geometry is unchanged; we simply swap which user occupies
   *   playerNumber 1 vs 2 (rings, territory, clocks, etc.).
   * - Turn order and currentPhase are preserved; after swap, it is still
   *   Player 2's turn in the same phase.
   */
  private async applySwapSidesMove(
    playerNumber: number
  ): Promise<{ success: boolean; error?: string; gameState?: GameState; gameResult?: GameResult }> {
    // Validate via shared helper (handles all eligibility checks)
    const validation = validateSwapSidesMove(this.gameState, playerNumber);
    if (!validation.valid) {
      return {
        success: false,
        error: validation.reason,
        gameState: this.getGameState(),
      };
    }

    // Capture a full snapshot for history before we mutate players.
    const beforeStateForHistory = this.getGameState();

    // Apply identity swap via shared helper. This swaps id/username/type/rating
    // between seats 1 and 2 while keeping seat numbers and board state stable.
    const swappedPlayers = applySwapSidesIdentitySwap(this.gameState.players);

    this.gameState = {
      ...this.gameState,
      players: swappedPlayers,
    };

    this._swapSidesApplied = true;

    // Record a canonical Move for history/traces. Board geometry and
    // phase/player are unchanged; we use a sentinel coordinate for `to`.
    const fullMove: Move = {
      id: generateUUID('swap_sides', this.gameState.id, this.gameState.moveHistory.length + 1),
      type: 'swap_sides',
      player: playerNumber,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: this.gameState.moveHistory.length + 1,
    } as Move;

    this.gameState.moveHistory.push(fullMove);
    this.gameState.lastMoveAt = fullMove.timestamp;

    // Swap has no geometric effect, but we still append a history entry so
    // that traces record the seat/colour transition.
    this.appendHistoryEntry(beforeStateForHistory, fullMove);
    if (!this.recovering) {
      this.clockManager.stopAllTimers();
      this.startPlayerTimer(this.gameState.currentPlayer);
    }

    return {
      success: true,
      gameState: this.getGameState(),
    };
  }

  /**
   * @deprecated Legacy path removed - this is now a no-op.
   * Orchestrator always uses move-driven phases.
   *
   * Ownership / deprecation:
   * - Still invoked by a number of backend-vs-sandbox parity and scenario suites
   *   (for example: tests/helpers/orchestratorTestUtils.ts, TerritoryDecisions.*,
   *   RefactoredEngineParity, Backend_vs_Sandbox.* parity tests).
   * - New entry points should configure move-driven phases via the shared
   *   TurnEngineAdapter/orchestrator instead of calling this directly.
   */
  public enableMoveDrivenDecisionPhases(): void {
    // No-op: orchestrator is now the only path
  }

  /**
   * @deprecated Legacy path removed - this is now a no-op.
   * Orchestrator adapter is always enabled.
   *
   * Ownership / deprecation:
   * - Used in older test utilities (for example orchestratorTestUtils and
   *   GameEngine.utilityMethods) to make the adapter behaviour explicit.
   * - Orchestrator-backed hosts no longer need to toggle this; new code
   *   should assume the adapter is always enabled.
   */
  public enableOrchestratorAdapter(): void {
    // No-op: orchestrator is now the only path
  }

  /**
   * @deprecated Legacy path removed - this is now a no-op.
   * The legacy GameEngine turn processing pipeline has been removed.
   *
   * Ownership / deprecation:
   * - Exercised only by legacy/compat tests (see GameEngine.utilityMethods).
   * - Kept as a no-op shim until those tests are fully migrated away from
   *   explicit adapter toggling.
   */
  public disableOrchestratorAdapter(): void {
    // No-op: orchestrator is now the only path
  }

  /**
   * @deprecated Legacy path removed - always returns true.
   *
   * Ownership / deprecation:
   * - Verified by GameEngine.utilityMethods tests as part of the
   *   orchestrator-migration cleanup.
   * - Callers that need to know whether orchestrator is active should instead
   *   rely on configuration, not this legacy getter.
   */
  public isOrchestratorAdapterEnabled(): boolean {
    return true;
  }

  /**
   * Create a TurnEngineAdapter instance wired to this GameEngine's state.
   * This is used when orchestrator delegation is enabled.
   *
   * @param onDecisionResolved - Optional callback invoked when a decision is resolved,
   *   receiving the chosen move. Used to track decision moves for history recording.
   */
  private createAdapterForCurrentGame(
    onDecisionResolved?: (chosenMove: Move) => void
  ): TurnEngineAdapter {
    // StateAccessor implementation that reads/writes this.gameState
    const stateAccessor: StateAccessor = {
      getGameState: () => this.gameState,
      updateGameState: (newState: GameState) => {
        // Preserve references to existing board Maps so tests that cache
        // engineAny.gameState before making moves continue to see updates.
        // The orchestrator returns immutable state updates, but the legacy
        // GameEngine tests rely on mutation semantics.
        const existingBoard = this.gameState.board;
        const incomingBoard = newState.board;

        // IMPORTANT: Some orchestrator transitions (e.g. skip_placement) are
        // pure phase changes that *reuse* the existing BoardState instance
        // rather than allocating a fresh board. In those cases incomingBoard
        // and existingBoard are the same object. If we clear the Maps on
        // existingBoard and then iterate incomingBoard.* we would be iterating
        // the very Maps we just cleared, effectively zeroing out all stacks,
        // markers, and collapsed spaces and violating the S-invariant.
        //
        // When the BoardState instance is shared, the orchestrator has already
        // applied any intended board mutations in-place, so we can safely keep
        // the existing board as-is and just update scalar fields on gameState.
        if (incomingBoard === existingBoard) {
          this.gameState = {
            ...newState,
            board: existingBoard,
          };
          return;
        }

        // Update stacks and markers Maps in-place using the orchestrator's board.
        replaceMapContents(existingBoard.stacks, incomingBoard.stacks);
        replaceMapContents(existingBoard.markers, incomingBoard.markers);

        // Update collapsedSpaces Map, preserving monotonic territory semantics.
        //
        // Collapsed spaces represent territory that should never "un-collapse"
        // outside of explicit territory-processing decisions. Invariant-critical
        // tooling (including the orchestrator soak harness) treats
        // board.collapsedSpaces as a monotone component of S:
        //
        //   S = markers + collapsedSpaces + eliminatedRings
        //
        // To defend against any transient drift between hosts and the shared
        // orchestrator, we apply the orchestrator's view *on top of* the
        // existing map rather than replacing it wholesale. This guarantees that
        // previously-collapsed spaces remain collapsed even if a buggy update
        // omits them.
        const previousCollapsed = new Map(existingBoard.collapsedSpaces);

        existingBoard.collapsedSpaces.clear();
        for (const [key, collapsed] of incomingBoard.collapsedSpaces) {
          existingBoard.collapsedSpaces.set(key, collapsed);
        }
        // Re-add any previously-collapsed keys that the new state does not
        // mention, preserving monotonicity.
        for (const [key, owner] of previousCollapsed) {
          if (!existingBoard.collapsedSpaces.has(key)) {
            existingBoard.collapsedSpaces.set(key, owner);
          }
        }

        // Update territories Map and formedLines array in-place
        replaceMapContents(existingBoard.territories, incomingBoard.territories);
        replaceArrayContents(existingBoard.formedLines, incomingBoard.formedLines);

        // Update eliminatedRings object, preserving monotonic elimination
        // accounting between host and orchestrator. The Python rules engine,
        // shared TS core, and soak harness all assume that rings, once
        // eliminated, are never "returned to play" and that
        // board.eliminatedRings[player] is non-decreasing.
        const previousElims = { ...existingBoard.eliminatedRings };

        for (const key of Object.keys(existingBoard.eliminatedRings)) {
          delete existingBoard.eliminatedRings[key as unknown as number];
        }
        for (const [key, value] of Object.entries(incomingBoard.eliminatedRings)) {
          existingBoard.eliminatedRings[key as unknown as number] = value;
        }
        // Enforce per-player monotonicity: never allow a host/orchestrator
        // update to reduce the recorded elimination count for any player.
        for (const [key, prevValue] of Object.entries(previousElims)) {
          const numKey = key as unknown as number;
          const current = existingBoard.eliminatedRings[numKey] ?? 0;
          if (prevValue > current) {
            existingBoard.eliminatedRings[numKey] = prevValue;
          }
        }

        // Update scalar board fields
        existingBoard.size = incomingBoard.size;

        // Update the gameState while preserving the board reference
        this.gameState = {
          ...newState,
          board: existingBoard,
        };
      },
      getPlayerInfo: (playerNumber: number) => {
        const player = this.gameState.players.find((p) => p.playerNumber === playerNumber);
        if (!player) {
          return undefined;
        }
        return { type: player.type };
      },
    };

    // DecisionHandler that auto-resolves certain orchestrator decisions when
    // no interactive PlayerInteractionManager is wired. This keeps adapter-
    // driven hosts (including the orchestrator soak harness) from treating
    // elimination/ordering decisions as HOST_REJECTED_MOVE violations while
    // still surfacing unexpected decision types as hard errors.
    const decisionHandler: DecisionHandler = {
      requestDecision: async (decision) => {
        const TRACE_DEBUG_ENABLED = flagEnabled('RINGRIFT_TRACE_DEBUG');

        // When a PlayerInteractionManager is wired and the decision is an
        // elimination_target, route it through the existing ring_elimination
        // PlayerChoice path so humans (and AI via the handler) can choose the
        // target stack explicitly. This covers both territory self-elimination
        // and forced-elimination cases emitted by the orchestrator.
        if (
          (decision.type === 'elimination_target' ||
            decision.type === 'line_elimination_required') &&
          this.interactionManager
        ) {
          const interaction = this.requireInteractionManager();

          // Build a RingEliminationChoice whose options map 1:1 onto the
          // orchestrator's eliminate_rings_from_stack Moves via moveId.
          const eliminationMoves = decision.options.filter(
            (m) =>
              (m.type === 'eliminate_rings_from_stack' || m.type === 'forced_elimination') && m.to
          );

          if (eliminationMoves.length === 0) {
            // Fall back to the defensive auto-resolve path below.
          } else {
            // Derive eliminationContext from first move
            const firstMove = eliminationMoves[0];
            const eliminationContext =
              firstMove?.type === 'forced_elimination'
                ? 'forced'
                : (firstMove?.eliminationContext ??
                  (decision.type === 'line_elimination_required' ? 'line' : 'territory'));

            // Generate context-specific prompt
            let prompt: string;
            if (eliminationContext === 'line') {
              prompt =
                'Line reward cost: You must eliminate ONE ring from the top of any stack you control.';
            } else if (eliminationContext === 'recovery') {
              prompt =
                'Recovery territory cost: You must extract ONE buried ring from a stack outside the region.';
            } else if (eliminationContext === 'forced') {
              prompt =
                'Forced elimination: You must eliminate your ENTIRE CAP from a controlled stack.';
            } else {
              prompt =
                'Territory cost: You must eliminate your ENTIRE CAP from an eligible stack outside the region.';
            }

            const choice: RingEliminationChoice = {
              id: generateUUID('ring_elimination', this.gameState.id, decision.player, Date.now()),
              gameId: this.gameState.id,
              playerNumber: decision.player,
              type: 'ring_elimination',
              eliminationContext,
              prompt,
              // RR-FIX-2026-01-18: Pass intermediate state for UI broadcast
              ...(decision.intermediateState && { intermediateState: decision.intermediateState }),
              options: eliminationMoves.map((move) => {
                const pos = move.to as Position;
                const stack = this.boardManager.getStack(
                  pos,
                  decision.intermediateState?.board ?? this.gameState.board
                );
                const capHeight =
                  (move.eliminationFromStack && move.eliminationFromStack.capHeight) ||
                  (stack ? stack.capHeight : 1);
                const totalHeight =
                  (move.eliminationFromStack && move.eliminationFromStack.totalHeight) ||
                  (stack ? stack.stackHeight : capHeight || 1);

                // Per RR-CANON-R122 / RR-CANON-R114: line + recovery cost 1 ring; territory/forced costs entire cap.
                const ringsToEliminate =
                  eliminationContext === 'line' || eliminationContext === 'recovery'
                    ? 1
                    : capHeight;

                return {
                  stackPosition: pos,
                  capHeight,
                  totalHeight,
                  ringsToEliminate,
                  moveId: move.id,
                };
              }),
            };

            const response: PlayerChoiceResponseFor<RingEliminationChoice> =
              await interaction.requestChoice(choice);
            const selectedMoveId = response.selectedOption.moveId;

            const chosen =
              (selectedMoveId
                ? eliminationMoves.find((m) => Boolean(m.id) && m.id === selectedMoveId)
                : undefined) ??
              eliminationMoves.find((m) => {
                const to = m.to as Position | undefined;
                return (
                  to &&
                  to.x === response.selectedOption.stackPosition.x &&
                  to.y === response.selectedOption.stackPosition.y
                );
              });
            if (!chosen) throw new Error('Choice does not match any available move');

            debugLog(
              TRACE_DEBUG_ENABLED,
              '[GameEngine.DecisionHandler] resolved elimination_target via choice',
              {
                player: decision.player,
                optionCount: eliminationMoves.length,
                selectedMoveId,
              }
            );

            return chosen;
          }
        }

        // Line decisions go to the seat's player: which line first, then for an
        // overlength line whether to collapse it all (and pay a ring) or one
        // minimum segment (free). Auto-picking the first option collapsed every
        // overlength line whole.
        if (
          decision.type === 'line_order' &&
          this.interactionManager &&
          decision.options.length > 1
        ) {
          const interaction = this.requireInteractionManager();
          const gameId = this.gameState.id;
          return chooseLineDecisionMove(
            decision.options,
            (choice) =>
              interaction.requestChoice({
                ...choice,
                ...(decision.intermediateState && {
                  intermediateState: decision.intermediateState,
                }),
              } as PlayerChoice),
            {
              gameId,
              playerNumber: decision.player,
              makeId: (kind) => generateUUID(kind, gameId, decision.player, Date.now()),
            }
          );
        }

        // RR-FIX-2026-01-15: Route region_order decisions through the interaction
        // manager so human players can explicitly choose which territory to claim.
        // Without this, territory decisions were auto-selected even during chain
        // captures, causing ring_elimination to surface at the wrong time.
        if (decision.type === 'region_order' && this.interactionManager) {
          const interaction = this.requireInteractionManager();

          // Extract choose_territory_option moves (skip skip_territory_processing for now)
          const territoryMoves = decision.options.filter(
            (m) => m.type === 'choose_territory_option' && m.disconnectedRegions?.length
          );

          // Claiming territory is optional (RR-CANON-R075): offer the skip too.
          const skipMove = decision.options.find((m) => m.type === 'skip_territory_processing');

          if (territoryMoves.length > 0) {
            const choice: RegionOrderChoice = {
              id: generateUUID('region_order', this.gameState.id, decision.player, Date.now()),
              gameId: this.gameState.id,
              playerNumber: decision.player,
              type: 'region_order',
              prompt:
                territoryMoves.length > 1
                  ? `Choose which territory region to claim (${territoryMoves.length} available). Each region costs your entire cap from a stack outside, or one buried ring after a marker slide.`
                  : 'Claim this territory region? It will cost your entire cap from a stack outside, or one buried ring after a marker slide.',
              // RR-FIX-2026-01-18: Pass intermediate state for UI broadcast (only if defined)
              ...(decision.intermediateState && { intermediateState: decision.intermediateState }),
              options: territoryMoves.map((move, index) => {
                const region = move.disconnectedRegions?.[0];
                const representative = move.to as Position;
                const option: RegionOrderChoice['options'][number] = {
                  regionId: move.id || `region-${index}`,
                  size: region?.spaces?.length ?? 0,
                  representativePosition: representative,
                  moveId: move.id,
                };
                // Only include spaces if defined (exactOptionalPropertyTypes)
                if (region?.spaces) {
                  option.spaces = region.spaces;
                }
                return option;
              }),
            };
            if (skipMove) {
              choice.options.push({
                regionId: 'skip',
                size: 0,
                representativePosition: { x: 0, y: 0 },
                moveId: skipMove.id,
              });
            }

            const response: PlayerChoiceResponseFor<RegionOrderChoice> =
              await interaction.requestChoice(choice);
            const selectedMoveId = response.selectedOption.moveId;
            if (
              skipMove &&
              ((selectedMoveId && skipMove.id && selectedMoveId === skipMove.id) ||
                response.selectedOption.regionId === 'skip')
            ) {
              return skipMove;
            }

            const chosen =
              (selectedMoveId
                ? territoryMoves.find((m) => Boolean(m.id) && m.id === selectedMoveId)
                : undefined) ??
              territoryMoves.find((m) => {
                const to = m.to as Position | undefined;
                return (
                  to &&
                  to.x === response.selectedOption.representativePosition.x &&
                  to.y === response.selectedOption.representativePosition.y
                );
              });
            if (!chosen) throw new Error('Choice does not match any available move');

            debugLog(
              TRACE_DEBUG_ENABLED,
              '[GameEngine.DecisionHandler] resolved region_order via choice',
              {
                player: decision.player,
                optionCount: territoryMoves.length,
                selectedMoveId,
              }
            );

            return chosen;
          }
          // If no territory moves (only skip option), fall through to auto-resolve
        }

        // For core move-driven decision types where the backend should behave
        // like an AI host in the absence of a real PlayerInteractionManager,
        // auto-select the first available option. This mirrors the
        // the standalone deterministic handler and preserves the
        // semantics of the shared orchestrator while avoiding HOST_REJECTED_MOVE
        // errors in soak/diagnostic runs.
        // RR-FIX-2026-01-10: Added 'line_elimination_required' to auto-resolvable types.
        // This decision type is now populated with actual elimination moves.
        const autoResolvableTypes: string[] = [
          'elimination_target',
          'line_order',
          'region_order', // Kept for fallback when no interaction manager / no territory moves
          'line_elimination_required',
        ];

        if (autoResolvableTypes.includes(decision.type)) {
          // Rare defensive case: an elimination_target / ordering decision with
          // zero options indicates a structurally inconsistent state from the
          // orchestrator's perspective (for example, a pending self-elimination
          // but no eligible stacks). For soak/diagnostic hosts we treat this as
          // a no-op decision rather than a hard HOST_REJECTED_MOVE error.
          if (decision.options.length === 0) {
            if (
              decision.type === 'elimination_target' ||
              decision.type === 'line_elimination_required'
            ) {
              debugLog(
                TRACE_DEBUG_ENABLED,
                `[GameEngine.DecisionHandler] ${decision.type} decision with no options; returning no-op elimination move`,
                {
                  type: decision.type,
                  player: decision.player,
                }
              );

              const noopMove: Move = {
                id: `noop-eliminate-${Date.now()}`,
                type: 'eliminate_rings_from_stack',
                player: decision.player,
                // Use a harmless sentinel coordinate that is extremely unlikely
                // to host a real stack; applyEliminateRingsFromStackDecision will
                // treat this as a no-op when no stack exists at this position.
                to: { x: 0, y: 0 },
                eliminationContext:
                  decision.type === 'line_elimination_required' ? 'line' : 'territory',
                timestamp: new Date(),
                thinkTime: 0,
                moveNumber: 0,
              };

              return noopMove;
            }

            throw new Error(
              `DecisionHandler.requestDecision received ${decision.type} decision with no options`
            );
          }

          const choice = decision.options[0];

          debugLog(TRACE_DEBUG_ENABLED, '[GameEngine.DecisionHandler] auto-resolving decision', {
            type: decision.type,
            player: decision.player,
            optionCount: decision.options.length,
          });

          return choice;
        }

        // For all other decision types (including any future additions that
        // should be handled explicitly by transports/UI), preserve the previous
        // behaviour and throw so wiring bugs are not silently hidden.
        throw new Error(
          `DecisionHandler.requestDecision called for ${decision.type} - ` +
            `decisions should be handled via explicit Moves in move-driven mode`
        );
      },
    };

    // EventEmitter for adapter events - captures decision_resolved events
    // so that decision moves can be recorded in move history.
    const eventEmitter: AdapterEventEmitter = {
      emit: (event: string, payload?: unknown) => {
        // RR-FIX-2026-01-18: Capture decision-resolved moves for history recording.
        // When territory or elimination decisions are resolved, the orchestrator emits
        // a decision_resolved event with the chosen move. We need to track these so
        // they can be added to moveHistory (otherwise they're processed internally
        // by the orchestrator but never recorded).
        if (event === 'game:processing_event' && payload) {
          const procEvent = payload as { type?: string; payload?: { chosenMove?: Move } };
          if (procEvent.type === 'decision_resolved' && procEvent.payload?.chosenMove) {
            onDecisionResolved?.(procEvent.payload.chosenMove);
          }
        }
      },
    };

    // Build deps object - only include debugHook if defined (for exactOptionalPropertyTypes)
    const deps = {
      stateAccessor,
      decisionHandler,
      eventEmitter,
      ...(this.debugCheckpointHook ? { debugHook: this.debugCheckpointHook } : {}),
      replayMode: this.replayMode || this.recovering,
      strictReplay: this.recovering,
    };

    return new TurnEngineAdapter(deps);
  }

  /**
   * Process a move via the TurnEngineAdapter, delegating rules logic to
   * the shared orchestrator. This is called when useOrchestratorAdapter is true.
   */
  private async processMoveViaAdapter(
    move: Omit<Move, 'id' | 'timestamp' | 'moveNumber'>
  ): Promise<{
    success: boolean;
    error?: string;
    gameState?: GameState;
    gameResult?: GameResult;
  }> {
    const beforeStateForHistory = this.getGameState();

    // Create the full move with generated fields
    const fullMove: Move = {
      ...move,
      id: generateUUID('move', this.gameState.id, this.gameState.moveHistory.length + 1),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: this.gameState.moveHistory.length + 1,
    };

    // RR-FIX-2026-01-18: Collect decision-resolved moves (e.g., territory claims,
    // ring eliminations) so they can be added to moveHistory. Without this, these
    // moves are processed by the orchestrator but never recorded.
    const decisionMoves: Move[] = [];
    const onDecisionResolved = (chosenMove: Move) => {
      decisionMoves.push(chosenMove);
    };

    // Create the adapter and process the move
    const adapter = this.createAdapterForCurrentGame(onDecisionResolved);

    try {
      const result = await adapter.processMove(fullMove);

      if (!result.success) {
        // DEBUG: Log orchestrator error for debugging Category C failures
        logger.warn('Orchestrator rejected move', {
          component: 'GameEngine.processMoveViaAdapter',
          moveType: fullMove.type,
          player: fullMove.player,
          from: fullMove.from,
          captureTarget: fullMove.captureTarget,
          to: fullMove.to,
          error: result.error,
          currentPhase: this.gameState.currentPhase,
          currentPlayer: this.gameState.currentPlayer,
          stackCount: this.gameState.board.stacks.size,
        });

        // Record unsuccessful orchestrator move for rollout metrics
        getMetricsService().recordOrchestratorMove('orchestrator', 'error');

        return {
          success: false,
          error: result.error || 'Move rejected by orchestrator',
          gameState: this.getGameState(),
        };
      }

      // Record a successful orchestrator operation for rollout/circuit breaker
      orchestratorRollout.recordSuccess();
      getMetricsService().recordOrchestratorMove('orchestrator', 'success');

      // The adapter has already updated this.gameState via stateAccessor.
      // Now handle post-processing that GameEngine is responsible for:

      // A player may leave in the middle of their own turn.
      const departure = isDeparture(fullMove.type);
      if (departure) this.clearTurnInProgress();

      // Add move to history
      this.gameState.moveHistory.push(fullMove);
      this.gameState.lastMoveAt = new Date();

      // Record structured history entry
      this.appendHistoryEntry(beforeStateForHistory, fullMove);

      // RR-FIX-2026-01-18: Add decision-resolved moves to history.
      // These are territory claims, ring eliminations, etc. that were resolved
      // during orchestrator processing. Each gets its own moveNumber.
      for (const decisionMove of decisionMoves) {
        const moveWithNumber: Move = {
          ...decisionMove,
          moveNumber: this.gameState.moveHistory.length + 1,
          timestamp: decisionMove.timestamp ?? new Date(),
        };
        this.gameState.moveHistory.push(moveWithNumber);

        debugLog(
          flagEnabled('RINGRIFT_TRACE_DEBUG'),
          '[GameEngine.processMoveViaAdapter] recorded decision move to history',
          {
            moveType: moveWithNumber.type,
            player: moveWithNumber.player,
            moveNumber: moveWithNumber.moveNumber,
          }
        );
      }

      // Check for game end - victoryResult is set if game is over
      if (result.victoryResult) {
        // The winning turn may have begun with a capture chain. Saving it as
        // still open would disagree with the replay when the game is reopened.
        this.chainCaptureState = undefined;

        // Game is over - update the player who made the final move's time (for accurate final state)
        // but don't touch clocks while recovering and always stop all timers on live victory.
        if (!this.recovering) {
          const elapsed = this.clockManager.stopTimerAndGetElapsed(fullMove.player);
          this.stopClocks();
          const player = this.gameState.players.find((p) => p.playerNumber === fullMove.player);
          if (player && elapsed > 0) {
            const incrementMs = (this.gameState.timeControl?.increment ?? 0) * 1000;
            player.timeRemaining = Math.max(0, player.timeRemaining - elapsed + incrementMs);
          }
        }

        return {
          success: true,
          gameState: this.getGameState(),
          gameResult: this.withRanking(result.victoryResult),
        };
      }

      // Handle pending chain capture decision from orchestrator.
      // When processTurnAsync returns with status 'awaiting_decision' for
      // a chain_capture decision type, we need to set up the internal
      // chainCaptureState so that subsequent getValidMoves() returns
      // continue_capture_segment moves and makeMove() accepts them.
      //
      // NOTE: The adapter wraps processTurnAsync which now returns early
      // for chain_capture decisions. We detect this via the returned error
      // containing the pending decision info, OR we can check the result
      // state for chain capture indicators.
      //
      // After a capture move, if chain continuation is available, the
      // orchestrator sets gameState.currentPhase to something (typically
      // stays in movement/capture context). We detect chain continuation
      // by checking if the move was a capture and if further captures
      // are available from the landing position.
      // Only while the capturing player's turn is still in a capture phase:
      // if the orchestrator already ended the chain (and went on to line or
      // territory processing, or passed the turn), asking about captures in
      // that later position could "continue" a finished chain on the next
      // player's turn (phase chain_capture for the wrong player, then every
      // move rejected).
      const stillCapturing =
        this.gameState.currentPlayer === fullMove.player &&
        (this.gameState.currentPhase === 'chain_capture' ||
          this.gameState.currentPhase === 'capture' ||
          this.gameState.currentPhase === 'movement');
      if (!stillCapturing) {
        this.chainCaptureState = undefined;
      }
      if (
        (fullMove.type === 'overtaking_capture' || fullMove.type === 'continue_capture_segment') &&
        fullMove.to &&
        stillCapturing
      ) {
        // Check if chain continuation is available from the landing position
        // using the shared CaptureAggregate which provides a cleaner interface
        const continuationInfo = getChainCaptureContinuationInfo(
          this.gameState,
          fullMove.player,
          fullMove.to
        );

        if (continuationInfo.mustContinue) {
          // Set up chain capture state for GameEngine's internal tracking
          // Capture the cap height of the captured target for proper state
          const targetStack = fullMove.captureTarget
            ? this.boardManager.getStack(fullMove.captureTarget, beforeStateForHistory.board)
            : undefined;
          const capturedCapHeight = targetStack ? targetStack.capHeight : 0;

          this.chainCaptureState = updateChainCaptureStateAfterCapture(
            this.chainCaptureState,
            fullMove,
            capturedCapHeight
          );

          if (this.chainCaptureState) {
            this.chainCaptureState.availableMoves = continuationInfo.availableContinuations;
          }

          // Set phase to chain_capture so getValidMoves returns continue_capture_segment moves
          this.gameState.currentPhase = 'chain_capture';

          // Player's timer continues running - don't restart it for chain captures.
          // Increment is only applied after the full turn completes.

          return {
            success: true,
            gameState: this.getGameState(),
          };
        } else {
          // Chain is exhausted; clear any stale chain state
          this.chainCaptureState = undefined;
        }
      }

      // Last player standing (RR-CANON-R172). The orchestrator does not
      // track rounds, so hosted games never ended this way (the sandbox and
      // Python do). At the start of each new turn, record whether the new
      // player has a real action, and end the game when one player alone has
      // had real actions for the required number of full rounds.
      if (startsNextTurn(this.gameState, fullMove)) {
        const lpsWinner = this.lastPlayerStandingWinnerAtTurnStart();
        // An older recording may go on past a win: see isLastPlayerWithRings.
        if (lpsWinner !== undefined && this.recordedMovesLeft === 0) {
          const elapsed = this.recovering
            ? 0
            : this.clockManager.stopTimerAndGetElapsed(fullMove.player);
          const mover = this.gameState.players.find((p) => p.playerNumber === fullMove.player);
          if (mover && elapsed > 0) {
            const incrementMs = (this.gameState.timeControl?.increment ?? 0) * 1000;
            mover.timeRemaining = Math.max(0, mover.timeRemaining - elapsed + incrementMs);
          }
          const { gameResult } = this.endGame(lpsWinner, 'last_player_standing');
          this._lpsState = createLpsTrackingState();
          return {
            success: true,
            gameState: this.getGameState(),
            gameResult,
          };
        }
      }

      // Transition timer: stop previous player's timer (updating their time with increment),
      // then start the next player's timer
      // When someone leaves off turn, the running clock is another player's.
      if (
        !this.recovering &&
        !(departure && beforeStateForHistory.currentPlayer === this.gameState.currentPlayer)
      )
        this.transitionPlayerTimer(fullMove.player, this.gameState.currentPlayer);

      return {
        success: true,
        gameState: this.getGameState(),
      };
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : String(err);

      // Record orchestrator error for rollout/circuit breaker tracking
      orchestratorRollout.recordError();
      getMetricsService().recordOrchestratorMove('orchestrator', 'error');

      return {
        success: false,
        error: `Adapter error: ${errorMessage}`,
        gameState: this.getGameState(),
      };
    }
  }

  getGameState(options?: { liveClocks?: boolean }): GameState {
    const state = this.gameState;

    // Deep-clone the board and key collections so tests (especially the
    // AI simulation debug harness) see true pre/post snapshots rather
    // than views that can be mutated via shared Maps.
    const board = state.board;
    const clonedBoard = {
      ...board,
      stacks: new Map(
        Array.from(board.stacks.entries(), ([key, stack]) => [
          key,
          {
            ...stack,
            position: { ...stack.position },
            rings: [...stack.rings],
          },
        ])
      ),
      markers: new Map(
        Array.from(board.markers.entries(), ([key, marker]) => [
          key,
          {
            ...marker,
            position: { ...marker.position },
          },
        ])
      ),
      collapsedSpaces: new Map(board.collapsedSpaces),
      territories: new Map(
        Array.from(board.territories.entries(), ([key, territory]) => [
          key,
          {
            ...territory,
            spaces: territory.spaces.map((p) => ({ ...p })),
          },
        ])
      ),
      formedLines: board.formedLines.map((line) => ({
        ...line,
        positions: line.positions.map((p) => ({ ...p })),
        direction: { ...line.direction },
      })),
      eliminatedRings: { ...board.eliminatedRings },
    };

    const clonedPlayers = state.players.map((p) => ({ ...p }));
    // Only outgoing views include elapsed time. Internal snapshots, replay and
    // persistence use the stored balance, settled once when this clock stops.
    if (options?.liveClocks && state.gameStatus === 'active') {
      const active = clonedPlayers.find((p) => p.playerNumber === state.currentPlayer);
      if (active && active.type !== 'ai') {
        active.timeRemaining = Math.max(
          0,
          active.timeRemaining - this.clockManager.elapsedMs(active.playerNumber)
        );
      }
    }

    // Normalise totalRingsEliminated for external snapshots so that it
    // always reflects the sum of board.eliminatedRings. This keeps the
    // S-invariant bookkeeping (S = markers + collapsed + eliminated)
    // consistent for parity/debug tooling even if internal counters
    // drift transiently during complex elimination sequences.
    const eliminatedFromBoard = Object.values(clonedBoard.eliminatedRings ?? {}).reduce(
      (sum, value) => sum + value,
      0
    );

    return {
      ...state,
      totalRingsEliminated: eliminatedFromBoard,
      board: clonedBoard,
      moveHistory: [...state.moveHistory],
      history: [...state.history],
      players: clonedPlayers,
      spectators: [...state.spectators],
      // Include LPS tracking summary for client display (RR-CANON-R172)
      lpsTracking: this.getLpsTrackingSummary(),
      // RR-CANON-R093: Include must-move constraint for AI move generation
      // and client display. This ensures captures are only allowed from the
      // stack that just moved/was placed upon. The orchestrator keeps the
      // live value on the state; the engine field is only set on older paths,
      // and reporting it alone dropped the constraint after every placement.
      mustMoveFromStackKey: this.mustMoveFromStackKey ?? state.mustMoveFromStackKey,
    };
  }

  /** Only persist replay checks. Move caches and the live Set of visited
   * positions are derived by replay and do not round-trip through JSON. */
  public getInternalStateForPersistence() {
    const chain = this.chainCaptureState;
    return {
      hasPlacedThisTurn: this.hasPlacedThisTurn,
      mustMoveFromStackKey: this.mustMoveFromStackKey,
      chainCaptureState: chain && {
        playerNumber: chain.playerNumber,
        startPosition: chain.startPosition,
        currentPosition: chain.currentPosition,
        segments: chain.segments,
      },
      pendingTerritorySelfElimination: this.pendingTerritorySelfElimination,
      pendingLineRewardElimination: this.pendingLineRewardElimination,
      swapSidesApplied: this._swapSidesApplied,
      pendingLeavers: this.pendingLeavers.length ? [...this.pendingLeavers] : undefined,
    };
  }

  public getPendingLeavers(): readonly number[] {
    return this.pendingLeavers;
  }

  /** The moves do not show who is waiting to leave, so replay cannot rebuild it. */
  public restorePendingLeavers(saved: unknown): void {
    if (saved === undefined) return;
    if (
      !Array.isArray(saved) ||
      new Set(saved).size !== saved.length ||
      !saved.every((seat) => this.canStillLeave(seat))
    )
      throw new Error('Invalid saved departures');
    this.pendingLeavers = [...saved];
  }

  /** Older checkpoints omit some checks and include lossy JSON caches.
   * Never replace validated engine state with the serialized object. */
  public verifyInternalStateAfterReplay(
    snapshot: Partial<ReturnType<GameEngine['getInternalStateForPersistence']>>,
    finished = false
  ): void {
    const actual = this.getInternalStateForPersistence();
    for (const key of Object.keys(actual) as (keyof typeof actual)[]) {
      if (snapshot[key] === undefined) continue;
      // Games won in the turn of a capture chain used to be saved with that chain
      // still open. In a finished game nothing can follow from it, so ignore it.
      if (finished && key === 'chainCaptureState' && !actual[key]) continue;
      let saved = snapshot[key];
      if (key === 'chainCaptureState' && snapshot.chainCaptureState) {
        const { playerNumber, startPosition, currentPosition, segments } =
          snapshot.chainCaptureState;
        saved = { playerNumber, startPosition, currentPosition, segments };
      }
      const expected = actual[key];
      if (
        expected === undefined ||
        !isDeepStrictEqual(saved, JSON.parse(JSON.stringify(expected)))
      ) {
        throw new Error('Checkpoint disagrees with replay for ' + key);
      }
    }
  }

  /**
   * Helper to ensure that a PlayerInteractionManager is available when
   * attempting to perform any player-facing choice. This keeps the core
   * engine decoupled from transport/UI while still enforcing that choices
   * cannot be resolved silently once integration is enabled.
   */
  private requireInteractionManager(): PlayerInteractionManager {
    if (!this.interactionManager) {
      throw new Error('PlayerInteractionManager is required for player choice operations');
    }
    return this.interactionManager;
  }

  /** Rebuild from immutable move rows with clocks and choice handlers suspended. */
  async recoverMoves(moves: Move[]): Promise<GameResult | undefined> {
    let terminal: GameResult | undefined;
    if (this.gameState.moveHistory.length) throw new Error('Recovery requires a fresh engine');
    this.recovering = true;
    this.gameState.gameStatus = 'active';
    try {
      for (const [index, move] of moves.entries()) {
        if (
          this.gameState.gameStatus !== 'active' ||
          move.moveNumber !== index + 1 ||
          (move.player !== this.gameState.currentPlayer &&
            !(isDeparture(move.type) && playsOnAfterDeparture(this.gameState)))
        )
          throw new Error('Invalid replay sequence at move ' + (index + 1));
        // A third square coordinate would collapse a different map key while
        // still spending the saved recovery payment. Older rows may store null.
        const { board } = this.gameState;
        if (
          move.type === 'recovery_slide' &&
          (board.type === 'square8' || board.type === 'square19') &&
          ![move.from, move.to].every(
            (pos) =>
              hasBoardCoordinates(pos, board.type) && isValidPosition(pos, board.type, board.size)
          )
        ) {
          throw new Error('Invalid recovery coordinates at move ' + (index + 1));
        }
        this.recordedMovesLeft = moves.length - index - 1;
        const result = await this.makeMove(move);
        if (!result.success || this.gameState.moveHistory.length !== index + 1) {
          throw new Error(
            'Replay failed at move ' + (index + 1) + ' — ' + (result.error ?? 'extra decision')
          );
        }
        terminal = result.gameResult;
        this.gameState.moveHistory[index] = move;
        this.gameState.lastMoveAt = move.timestamp;
      }
    } finally {
      this.recovering = false;
      this.recordedMovesLeft = 0;
    }
    return terminal;
  }

  /** Overlay only host decisions that are not moves. A rules win has
   * to agree with the terminal board rebuilt from the move stream. */
  restoreRecordedResult(
    result: GameResult,
    replayed: GameResult | undefined,
    abandoned = false
  ): void {
    const s = this.gameState;
    if (result.winner !== undefined && !s.players.some((p) => p.playerNumber === result.winner))
      throw new Error('Invalid saved winner seat');
    if (s.gameStatus === 'completed' || replayed) {
      if (!replayed || replayed.reason !== result.reason)
        throw new Error('Recorded result reason disagrees with replay');
      if (s.winner !== result.winner || replayed.winner !== result.winner)
        throw new Error('Recorded winner disagrees with replay');
    } else {
      const olderLastPlayerWin =
        result.reason === 'last_player_standing' && isLastPlayerWithRings(s, result.winner);
      if (!olderLastPlayerWin && !['timeout', 'resignation', 'abandonment'].includes(result.reason))
        throw new Error('Recorded result requires a terminal replay');
      if (result.reason !== 'abandonment' && result.winner === undefined)
        throw new Error('Missing winner for host result');
      if (
        result.reason === 'timeout' &&
        (!s.players.some((p) => p.playerNumber === s.currentPlayer && p.type === 'human') ||
          result.winner !== winnerAfterDeparture(s, s.currentPlayer))
      )
        throw new Error('Timeout winner disagrees with running clock');
    }
    if (!matchesFinalScore(result.finalScore, replayed?.finalScore ?? scorePosition(s)))
      throw new Error('Recorded score disagrees with replay');
    this.stopClocks();
    s.currentPhase = 'game_over';
    s.gameStatus = abandoned ? 'abandoned' : 'completed';
    s.winner = result.winner;
  }

  setLocalOpponent(id: string): void {
    const player = this.gameState.players.find((p) => p.type === 'ai' && p.id === id);
    if (!player) return;
    player.username = 'Local AI (weaker)';
    player.aiProfile = { difficulty: player.aiDifficulty ?? 5, mode: 'local_heuristic' };
  }

  restorePlayerClocks(
    players: Pick<Player, 'id' | 'timeRemaining' | 'playerNumber' | 'type'>[]
  ): void {
    if (!Array.isArray(players) || players.length !== this.gameState.players.length)
      throw new Error('Incomplete saved clocks');
    const validatedUpdates: Array<{ player: Player; timeRemaining: number }> = [];
    for (const player of this.gameState.players) {
      const saved = players.find((p) => p?.id === player.id);
      if (
        !saved ||
        saved.type !== player.type ||
        saved.playerNumber !== player.playerNumber ||
        !Number.isFinite(saved.timeRemaining) ||
        saved.timeRemaining < 0
      )
        throw new Error('Invalid saved player clock');
      validatedUpdates.push({ player, timeRemaining: saved.timeRemaining });
    }
    for (const { player, timeRemaining } of validatedUpdates) {
      player.timeRemaining = timeRemaining;
    }
  }

  startGame(): boolean {
    if (
      this.gameState.gameStatus === 'completed' ||
      this.gameState.gameStatus === 'abandoned' ||
      this.gameState.players.length === 0
    ) {
      return false;
    }

    // Check if all players are ready
    const allReady = this.gameState.players.every((p) => p.isReady);
    if (!allReady) {
      return false;
    }

    this.gameState.gameStatus = 'active';
    this.gameState.lastMoveAt = new Date();

    // Start the first player's timer
    this.startPlayerTimer(this.gameState.currentPlayer);

    return true;
  }

  /**
   * Internal no-op hook to keep selected helper methods referenced so that
   * ts-node/TypeScript with noUnusedLocals can compile the server in dev
   * without treating them as dead code. This has no impact on runtime
   * behaviour; it only preserves helpers for parity/debug tooling and
   * future rule-engine extensions.
   */
  private _debugUseInternalHelpers(): void {
    // These void-accesses mark the helpers as "used" from the compiler's
    // perspective without invoking them.
    // processLineFormations removed Feb 2026 (deprecation cleanup)

    // Keep selected shared helpers and adapter types referenced so that
    // ts-node/TypeScript with noUnusedLocals can compile backend entry
    // points (including orchestrator soak harnesses) without treating
    // them as dead code. These are intentionally no-ops.
    void filterProcessableTerritoryRegions;

    const _debugAdapterResult: AdapterMoveResult | null = null;
    void _debugAdapterResult;
  }

  /**
   * Append a structured history entry for a canonical move applied to the
   * engine. This is the primary hook used by parity/debug tooling; it is
   * intentionally side-effect-free with respect to core rules logic.
   */
  private appendHistoryEntry(before: GameState, action: Move): void {
    const after = this.getGameState();

    // Raw snapshots based purely on the underlying GameState. These are
    // used as a diagnostic reference, but the history entry itself is
    // normalised to match the geometric board summaries so that
    // progress.collapsed and progress.markers can never silently drift
    // out of sync with the recorded board geometry.
    const rawProgressBefore = computeProgressSnapshot(before);
    const rawProgressAfter = computeProgressSnapshot(after);

    const boardBeforeSummary = summarizeBoard(before.board);
    const boardAfterSummary = summarizeBoard(after.board);

    const progressBefore = {
      markers: boardBeforeSummary.markers.length,
      collapsed: boardBeforeSummary.collapsedSpaces.length,
      eliminated: rawProgressBefore.eliminated,
      S:
        boardBeforeSummary.markers.length +
        boardBeforeSummary.collapsedSpaces.length +
        rawProgressBefore.eliminated,
    };

    const progressAfter = {
      markers: boardAfterSummary.markers.length,
      collapsed: boardAfterSummary.collapsedSpaces.length,
      eliminated: rawProgressAfter.eliminated,
      S:
        boardAfterSummary.markers.length +
        boardAfterSummary.collapsedSpaces.length +
        rawProgressAfter.eliminated,
    };

    // Defensive diagnostic: under trace-debug runs, detect any mismatch
    // between the raw S-invariant counts (from GameState) and the
    // geometry implied by the board summaries. This continues to surface
    // bookkeeping drift for debugging, while the stored history entry is
    // always consistent with its own boardBefore/After summaries.
    const TRACE_DEBUG_ENABLED = flagEnabled('RINGRIFT_TRACE_DEBUG');

    if (TRACE_DEBUG_ENABLED) {
      const collapsedFromBoard = boardAfterSummary.collapsedSpaces.length;
      const markersFromBoard = boardAfterSummary.markers.length;

      // Compare board-level vs player-level elimination accounting so we can
      // spot drift between the S notion used by the soak harness
      // (totalRingsEliminated / board.eliminatedRings) and the orchestrator's
      // internal view (players[].eliminatedRings).
      const eliminatedFromBoardBefore = Object.values(before.board.eliminatedRings ?? {}).reduce(
        (sum, value) => sum + value,
        0
      );
      const eliminatedFromBoardAfter = Object.values(after.board.eliminatedRings ?? {}).reduce(
        (sum, value) => sum + value,
        0
      );
      const eliminatedFromPlayersBefore = before.players.reduce(
        (sum, p) => sum + (p.eliminatedRings ?? 0),
        0
      );
      const eliminatedFromPlayersAfter = after.players.reduce(
        (sum, p) => sum + (p.eliminatedRings ?? 0),
        0
      );

      const sPlayersBefore =
        boardBeforeSummary.markers.length +
        boardBeforeSummary.collapsedSpaces.length +
        eliminatedFromPlayersBefore;
      const sPlayersAfter =
        boardAfterSummary.markers.length +
        boardAfterSummary.collapsedSpaces.length +
        eliminatedFromPlayersAfter;

      // Strict S-invariant trace: log any decrease in the canonical S that the
      // soak harness observes (markers + collapsed + eliminated-from-board)
      // while the game remains active. This is the primary signal we're
      // chasing in orchestrator soak debugging.
      if (
        before.gameStatus === 'active' &&
        after.gameStatus === 'active' &&
        progressAfter.S < progressBefore.S
      ) {
        logger.warn('S-invariant decreased during active game', {
          component: 'GameEngine.appendHistoryEntry',
          invariantType: 'STRICT_S_INVARIANT_DECREASE',
          moveNumber: action.moveNumber,
          actor: action.player,
          phaseBefore: before.currentPhase,
          phaseAfter: after.currentPhase,
          statusBefore: before.gameStatus,
          statusAfter: after.gameStatus,
          progressBefore,
          progressAfter,
          eliminatedFromBoardBefore,
          eliminatedFromBoardAfter,
          eliminatedFromPlayersBefore,
          eliminatedFromPlayersAfter,
          sPlayersBefore,
          sPlayersAfter,
          stateHashBefore: hashGameState(before),
          stateHashAfter: hashGameState(after),
        });
        // Record an orchestrator-related invariant violation for S decreasing.
        getMetricsService().recordOrchestratorInvariantViolation('S_INVARIANT_DECREASED');
      }

      // Detect non-monotone totalRingsEliminated accounting even when S itself
      // does not decrease. This surfaces cases where elimination bookkeeping
      // drifts but markers/collapsed compensate, which is still a strict
      // invariant violation for the orchestrator rollout.
      if (
        before.gameStatus === 'active' &&
        after.gameStatus === 'active' &&
        eliminatedFromBoardAfter < eliminatedFromBoardBefore
      ) {
        logger.warn('Total rings eliminated decreased', {
          component: 'GameEngine.appendHistoryEntry',
          invariantType: 'TOTAL_RINGS_ELIMINATED_DECREASED',
          moveNumber: action.moveNumber,
          actor: action.player,
          phaseBefore: before.currentPhase,
          phaseAfter: after.currentPhase,
          statusBefore: before.gameStatus,
          statusAfter: after.gameStatus,
          eliminatedFromBoardBefore,
          eliminatedFromBoardAfter,
          stateHashBefore: hashGameState(before),
          stateHashAfter: hashGameState(after),
        });
        getMetricsService().recordOrchestratorInvariantViolation(
          'TOTAL_RINGS_ELIMINATED_DECREASED'
        );
      }

      // Log when board-level and player-level elimination accounting diverge
      // even if S itself does not decrease. This helps diagnose cases where
      // one view of S is monotone while the other is not.
      if (eliminatedFromBoardAfter !== eliminatedFromPlayersAfter) {
        logger.debug('S-elimination bookkeeping mismatch', {
          component: 'GameEngine.appendHistoryEntry',
          moveNumber: action.moveNumber,
          actor: action.player,
          phaseBefore: before.currentPhase,
          phaseAfter: after.currentPhase,
          statusBefore: before.gameStatus,
          statusAfter: after.gameStatus,
          eliminatedFromBoardBefore,
          eliminatedFromBoardAfter,
          eliminatedFromPlayersBefore,
          eliminatedFromPlayersAfter,
          sFromBoardBefore: progressBefore.S,
          sFromBoardAfter: progressAfter.S,
          sFromPlayersBefore: sPlayersBefore,
          sFromPlayersAfter: sPlayersAfter,
          stateHashBefore: hashGameState(before),
          stateHashAfter: hashGameState(after),
        });
      }

      if (
        collapsedFromBoard !== rawProgressAfter.collapsed ||
        markersFromBoard !== rawProgressAfter.markers
      ) {
        logger.debug('S-invariant debug mismatch', {
          component: 'GameEngine.appendHistoryEntry',
          moveNumber: action.moveNumber,
          actor: action.player,
          phaseAfter: after.currentPhase,
          statusAfter: after.gameStatus,
          rawProgressAfter,
          countsFromBoardSummary: {
            markers: markersFromBoard,
            collapsed: collapsedFromBoard,
          },
          stateHashAfter: hashGameState(after),
        });
      }
    }

    const entry: GameHistoryEntry = {
      moveNumber: action.moveNumber,
      action,
      actor: action.player,
      phaseBefore: before.currentPhase,
      phaseAfter: after.currentPhase,
      statusBefore: before.gameStatus,
      statusAfter: after.gameStatus,
      progressBefore,
      progressAfter,
      stateHashBefore: hashGameState(before),
      stateHashAfter: hashGameState(after),
      boardBeforeSummary,
      boardAfterSummary,
    };

    const history: GameHistoryEntry[] = [...this.gameState.history, entry];
    this.gameState = {
      ...this.gameState,
      history,
    };
  }

  async makeMove(move: Omit<Move, 'id' | 'timestamp' | 'moveNumber'>): Promise<{
    success: boolean;
    error?: string;
    gameState?: GameState;
    gameResult?: GameResult;
  }> {
    // Special meta-move: swap_sides (pie rule) for 2-player games.
    // This is handled entirely in the backend engine and never routed
    // through the shared orchestrator or Python rules engine.
    if (move.type === 'swap_sides') {
      return this.applySwapSidesMove(move.player);
    }

    // Nobody can leave by submitting a move: see playOnWithout.
    if (isDeparture(move.type)) {
      return this.recovering
        ? this.processMoveViaAdapter(move)
        : { success: false, error: 'Leaving a game is not a move' };
    }

    // When a chain capture is in progress, only follow-up capture segments
    // chosen as explicit continue_capture_segment moves from the current
    // chain position are legal until no options remain.
    if (this.chainCaptureState) {
      const state = this.chainCaptureState;

      // All moves during a chain must be made by the same player.
      if (move.player !== state.playerNumber) {
        return {
          success: false,
          error: 'Chain capture in progress: only the capturing player may move',
        };
      }

      // During a chain, only continue_capture_segment moves from the current
      // position are allowed. Ending a chain early is not permitted by the
      // rules; the chain ends only when no further captures are available.
      if (
        move.type !== 'continue_capture_segment' ||
        !move.from ||
        positionToString(move.from) !== positionToString(state.currentPosition)
      ) {
        return {
          success: false,
          error: 'Chain capture in progress: must continue capturing with the same stack',
        };
      }
    } else {
      // Defensive: it is not legal to start a chain with a
      // continue_capture_segment move when no chain is active.
      if (move.type === 'continue_capture_segment') {
        return {
          success: false,
          error: 'No chain capture in progress for continue_capture_segment move',
        };
      }
    }

    // Enforce must-move origin when a placement has occurred this turn.
    if (this.mustMoveFromStackKey) {
      const moveFromKey = move.from ? positionToString(move.from) : undefined;

      const isMovementOrCaptureType =
        move.type === 'move_stack' ||
        move.type === 'overtaking_capture' ||
        move.type === 'continue_capture_segment';

      if (isMovementOrCaptureType && (!moveFromKey || moveFromKey !== this.mustMoveFromStackKey)) {
        return {
          success: false,
          error: 'You must move the stack that was just placed or updated this turn',
        };
      }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // ORCHESTRATOR ADAPTER DELEGATION
    // ═══════════════════════════════════════════════════════════════════════
    // All move processing is delegated to TurnEngineAdapter which wraps the
    // canonical shared orchestrator (processTurnAsync). The legacy
    // RuleEngine-based pipeline has been removed.
    // ═══════════════════════════════════════════════════════════════════════
    const result = await this.processMoveViaAdapter(move);
    return result.success && this.pendingLeavers.length > 0
      ? { ...result, ...(await this.applyPendingLeavers(result)), gameState: this.getGameState() }
      : result;
  }

  /**
   * Enumerate all valid capture moves from a given position for the
   * specified player by ray-walking in each movement direction and
   * validating each candidate via RuleEngine.
   *
   * This helper delegates to the shared CaptureAggregate which provides
   * the canonical source for chain-continuation options; the unified Move
   * model simply re-labels these as 'continue_capture_segment' during
   * the dedicated 'chain_capture' phase.
   */
  private getCaptureOptionsFromPosition(position: Position, playerNumber: number): Move[] {
    const continuationInfo = getChainCaptureContinuationInfo(
      this.gameState,
      playerNumber,
      position
    );
    return continuationInfo.availableContinuations;
  }

  /**
   * When multiple capture continuations are available from the current
   * chain position, use the generic PlayerChoice system to let the
   * active player choose a direction and landing. This wires the
   * CaptureDirectionChoice type into GameEngine using the
   * chainCaptureState.availableMoves list.
   *
   * NOTE: This helper does not yet automatically apply the chosen move;
   * it simply selects and returns it. Future work can integrate this
   * into a full chain-capture loop once the transport/UI flow is ready.
   */

  // Deprecated line-processing methods (processLineFormations, processOneLine)
  // removed Feb 2026. Line processing now uses the shared orchestrator via
  // applyProcessLineDecision / applyChooseLineRewardDecision in
  // lineDecisionHelpers.ts.

  /**
   * Eliminate rings from one of the player's controlled stacks
   * Rule Reference: Section 11.2 - Moving player chooses which stack cap to eliminate.
   * This helper always takes the entire cap (all consecutive top rings of the controlling
   * color), the price of a territory claim. A line costs only one ring (RR-CANON-R122). For mixed-colour stacks, this exposes buried rings; for
   * single-colour stacks with height > 1, this eliminates all rings.
   */
  private eliminatePlayerRingOrCap(player: number, stackPosition?: Position): void {
    const playerStacks = this.boardManager.getPlayerStacks(this.gameState.board, player);

    if (playerStacks.length === 0) {
      // No stacks to eliminate from, player might have rings in hand
      const playerState = this.gameState.players.find((p) => p.playerNumber === player);
      if (playerState && playerState.ringsInHand > 0) {
        // Eliminate from hand
        playerState.ringsInHand--;
        this.gameState.totalRingsEliminated++;

        // Track eliminated rings in board state
        if (!this.gameState.board.eliminatedRings[player]) {
          this.gameState.board.eliminatedRings[player] = 0;
        }
        this.gameState.board.eliminatedRings[player]++;

        // Update player state
        this.updatePlayerEliminatedRings(player, 1);
      }
      return;
    }

    // If a specific stack position is provided, try to find and use it
    if (stackPosition) {
      const targetKey = positionToString(stackPosition);
      const targetStack = playerStacks.find((s) => positionToString(s.position) === targetKey);
      if (targetStack) {
        this.eliminateFromStack(targetStack, player);
        return;
      }
    }

    // Default behaviour: eliminate from first stack
    const stack = playerStacks[0];
    this.eliminateFromStack(stack, player);
  }

  /**
   * Core elimination logic from a specific stack. Used by both the
   * default elimination path and the choice-based elimination helper.
   */
  private eliminateFromStack(stack: RingStack, player: number): void {
    // Calculate cap height
    const capHeight = calculateCapHeight(stack.rings);

    // Eliminate the entire cap (all consecutive top rings of controlling color)
    const remainingRings = stack.rings.slice(capHeight);

    // Update eliminated rings count
    this.gameState.totalRingsEliminated += capHeight;
    if (!this.gameState.board.eliminatedRings[player]) {
      this.gameState.board.eliminatedRings[player] = 0;
    }
    this.gameState.board.eliminatedRings[player] += capHeight;

    // Update player state
    this.updatePlayerEliminatedRings(player, capHeight);

    if (remainingRings.length > 0) {
      // Update stack with remaining rings
      const newStack: RingStack = {
        ...stack,
        rings: remainingRings,
        stackHeight: remainingRings.length,
        capHeight: calculateCapHeight(remainingRings),
        controllingPlayer: remainingRings[0],
      };
      this.boardManager.setStack(stack.position, newStack, this.gameState.board);
    } else {
      // Stack is now empty, remove it
      this.boardManager.removeStack(stack.position, this.gameState.board);
    }
  }

  /**
   * Update player's eliminatedRings counter
   */
  private updatePlayerEliminatedRings(playerNumber: number, count: number): void {
    const player = this.gameState.players.find((p) => p.playerNumber === playerNumber);
    if (player) {
      player.eliminatedRings += count;
    }
  }

  // Deprecated territory-processing methods (processDisconnectedRegionCore,
  // processOneDisconnectedRegion, processDisconnectedRegions) removed Feb 2026.
  // Territory processing now uses the shared orchestrator via
  // applyProcessTerritoryRegionDecision in territoryDecisionHelpers.ts.

  /**
   * Advance game through phases according to RingRift rules
   * Rule Reference: Section 4, Section 15.2
   *
   * Phase Flow:
   * 1. ring_placement (optional unless no rings on board)
   * 2. movement (required if able)
   * 3. capture (optional to start, mandatory chaining)
   * 4. line_processing (automatic)
   * 5. territory_processing (automatic)
   * 6. Next player's turn
   */
  private lastPlayerStandingWinnerAtTurnStart(): number | undefined {
    return trackTurnStartLps(this.gameState, this._lpsState, (pn) =>
      this.hasAnyRealActionForPlayer(pn)
    );
  }

  private advanceGame(): void {
    const deps: TurnEngineDeps = {
      boardManager: this.boardManager,
      ruleEngine: this.ruleEngine,
    };

    const hooks: TurnEngineHooks = {
      eliminatePlayerRingOrCap: (playerNumber: number, stackPosition?: Position) => {
        this.eliminatePlayerRingOrCap(playerNumber, stackPosition);
      },
      endGame: (winner?: number, reason?: string) => this.endGame(winner, reason),
      getLpsState: () => this._lpsState,
      setLpsState: (next) => {
        this._lpsState = next;
      },
      hasAnyRealActionForPlayer: (pn) => this.hasAnyRealActionForPlayer(pn),
      hasMaterialForPlayer: (pn) => {
        const player = this.gameState.players.find((p) => p.playerNumber === pn);
        if (!player) return false;
        const hasStacks =
          this.gameState.board.stacks.size > 0
            ? Array.from(this.gameState.board.stacks.values()).some(
                (s) => s.controllingPlayer === pn || s.rings.includes(pn)
              )
            : false;
        return player.ringsInHand > 0 || hasStacks;
      },
    };

    const turnStateBefore: PerTurnState = {
      hasPlacedThisTurn: this.hasPlacedThisTurn,
      mustMoveFromStackKey: this.mustMoveFromStackKey,
    };

    const previousPhase = this.gameState.currentPhase;

    const turnStateAfter = advanceGameForCurrentPlayer(
      this.gameState,
      turnStateBefore,
      deps,
      hooks
    );

    this.hasPlacedThisTurn = turnStateAfter.hasPlacedThisTurn;
    this.mustMoveFromStackKey = turnStateAfter.mustMoveFromStackKey;
    if (
      this.mustMoveFromStackKey === undefined &&
      turnStateAfter.mustMoveFromStackKey === undefined
    ) {
      // console.log('[GameEngine] advanceGame: mustMove cleared/remains undefined');
    } else {
      debugLog(
        flagEnabled('RINGRIFT_TRACE_DEBUG'),
        `[GameEngine] advanceGame: mustMove is ${this.mustMoveFromStackKey}`
      );
    }

    // Note: skipping players who have no stacks and no rings in hand is now
    // handled centrally by the shared turnLogic.advanceTurnAndPhase helper
    // (via TurnEngine). We rely on that shared sequencing so backend and
    // sandbox rotate turns using exactly the same material-based skipping
    // rules, avoiding host-specific double-skips.

    // Whenever we leave the territory_processing or line_processing phases
    // for the current player, clear any pending self-elimination flags so
    // the next interactive turn starts with a clean slate.
    if (
      previousPhase === 'territory_processing' &&
      this.gameState.currentPhase !== 'territory_processing'
    ) {
      this.pendingTerritorySelfElimination = false;
    }
    if (previousPhase === 'line_processing' && this.gameState.currentPhase !== 'line_processing') {
      this.pendingLineRewardElimination = false;
    }
  }

  /** Take the balance before stopping the timer. No increment or action. */
  runningHumanClock() {
    const state = this.gameState;
    if (state.gameStatus !== 'active' || !this.clockManager.hasActiveTimer(state.currentPlayer))
      return;
    const actor = state.players.find((p) => p.playerNumber === state.currentPlayer);
    if (!actor || actor.type !== 'human') return;
    return {
      checkpoint: state.moveHistory.length,
      playerId: actor.id,
      playerNumber: actor.playerNumber,
      timeRemaining: Math.max(
        0,
        actor.timeRemaining - this.clockManager.elapsedMs(actor.playerNumber)
      ),
    };
  }

  /** A retired session must never time out a player in its replacement. */
  public stopClocks(): void {
    this.clockManager.stopAllTimers();
  }

  private startPlayerTimer(playerNumber: number): void {
    const player = this.gameState.players.find((p) => p.playerNumber === playerNumber);
    if (!player) return;

    this.clockManager.startTimer({
      playerNumber,
      timeRemaining: player.timeRemaining,
      isAI: player.type === 'ai',
    });
  }

  /**
   * Stop the current player's timer, update their remaining time (with increment),
   * and start the next player's timer.
   */
  private transitionPlayerTimer(fromPlayer: number, toPlayer: number): void {
    // Stop the current player's timer and get elapsed time
    const elapsed = this.clockManager.stopTimerAndGetElapsed(fromPlayer);

    // Update the player's remaining time
    const player = this.gameState.players.find((p) => p.playerNumber === fromPlayer);
    if (player && elapsed > 0) {
      // Deduct elapsed time. The increment (seconds -> ms) is added once per
      // turn, when play passes to another player: a placement followed by a
      // movement or decision steps by the same player are one turn, and used
      // to add the increment at every step.
      const turnEnded = fromPlayer !== toPlayer;
      const incrementMs = turnEnded ? (this.gameState.timeControl?.increment ?? 0) * 1000 : 0;
      player.timeRemaining = Math.max(0, player.timeRemaining - elapsed + incrementMs);
    }

    // Start the next player's timer
    this.startPlayerTimer(toPlayer);
  }

  private endGame(
    winner?: number,
    reason?: string,
    leaver?: number
  ): {
    success: true;
    gameResult: GameResult;
  } {
    this.gameState.gameStatus = 'completed';
    this.gameState.winner = winner;

    this.gameState.currentPhase = 'game_over';
    this.stopClocks();

    const gameResult: GameResult = {
      ...(winner !== undefined && { winner }),
      reason: (reason as GameResult['reason']) || 'game_completed',
      finalScore: scorePosition(this.gameState),
    };

    // Update player ratings if this is a rated game
    if (this.gameState.isRated) {
      this.updatePlayerRatings(gameResult);
    }

    return {
      success: true,
      gameResult: this.withRanking(gameResult, leaver),
    };
  }

  /** Places are fixed once, when the game ends, and saved with the result. */
  private withRanking(result: GameResult, leaver?: number): GameResult {
    const finalRanking = rankingForResult(this.gameState, result, leaver);
    return finalRanking ? { ...result, finalRanking } : result;
  }

  private updatePlayerRatings(gameResult: GameResult): void {
    // Rating calculation logic would go here
    const winnerPlayer = this.gameState.players.find((p) => p.playerNumber === gameResult.winner);
    const loserPlayers = this.gameState.players.filter((p) => p.playerNumber !== gameResult.winner);

    // For now, just log the rating update
    debugLog(flagEnabled('RINGRIFT_TRACE_DEBUG'), 'Rating update needed for:', {
      winner: winnerPlayer?.username,
      losers: loserPlayers.map((p) => p.username),
    });
  }

  addSpectator(userId: string): boolean {
    if (!this.gameState.spectators.includes(userId)) {
      this.gameState.spectators.push(userId);
      return true;
    }
    return false;
  }

  removeSpectator(userId: string): boolean {
    const index = this.gameState.spectators.indexOf(userId);
    if (index !== -1) {
      this.gameState.spectators.splice(index, 1);
      return true;
    }
    return false;
  }

  pauseGame(): boolean {
    if (this.gameState.gameStatus === 'active') {
      this.gameState.gameStatus = 'paused';

      // Stop current player's timer and update their remaining time
      const currentPlayer = this.gameState.currentPlayer;
      const elapsed = this.clockManager.stopTimerAndGetElapsed(currentPlayer);
      const player = this.gameState.players.find((p) => p.playerNumber === currentPlayer);
      if (player && elapsed > 0) {
        // Deduct elapsed time (no increment on pause - that's only for completing a move)
        player.timeRemaining = Math.max(0, player.timeRemaining - elapsed);
      }

      return true;
    }
    return false;
  }

  resumeGame(): boolean {
    if (this.gameState.gameStatus === 'paused') {
      this.gameState.gameStatus = 'active';

      // Restart current player's timer
      this.startPlayerTimer(this.gameState.currentPlayer);

      return true;
    }
    return false;
  }

  forfeitGame(playerNumber: string): {
    success: boolean;
    gameResult?: GameResult;
  } {
    if (this.gameState.gameStatus !== 'active') return { success: false };
    const loser =
      this.gameState.players.find((p) => String(p.playerNumber) === playerNumber) ??
      this.gameState.players.find((p) => p.id === playerNumber);
    if (!loser) return { success: false };
    loser.timeRemaining = 0;
    const winner = winnerAfterDeparture(this.gameState, loser.playerNumber);

    // Move-clock expiry is treated as a timeout, distinct from an explicit
    // resignation. This keeps GameResult.reason semantics aligned with
    // P18.3-1 decision/timeout spec while allowing rating logic to treat
    // timeouts and resignations equivalently if desired.
    return this.endGame(winner, 'timeout', loser.playerNumber);
  }

  /**
   * Clean resignation initiated by a specific player seat. This is used for
   * explicit resign flows (for example, HTTP /games/:id/leave when active).
   */
  public resignPlayer(playerNumber: number): DepartureResult {
    return this.endAfterDeparture(playerNumber, 'resignation');
  }

  private canStillLeave(playerNumber: number): boolean {
    const state = this.gameState;
    return (
      state.gameStatus === 'active' &&
      playsOnAfterDeparture(state) &&
      state.players.some((p) => p.playerNumber === playerNumber) &&
      !departedSeats(state).includes(playerNumber) &&
      countRingsInPlayForPlayer(state, playerNumber) > 0
    );
  }

  /**
   * RR-CANON-R185, three or four players: this player's rings come off and the
   * others play on. During another player's turn the departure waits for that
   * turn to end. Ends the game only when one player has not left.
   */
  public async playOnWithout(
    playerNumber: number,
    type: 'resign' | 'timeout' = 'resign'
  ): Promise<PlayOnResult> {
    if (!this.canStillLeave(playerNumber) || this.pendingLeavers.includes(playerNumber))
      return { success: false };
    if (this.gameState.currentPlayer !== playerNumber && !this.betweenTurns()) {
      this.pendingLeavers.push(playerNumber);
      return { success: true };
    }
    const result = await this.recordDeparture(playerNumber, type);
    return result.success ? this.applyPendingLeavers(result) : result;
  }

  private betweenTurns(): boolean {
    return (
      atTurnBoundary(this.gameState) &&
      !this.chainCaptureState &&
      !this.mustMoveFromStackKey &&
      !this.pendingTerritorySelfElimination &&
      !this.pendingLineRewardElimination
    );
  }

  private clearTurnInProgress(): void {
    this.hasPlacedThisTurn = false;
    this.mustMoveFromStackKey = undefined;
    this.chainCaptureState = undefined;
    this.pendingTerritorySelfElimination = false;
    this.pendingLineRewardElimination = false;
  }

  /** The last recorded result stands unless a departure ends the game. */
  private async applyPendingLeavers(result: PlayOnResult): Promise<PlayOnResult> {
    let latest = result;
    while (this.pendingLeavers.length > 0) {
      // The game ended in that turn: nobody has to leave it any more.
      if (this.gameState.gameStatus !== 'active') {
        this.pendingLeavers = [];
        break;
      }
      if (!this.betweenTurns()) break;
      const seat = this.pendingLeavers.shift() as number;
      // They lost their last ring in that turn and only watch now.
      if (!this.canStillLeave(seat)) continue;
      const departure = await this.recordDeparture(seat, 'resign');
      if (!departure.success) throw new Error('Could not record the departure of seat ' + seat);
      latest = departure;
    }
    return latest;
  }

  private async recordDeparture(
    playerNumber: number,
    type: 'resign' | 'timeout'
  ): Promise<PlayOnResult> {
    // This clock stops for good, without an increment.
    const elapsed = this.clockManager.stopTimerAndGetElapsed(playerNumber);
    const leaver = this.gameState.players.find((p) => p.playerNumber === playerNumber);
    if (leaver) {
      leaver.timeRemaining =
        type === 'timeout' ? 0 : Math.max(0, leaver.timeRemaining - Math.max(0, elapsed));
    }
    const hex = this.gameState.boardType === 'hex8' || this.gameState.boardType === 'hexagonal';
    const { success, gameResult } = await this.processMoveViaAdapter({
      player: playerNumber,
      type,
      to: hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 },
      thinkTime: 0,
    });
    return { success, ...(gameResult && { gameResult }) };
  }

  private endAfterDeparture(
    playerNumber: number,
    reason: 'resignation' | 'abandonment'
  ): DepartureResult {
    if (
      this.gameState.gameStatus !== 'active' ||
      !this.gameState.players.some((seat) => seat.playerNumber === playerNumber)
    )
      return { success: false };
    return this.endGame(winnerAfterDeparture(this.gameState, playerNumber), reason, playerNumber);
  }

  /**
   * Abandonment induced by a specific player's disconnect / expired reconnect
   * window. This credits a remaining opponent as the winner.
   */
  public abandonPlayer(playerNumber: number): DepartureResult {
    return this.endAfterDeparture(playerNumber, 'abandonment');
  }

  /**
   * Abandonment without a specific winner. Only for unrated games of three or
   * four that were started before the others could play on.
   */
  public abandonGameAsDraw(): DepartureResult {
    if (this.gameState.gameStatus !== 'active') return { success: false };
    return this.endGame(undefined, 'abandonment');
  }

  getValidMoves(_playerNumber: number): Move[] {
    const playerNumber = _playerNumber;

    // Only generate moves for the active player to keep server/UI
    // expectations clear.
    if (playerNumber !== this.gameState.currentPlayer) {
      return [];
    }

    // During an active chain_capture phase, valid moves are the explicit
    // continuation segments from the current chain position. Rather than
    // relying on any cached list, we always re-enumerate from the board
    // using the shared CaptureAggregate helper so that the options
    // exposed here stay in lockstep with the core rules and the targeted
    // triangle/zig-zag tests.
    if (this.gameState.currentPhase === 'chain_capture') {
      const state = this.chainCaptureState;

      // If for some reason the internal chain state has been cleared while
      // the the phase is still marked as chain_capture, treat this as "no legal
      // actions" rather than attempting to guess a continuation.
      if (!state) {
        return [];
      }

      // The capturing player for the entire chain is recorded on the
      // chainCaptureState. We rely on this rather than the caller's
      // playerNumber argument so that even if a test/UI accidentally
      // passes the wrong player, the engine still exposes the correct
      // follow-up segments for the active chain.
      const capturingPlayer = state.playerNumber;

      const followUpMoves = this.getCaptureOptionsFromPosition(
        state.currentPosition,
        capturingPlayer
      );

      // Keep availableMoves updated for any future PlayerChoice-based
      // integrations, but do not rely on it for correctness.
      state.availableMoves = followUpMoves;

      if (flagEnabled('RINGRIFT_TRACE_DEBUG')) {
        logger.debug('Chain capture debug', {
          component: 'GameEngine.getValidMoves',
          requestedPlayer: playerNumber,
          capturingPlayer,
          currentPhase: this.gameState.currentPhase,
          currentPosition: state.currentPosition,
          followUpCount: followUpMoves.length,
        });
      }

      if (followUpMoves.length === 0) {
        // No legal continuations remain; clear chain state and treat the
        // chain as resolved so callers do not see an interactive phase
        // with no legal actions.
        this.chainCaptureState = undefined;
        return [];
      }

      // Filter to typed capture moves for type-safe field access
      const typedCaptures = followUpMoves.filter(isCaptureMove);
      return typedCaptures.map((m) => ({
        ...m,
        // Re-label the shared overtaking_capture candidates as dedicated
        // continue_capture_segment moves for the unified Move model.
        type: 'continue_capture_segment' as const,
        // Ensure the move is attributed to the capturing player recorded
        // in the chain state, even if the caller passed a different
        // playerNumber by mistake.
        player: capturingPlayer,
        id:
          m.id && m.id.length > 0
            ? m.id.startsWith('capture-')
              ? m.id.replace('capture-', 'continue-')
              : m.id
            : `continue-${positionToString(m.from)}-${positionToString(
                m.captureTarget
              )}-${positionToString(m.to)}`,
      }));
    }

    // Use the same options as AIEngine and the sandbox. The shared engine
    // derives pending costs from the line flag and the recorded region.
    // Private legacy flags may be stale after a decision is deferred.
    if (
      this.gameState.currentPhase === 'line_processing' ||
      this.gameState.currentPhase === 'territory_processing'
    ) {
      return getSharedValidMoves(this.gameState);
    }

    // Base move generation (placement, movement, capture, forced elimination)
    // comes from the shared orchestrator: it is what validates and applies
    // moves, so the list players see must match it. The older RuleEngine list
    // never offered skip_capture (optional captures became forced), listed
    // captures by stacks that had not just moved (rejected on apply), and
    // missed recovery slides.
    let moves = getSharedValidMoves(this.gameState);

    // When the game is active and we're in an interactive phase but the
    // rules-level move generator returns no legal actions, fall back to the
    // shared resolveBlockedStateForCurrentPlayerForTesting safety net so
    // backend orchestrator-backed hosts never expose ACTIVE_NO_MOVES states.
    if (
      this.gameState.gameStatus === 'active' &&
      (this.gameState.currentPhase === 'ring_placement' ||
        this.gameState.currentPhase === 'movement' ||
        this.gameState.currentPhase === 'capture') &&
      moves.length === 0
    ) {
      if (this.resolvingBlockedMoves) {
        return [];
      }
      this.resolvingBlockedMoves = true;
      try {
        // Record an orchestrator invariant-violation signal before we attempt
        // to resolve the blocked state. This should be extremely rare in
        // orchestrator-backed hosts and is used to back SLOs for
        // "ACTIVE_NO_MOVES" incidents in staging/production.
        getMetricsService().recordOrchestratorInvariantViolation('ACTIVE_NO_MOVES');

        const TRACE_DEBUG_ENABLED = flagEnabled('RINGRIFT_TRACE_DEBUG');

        const beforeState = this.getGameState();

        debugLog(
          TRACE_DEBUG_ENABLED,
          '[GameEngine.getValidMoves] resolving blocked interactive state',
          {
            currentPlayer: beforeState.currentPlayer,
            currentPhase: beforeState.currentPhase,
            gameStatus: beforeState.gameStatus,
            moveCount: moves.length,
            totalRingsEliminated: beforeState.totalRingsEliminated,
          }
        );

        this.resolveBlockedStateForCurrentPlayerForTesting();

        // If the resolver ended the game, there are no further moves to surface.
        if (this.gameState.gameStatus !== 'active') {
          return [];
        }

        const afterState = this.getGameState();

        debugLog(TRACE_DEBUG_ENABLED, '[GameEngine.getValidMoves] blocked state resolved', {
          previousPlayer: beforeState.currentPlayer,
          previousPhase: beforeState.currentPhase,
          currentPlayer: afterState.currentPlayer,
          currentPhase: afterState.currentPhase,
          gameStatus: afterState.gameStatus,
          totalRingsEliminated: afterState.totalRingsEliminated,
        });

        // Re-enter getValidMoves for the new active-player/phase selection. The
        // re-entry guard ensures we never recurse infinitely if the resolver
        // could not leave a blocked active state.
        return this.getValidMoves(this.gameState.currentPlayer);
      } finally {
        this.resolvingBlockedMoves = false;
      }
    }

    // Layer in the swap_sides meta-move (pie rule) for Player 2 when enabled.
    // This is treated as an additional choice alongside the underlying
    // placement/movement/capture actions, never as a replacement. We only
    // add it after the ACTIVE_NO_MOVES safeguard above so that parity and
    // termination invariants remain anchored on the core rules-level moves.
    if (this.shouldOfferSwapSidesMetaMove()) {
      const alreadyHasSwap = moves.some((m) => m.type === 'swap_sides');

      if (!alreadyHasSwap) {
        const moveNumber = this.gameState.moveHistory.length + 1;

        moves = [
          ...moves,
          {
            id: `swap_sides-${moveNumber}`,
            type: 'swap_sides',
            player: 2,
            timestamp: new Date(),
            thinkTime: 0,
            moveNumber,
          } as Move,
        ];
      }
    }

    // When a placement has occurred this turn, restrict movement/capture
    // options so that only the placed/updated stack may move.
    // RR-DEBUG-2026-01-18: Log mustMoveFromStackKey filtering for capture phase debugging
    if (this.gameState.currentPhase === 'capture') {
      logger.info('GameEngine.getValidMoves capture phase', {
        mustMoveFromStackKey: this.mustMoveFromStackKey,
        movesBeforeFilter: moves.filter(
          (m) =>
            m.type === 'overtaking_capture' ||
            m.type === 'continue_capture_segment' ||
            m.type === 'move_stack'
        ).length,
        captureMovesFromKeys: [
          ...new Set(
            moves
              .filter(
                (m): m is Move & { from: Position } =>
                  m.type === 'overtaking_capture' && Boolean(m.from)
              )
              .map((m) => positionToString(m.from))
          ),
        ],
      });
    }
    if (
      this.mustMoveFromStackKey &&
      (this.gameState.currentPhase === 'movement' || this.gameState.currentPhase === 'capture')
    ) {
      moves = moves.filter((m) => {
        const isMovementOrCaptureType =
          m.type === 'move_stack' ||
          m.type === 'overtaking_capture' ||
          m.type === 'continue_capture_segment';

        if (!isMovementOrCaptureType) {
          // Non-movement moves (e.g. future skip_placement) are not
          // constrained here.
          return true;
        }

        if (!m.from) {
          return false;
        }

        const fromKey = positionToString(m.from);
        return fromKey === this.mustMoveFromStackKey;
      });
    }

    return moves;
  }

  /**
   * Determine whether the current state should expose a swap_sides
   * meta-move (pie rule) for Player 2.
   *
   * Delegates to the shared shouldOfferSwapSides() helper from swapSidesHelpers.ts.
   */
  private shouldOfferSwapSidesMetaMove(): boolean {
    return shouldOfferSwapSides(this.gameState);
  }

  /**
   * Apply a canonical Move for the current phase selected by its stable
   * identifier.
   *
   * This helper is the primary bridge between PlayerChoice-based
   * transports (WebSocket, AI service) and the unified Move model: given
   * a moveId that was previously attached to a PlayerChoice option (for
   * example, line_order/region_order/ring_elimination), it will:
   *
   *   1. Re-enumerate getValidMoves(playerNumber) for the current phase,
   *   2. Locate the matching Move.id,
   *   3. Forward the Move payload through makeMove(), so all validation,
   *      history, S-invariant checks, and phase transitions apply
   *      exactly as for a direct Move submission.
   *
   * It is intentionally conservative and never mutates state when no
   * matching Move is found.
   */
  public async makeMoveById(
    playerNumber: number,
    moveId: string
  ): Promise<{
    success: boolean;
    error?: string;
    gameState?: GameState;
    gameResult?: GameResult;
  }> {
    // Only the active player may act.
    if (playerNumber !== this.gameState.currentPlayer) {
      return {
        success: false,
        error: `Player ${playerNumber} is not the active player`,
        gameState: this.getGameState(),
      };
    }

    const candidates = this.getValidMoves(playerNumber);

    if (candidates.length === 0) {
      return {
        success: false,
        error: `No valid moves available for player ${playerNumber} in phase ${this.gameState.currentPhase}`,
        gameState: this.getGameState(),
      };
    }

    const selected = candidates.find((m) => m.id === moveId);

    if (!selected) {
      return {
        success: false,
        error: `No valid move with id ${moveId} for player ${playerNumber} in phase ${this.gameState.currentPhase}`,
        gameState: this.getGameState(),
      };
    }

    if (selected.player !== playerNumber) {
      return {
        success: false,
        error: `Move ${moveId} belongs to player ${selected.player}, not ${playerNumber}`,
        gameState: this.getGameState(),
      };
    }

    // Delegate to the primary makeMove() entry point so all validation,
    // history, S-invariant checks, and phase/turn transitions are applied
    // in one place. The candidate already includes id/timestamp/moveNumber
    // fields, but makeMove() will generate fresh ones; we therefore strip
    // them from the payload.
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const { id, timestamp, moveNumber, ...payload } = selected as Move;

    return this.makeMove(payload as Omit<Move, 'id' | 'timestamp' | 'moveNumber'>);
  }

  /**
   * Determine whether the specified player currently has any "real"
   * actions available in the sense of R172: at least one legal ring
   * placement, non-capture movement, or overtaking capture. This helper
   * deliberately ignores bookkeeping-only moves such as skip_placement,
   * forced-elimination decisions, and line/territory processing moves.
   *
   * Delegates to the shared hasAnyRealAction helper.
   */
  private hasAnyRealActionForPlayer(playerNumber: number): boolean {
    return hasRealActionAtTurnStart(this.gameState, playerNumber);
  }

  /**
   * Test-only helper: resolve a late-detected "blocked with no moves"
   * situation for the current player.
   *
   * In normal play, TurnEngine is responsible for ensuring that we
   * never enter an interactive phase (ring_placement, movement,
   * capture) for a player who has no legal placement, movement, or
   * capture available. If a test harness nonetheless observes
   * `gameStatus === 'active'` and `getValidMoves(currentPlayer).length
   * === 0` in an interactive phase, it may call this safety net to:
   *
   *   1. Apply forced elimination for any player who controls stacks
   *      but has no legal actions (Section 4.4 / compact rules 2.3),
   *   2. Skip over players who have no material at all,
   *   3. Stop once we either reach a player with at least one legal
   *      action (placement or movement/capture) or the game ends.
   *
   * This helper is intentionally conservative and only used from tests;
   * it does not create any new kinds of actions, it just applies the
   * same forced-elimination / skip semantics the TurnEngine would have
   * applied earlier if the blocked state had been detected on time.
   *
   * Note: Still invoked from getValidMoves() as a last-resort production
   * safety net for ACTIVE_NO_MOVES states. Also used by diagnostic/parity
   * suites (ForcedEliminationAndStalemate, FullGameFlow, AI simulation).
   * New hosts should rely on TurnEngine/advanceTurnAndPhase to avoid
   * entering blocked interactive phases in the first place.
   */
  public resolveBlockedStateForCurrentPlayerForTesting(): void {
    if (this.gameState.gameStatus !== 'active') {
      return;
    }

    const phase = this.gameState.currentPhase;
    if (phase !== 'ring_placement' && phase !== 'movement' && phase !== 'capture') {
      // Only resolve for interactive phases. Automatic bookkeeping
      // phases should be handled via stepAutomaticPhasesForTesting.
      return;
    }

    const players = this.gameState.players;
    const playerCount = players.length;

    // Compute an upper bound on how many forced-elimination steps we
    // might ever need: the total number of rings still in play (on the
    // board or in hand). Every forced elimination reduces this by at
    // least one, and S is globally non-decreasing, so this bound keeps
    // the resolver from looping forever even in badly broken states.
    const totalRingsRemaining = (() => {
      let total = 0;
      for (const stack of this.gameState.board.stacks.values()) {
        total += stack.stackHeight;
      }
      for (const p of players) {
        total += p.ringsInHand;
      }
      return total;
    })();

    const maxIterations = totalRingsRemaining + playerCount * 4;
    let iterations = 0;

    while (this.gameState.gameStatus === 'active' && iterations < maxIterations) {
      iterations++;

      // 1. First, look for ANY player who has at least one legal
      // placement, movement, or capture under the real rules. If we
      // find such a player, hand the turn to them and reseed the phase
      // so normal play can resume from that point.
      for (const player of players) {
        const playerNumber = player.playerNumber;

        const hasAnyPlacement = (() => {
          if (player.ringsInHand <= 0) {
            return false;
          }

          const tempPlacementState: GameState = {
            ...this.gameState,
            currentPlayer: playerNumber,
            currentPhase: 'ring_placement',
          };

          const placementMoves = this.ruleEngine.getValidMoves(tempPlacementState);
          return placementMoves.some((m) => m.type === 'place_ring');
        })();

        const { hasMovement, hasCapture } = (() => {
          const tempMovementState: GameState = {
            ...this.gameState,
            currentPlayer: playerNumber,
            currentPhase: 'movement',
            // The previous player's placement does not limit this player.
            mustMoveFromStackKey: undefined,
          };

          const movementMoves = this.ruleEngine.getValidMoves(tempMovementState);
          const hasMovementLocal = movementMoves.some((m) => m.type === 'move_stack');

          const tempCaptureState: GameState = {
            ...this.gameState,
            currentPlayer: playerNumber,
            currentPhase: 'capture',
          };

          const captureMoves = enumerateAllCaptureMovesAggregate(tempCaptureState, playerNumber);
          const hasCaptureLocal = captureMoves.length > 0;

          return { hasMovement: hasMovementLocal, hasCapture: hasCaptureLocal };
        })();

        if (hasAnyPlacement || hasMovement || hasCapture) {
          // Hand the turn to this player and reseed the phase according
          // to whether they still have rings in hand and which kinds of
          // actions are actually available, mirroring the TurnEngine
          // phase flow:
          //   - Prefer ring_placement when placements are legal;
          //   - Otherwise prefer movement when non-capture moves exist;
          //   - Otherwise enter capture phase when only captures remain.
          this.gameState.currentPlayer = playerNumber;

          if (hasAnyPlacement && player.ringsInHand > 0) {
            this.gameState.currentPhase = 'ring_placement';
          } else if (hasMovement) {
            this.gameState.currentPhase = 'movement';
          } else {
            this.gameState.currentPhase = 'capture';
          }

          // Clear per-turn bookkeeping so the next explicit move is
          // treated as the start of a fresh turn.
          this.hasPlacedThisTurn = false;
          this.mustMoveFromStackKey = undefined;
          return;
        }
      }

      // 2. No player has any legal placement/movement/capture. If there
      // are no stacks left on the board, structural terminality has
      // been reached. At this point the compact rules define a
      // stalemate ladder where any rings remaining in hand are treated
      // as eliminated for tie-break purposes (hand → E).
      if (this.gameState.board.stacks.size === 0) {
        let handEliminations = 0;

        for (const player of players) {
          if (player.ringsInHand > 0) {
            const delta = player.ringsInHand;
            player.ringsInHand = 0;
            player.eliminatedRings += delta;
            handEliminations += delta;

            if (!this.gameState.board.eliminatedRings[player.playerNumber]) {
              this.gameState.board.eliminatedRings[player.playerNumber] = 0;
            }
            this.gameState.board.eliminatedRings[player.playerNumber] += delta;
          }
        }

        if (handEliminations > 0) {
          this.gameState.totalRingsEliminated += handEliminations;
        }

        const endCheck = this.ruleEngine.checkGameEnd(this.gameState);
        if (endCheck.isGameOver) {
          this.endGame(endCheck.winner, endCheck.reason || 'structural_stalemate');
        }
        return;
      }

      // 3. Global forced elimination pass: walk players in turn order
      // starting from the current player and eliminate a cap from the
      // first player who still controls stacks. This mirrors the rules
      // text: when everyone is globally blocked but stacks remain,
      // successive forced eliminations must eventually resolve the
      // stalemate until no stacks are left. We delegate the actual
      // elimination target selection and bookkeeping to the shared
      // applyForcedEliminationForPlayer helper so this resolver stays
      // aligned with canonical forced-elimination semantics.
      const currentIndex = players.findIndex(
        (p) => p.playerNumber === this.gameState.currentPlayer
      );
      const startIndex = currentIndex >= 0 ? currentIndex : 0;
      let eliminatedThisIteration = false;

      for (let offset = 0; offset < playerCount; offset++) {
        const idx = (startIndex + offset) % playerCount;
        const playerNumber = players[idx].playerNumber;
        const stacksForPlayer = this.boardManager.getPlayerStacks(
          this.gameState.board,
          playerNumber
        );

        if (stacksForPlayer.length === 0) {
          continue;
        }

        const outcome = applyForcedEliminationForPlayer(this.gameState, playerNumber);
        if (!outcome) {
          // No forced-elimination action available for this player under
          // the formal RR-CANON preconditions; continue scanning other
          // players rather than attempting an ad-hoc elimination.
          continue;
        }

        this.gameState = outcome.nextState;
        eliminatedThisIteration = true;

        const endCheck = this.ruleEngine.checkGameEnd(this.gameState);
        if (endCheck.isGameOver) {
          this.endGame(endCheck.winner, endCheck.reason || 'forced_elimination');
          return;
        }

        // After a forced elimination, make that player the current
        // player in movement phase with fresh per-turn state. The next
        // loop iteration will re-check for available actions for all
        // players from this new board state.
        this.gameState.currentPlayer = playerNumber;
        this.gameState.currentPhase = 'movement';
        this.hasPlacedThisTurn = false;
        this.mustMoveFromStackKey = undefined;
        break;
      }

      if (!eliminatedThisIteration) {
        // Safety: if we somehow failed to eliminate any rings even
        // though stacks remain, bail out rather than spin forever. The
        // caller will continue to treat this as a diagnostic failure.
        return;
      }
    }

    // If we exit because maxIterations was reached while the game is
    // still active, leave the state as-is. The AI simulation harness
    // will continue to treat this as a non-terminating diagnostic
    // failure, but we have avoided an infinite loop inside the engine.
  }

  /**
   * Test-only helper: advance through automatic phases (line_processing
   * and territory_processing) without requiring an explicit player move.
   *
   * This is used by AI simulation/diagnostic harnesses so they do not
   * treat these internal bookkeeping phases as "no legal move" stalls.
   *
   * Note: Still called internally by makeMove() legacy path and in parity tests.
   * New code should use orchestrator-backed TurnEngineAdapter and the shared
   * decision lifecycle instead.
   */
  public async stepAutomaticPhasesForTesting(): Promise<void> {
    // First, handle line_processing and territory_processing automatic phases
    const maxSteps = 64;
    let steps = 0;
    while (
      this.gameState.gameStatus === 'active' &&
      (this.gameState.currentPhase === 'line_processing' ||
        this.gameState.currentPhase === 'territory_processing') &&
      steps < maxSteps
    ) {
      steps++;
      const moves = this.getValidMoves(this.gameState.currentPlayer);
      if (moves.length === 0) {
        // No moves available in an automatic phase. This implies there is
        // no work to do (no lines, no disconnected regions). We must
        // manually advance the phase/game to prevent getting stuck.
        const prevPhase = this.gameState.currentPhase;
        const prevPlayer = this.gameState.currentPlayer;
        const prevStatus = this.gameState.gameStatus;
        this.advanceGame();
        if (
          this.gameState.currentPhase === prevPhase &&
          this.gameState.currentPlayer === prevPlayer &&
          this.gameState.gameStatus === prevStatus
        ) {
          return;
        }
        continue;
      }

      // Decision moves (process_line, choose_territory_option, etc.) should
      // be submitted explicitly by the client/AI and recorded in the trace.
      // Do NOT auto-apply them here, as that would cause the backend to
      // advance past phases that should be represented as discrete moves.
      return;
    }
  }
}
