/**
 * CanonicalReplayEngine - Minimal replay engine for parity testing.
 *
 * This engine wraps TurnEngineAdapter in replay mode to provide a clean,
 * coercion-free interface for replaying recorded games. It is designed
 * specifically for parity validation between TypeScript and Python engines.
 *
 * Key design principles:
 * - NO state coercions or host-side hacks
 * - All phase transitions require explicit moves from recordings
 * - Uses the canonical shared orchestrator via TurnEngineAdapter
 * - Thin wrapper with minimal responsibilities
 *
 * This separates parity testing concerns from interactive play concerns,
 * allowing ClientSandboxEngine to focus on UI/UX while this engine handles
 * deterministic replay with strict parity guarantees.
 *
 * @module CanonicalReplayEngine
 */

import type { GameState, Move, GameResult, BoardType, Player, TimeControl } from '../types/game';
import type { SerializedGameState } from '../engine/contracts/serialization';
import {
  TurnEngineAdapter,
  type StateAccessor,
  type DecisionHandler,
  type AdapterMoveResult,
} from '../../server/game/turn/TurnEngineAdapter';
import { createLpsTrackingState } from '../engine/lpsTracking';
import { startsNextTurn, trackTurnStartLps } from '../engine/turnStartLps';
import { scorePosition } from '../engine/finalScore';
import { hashGameStateSHA256 } from '../engine';
import { evaluateVictory, type VictoryResult } from '../engine';
import { createInitialGameState } from '../engine/initialState';
import { deserializeGameState } from '../engine/contracts/serialization';

// A board from another window can have a different Map constructor.
function isBoardMap(value: unknown): value is Map<string, unknown> {
  return Object.prototype.toString.call(value) === '[object Map]';
}

// After clearing both histories a live position contains only plain data,
// string-keyed board Maps and Dates. A wire round trip would drop host fields
// such as player ratings and clocks. Keep local prototypes even across realms.
function copyOpening(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return Array.from(value, copyOpening);
  if (isBoardMap(value)) {
    return new Map(Array.from(value, ([key, item]) => [key, copyOpening(item)]));
  }
  if (Object.prototype.toString.call(value) === '[object Date]') {
    return new Date(Date.prototype.getTime.call(value));
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, copyOpening(item)]));
}

// ═══════════════════════════════════════════════════════════════════════════
// TYPES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Result of applying a single move during replay.
 */
export interface ReplayStepResult {
  /** Whether the move was applied successfully */
  success: boolean;

  /** Game state after applying the move */
  state: GameState;

  /** State hash for parity comparison */
  stateHash: string;

  /** Error message if success is false */
  error?: string;

  /** Whether the game ended after this move */
  isGameOver: boolean;

  /** Victory result if game ended */
  victoryResult?: GameResult;
}

/**
 * Options for creating a CanonicalReplayEngine.
 */
export interface CanonicalReplayEngineOptions {
  strictReplay?: boolean;
  /** Game ID for tracking */
  gameId: string;

  /** Board type */
  boardType: BoardType;

  /** Number of players */
  numPlayers: number;

  /** Optional initial state (if not provided, creates fresh state) */
  initialState?: unknown;
  /** Resume a previously verified explicit-v2 prefix. An initialState starts
   * a new recording and deliberately drops its move list. */
  resumeSnapshot?: SerializedGameState;

  /** Optional debug hook called before/after each move */
  debugHook?: (label: string, state: GameState) => void;
}

/**
 * Summary of the replay engine state for logging.
 */
export interface ReplayStateSummary {
  currentPlayer: number;
  currentPhase: string;
  gameStatus: string;
  moveHistoryLength: number;
  stateHash: string;
}

// ═══════════════════════════════════════════════════════════════════════════
// CANONICAL REPLAY ENGINE
// ═══════════════════════════════════════════════════════════════════════════

/**
 * CanonicalReplayEngine - Coercion-free engine for parity testing.
 *
 * This engine is explicitly NOT for interactive play. It provides:
 * - Strict replay semantics with no auto-processing
 * - Canonical state hashing for parity comparison
 * - Direct orchestrator access without host-layer interference
 *
 * Usage:
 * ```typescript
 * const engine = new CanonicalReplayEngine({
 *   gameId: 'test-game-123',
 *   boardType: 'square8',
 *   numPlayers: 2,
 * });
 *
 * for (const move of recordedMoves) {
 *   const result = await engine.applyMove(move);
 *   if (!result.success) {
 *     console.error(`Move failed: ${result.error}`);
 *     break;
 *   }
 *   console.log(`State hash after move: ${result.stateHash}`);
 * }
 * ```
 */
export class CanonicalReplayEngine {
  private currentState: GameState;
  private readonly adapter: TurnEngineAdapter;
  private debugHook: ((label: string, state: GameState) => void) | undefined;
  private appliedMoveCount = 0;
  private readonly lps = createLpsTrackingState();
  private terminalResult?: GameResult;

  constructor(options: CanonicalReplayEngineOptions) {
    const { gameId, boardType, numPlayers, initialState, debugHook } = options;

    this.debugHook = debugHook ?? undefined;
    const debugProxy = (label: string, state: GameState) => {
      this.debugHook?.(label, state);
    };

    // Initialize state
    if (options.resumeSnapshot) {
      const saved = options.resumeSnapshot;
      if (
        !options.strictReplay ||
        initialState !== undefined ||
        saved.rulesOptions?.turnProtocol !== 'explicit-v2' ||
        saved.gameId !== gameId ||
        saved.gameStatus !== 'active' ||
        saved.board.type !== boardType ||
        saved.players.length !== numPlayers ||
        !saved.moveHistory?.length ||
        saved.turnNumber !== saved.moveHistory.length + 1 ||
        saved.moveHistory.some((m, i) => m.moveNumber !== i + 1)
      ) {
        throw new Error('Invalid explicit-v2 replay checkpoint');
      }
      this.currentState = deserializeGameState(saved);
      this.appliedMoveCount = saved.moveHistory.length;
    } else if (initialState && typeof initialState === 'object') {
      const sanitized = this.sanitizeInitialState(initialState);

      // A caller can reuse the opening to set up a different branch.
      const { board } = sanitized as Partial<GameState>;
      if (board && [board.stacks, board.markers, board.collapsedSpaces].some(isBoardMap)) {
        this.currentState = copyOpening(sanitized) as GameState;
      } else {
        this.currentState = deserializeGameState(sanitized as SerializedGameState);
      }
    } else {
      // Create fresh initial state
      this.currentState = this.createFreshState(gameId, boardType, numPlayers);
    }

    // Create state accessor that reads/writes to our internal state
    const stateAccessor: StateAccessor = {
      getGameState: () => this.currentState,
      updateGameState: (state) => {
        this.currentState = state;
      },
      getPlayerInfo: (playerNumber) => {
        const player = this.currentState.players.find((p) => p.playerNumber === playerNumber);
        return player ? { type: player.type } : undefined;
      },
    };

    // Decision handler that throws - in replay mode, all decisions come from recordings
    const decisionHandler: DecisionHandler = {
      requestDecision: async (decision) => {
        // This should never be called in proper replay mode
        throw new Error(
          `[CanonicalReplayEngine] Unexpected decision request in replay mode: ${decision.type} for player ${decision.player}. ` +
            `Replay should provide explicit moves for all decisions.`
        );
      },
    };

    // Create adapter in replay mode. Always pass a proxy debugHook so tests can
    // attach or replace hooks after construction without needing to rebuild the adapter.
    this.adapter = new TurnEngineAdapter({
      stateAccessor,
      decisionHandler,
      debugHook: debugProxy,
      replayMode: true,
      strictReplay: options.strictReplay ?? false,
    });
  }

  /**
   * Attach or replace a debug checkpoint hook.
   *
   * This mirrors GameEngine/ClientSandboxEngine testing utilities and is used
   * by parity suites that want labeled snapshots during replay.
   */
  public setDebugCheckpointHook(hook: (label: string, state: GameState) => void): void {
    this.debugHook = hook;
  }

  /**
   * Emit a synthetic debug checkpoint with the current state.
   */
  public debugCheckpoint(label: string): void {
    this.debugHook?.(label, this.currentState);
  }

  /**
   * Get the current game state (read-only snapshot).
   */
  getState(): Readonly<GameState> {
    return this.currentState;
  }

  /**
   * Get the canonical state hash for parity comparison.
   * Uses SHA-256 hash that matches Python's _compute_state_hash.
   */
  getStateHash(): string {
    return hashGameStateSHA256(this.currentState);
  }

  /**
   * Check if the game has ended.
   */
  isGameOver(): boolean {
    // Older recordings use 'finished' and can retain the last playable phase.
    const { gameStatus } = this.currentState;
    return gameStatus === 'completed' || gameStatus === 'finished' || gameStatus === 'abandoned';
  }

  /**
   * Get a summary of the current state for logging.
   */
  summarize(_label = 'state'): ReplayStateSummary {
    return {
      currentPlayer: this.currentState.currentPlayer,
      currentPhase: this.currentState.currentPhase,
      gameStatus: this.currentState.gameStatus,
      moveHistoryLength: this.currentState.moveHistory.length,
      stateHash: this.getStateHash(),
    };
  }

  /**
   * Get the number of moves applied so far.
   */
  getMoveCount(): number {
    return this.appliedMoveCount;
  }

  /**
   * Apply a move from the recording.
   *
   * In replay mode, the adapter:
   * - Does NOT auto-process single-option decisions
   * - Does NOT auto-process line rewards
   * - Breaks immediately when a decision is required
   *
   * The caller must provide explicit moves for every phase transition,
   * exactly as they appear in the recording.
   */
  async applyMove(submitted: Move): Promise<ReplayStepResult> {
    this.debugHook?.(`before-applyMove-${this.appliedMoveCount + 1}`, this.currentState);

    try {
      if (this.isGameOver()) throw new Error('Cannot replay another action after game over');
      // The adapter can retain coordinates in the board, and history keeps
      // the action. Both must refer to the same snapshot of the caller's input.
      // Older browsers can copy the plain move data in its saved JSON form.
      const move: Move =
        typeof structuredClone === 'function'
          ? structuredClone(submitted)
          : JSON.parse(JSON.stringify(submitted));
      // JSON stringifies Dates and a native clone may carry a foreign Date
      // prototype. Rebuild only actual timestamps, preserving non-Date input.
      if (typeof submitted.timestamp?.getTime === 'function') {
        move.timestamp = new Date(submitted.timestamp.getTime());
      }
      const result: AdapterMoveResult = await this.adapter.processMove(move);

      if (!result.success) {
        return {
          success: false,
          state: this.currentState,
          stateHash: this.getStateHash(),
          error: result.error || 'Unknown error',
          isGameOver: this.isGameOver(),
        };
      }

      this.appliedMoveCount += 1;
      // IMPORTANT: Append the move to moveHistory for accurate phase transition
      // logic. The orchestrator's computeHadAnyActionThisTurn relies on moveHistory
      // to decide whether to enter forced_elimination phase. Without this, replay
      // would incorrectly think no actions were taken this turn.
      // DEBUG: trace mustMoveFromStackKey
      if (process.env.RINGRIFT_TRACE_DEBUG === '1' && move.type === 'place_ring') {
        // eslint-disable-next-line no-console
        console.log(
          '[CanonicalReplayEngine] BEFORE spread, mustMoveFromStackKey:',
          this.currentState.mustMoveFromStackKey
        );
      }
      this.currentState = {
        ...this.currentState,
        moveHistory: [...this.currentState.moveHistory, move],
      };
      if (process.env.RINGRIFT_TRACE_DEBUG === '1' && move.type === 'place_ring') {
        // eslint-disable-next-line no-console
        console.log(
          '[CanonicalReplayEngine] AFTER spread, mustMoveFromStackKey:',
          this.currentState.mustMoveFromStackKey
        );
      }

      let victoryResult = result.victoryResult;
      if (!victoryResult && startsNextTurn(this.currentState, move)) {
        const winner = trackTurnStartLps(this.currentState, this.lps);
        if (winner !== undefined) {
          this.currentState = {
            ...this.currentState,
            winner,
            gameStatus: 'completed',
            currentPhase: 'game_over',
          };
          victoryResult = {
            winner,
            reason: 'last_player_standing',
            finalScore: scorePosition(this.currentState),
          };
        }
      }
      // A stack strike or movement onto a marker can consume the final
      // ring. R075 still requires explicit line and territory actions.
      // Only evaluate a fallback result once the adapter ended the game.
      victoryResult ??= this.getVictoryResult() ?? undefined;
      if (victoryResult) this.terminalResult = victoryResult;
      this.debugHook?.(`after-applyMove-${this.appliedMoveCount}`, this.currentState);

      const stepResult: ReplayStepResult = {
        success: true,
        state: this.currentState,
        stateHash: this.getStateHash(),
        isGameOver: this.isGameOver() || victoryResult !== undefined,
      };
      if (victoryResult !== undefined) {
        stepResult.victoryResult = victoryResult;
      }
      return stepResult;
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : String(err);

      return {
        success: false,
        state: this.currentState,
        stateHash: this.getStateHash(),
        error: errorMessage,
        isGameOver: this.isGameOver(),
      };
    }
  }

  /**
   * Get the victory result if the game has ended.
   */
  getVictoryResult(): GameResult | null {
    if (!this.isGameOver()) {
      return null;
    }

    if (this.terminalResult) return this.terminalResult;
    const verdict = evaluateVictory(this.currentState);
    if (!verdict.isGameOver) {
      return null;
    }

    return this.convertVictoryResultToGameResult(verdict);
  }

  /**
   * Create a fresh initial game state.
   */
  private createFreshState(gameId: string, boardType: BoardType, numPlayers: number): GameState {
    const timeControl: TimeControl = {
      type: 'rapid',
      initialTime: 600,
      increment: 0,
    };

    const players: Player[] = [];
    for (let i = 0; i < numPlayers; i += 1) {
      const playerNumber = i + 1;
      players.push({
        id: `player-${playerNumber}`,
        username: `Player ${playerNumber}`,
        type: 'ai',
        playerNumber,
        isReady: true,
        timeRemaining: timeControl.initialTime * 1000,
        ringsInHand: 0,
        eliminatedRings: 0,
        territorySpaces: 0,
      });
    }

    const state = createInitialGameState(gameId, boardType, players, timeControl, false);
    // Override gameStatus to 'active' for parity with Python's training initial state.
    // createInitialGameState uses 'waiting' for interactive server games, but Python's
    // create_initial_state uses 'active' for selfplay. For parity replay, we align to 'active'.
    state.gameStatus = 'active';
    return state;
  }

  /**
   * Sanitize initial state from recording (clear history arrays).
   */
  private sanitizeInitialState(rawState: unknown): unknown {
    const state = rawState as Record<string, unknown>;
    const sanitized = { ...state };

    // Clear any existing history to ensure clean replay
    if (Array.isArray(sanitized.moveHistory)) {
      if (
        sanitized.moveHistory.length &&
        (sanitized.rulesOptions as GameState['rulesOptions'])?.turnProtocol === 'explicit-v2'
      ) {
        throw new Error('Use resumeSnapshot for a recorded explicit-v2 prefix');
      }
      sanitized.moveHistory = [];
    }
    if (Array.isArray(sanitized.history)) {
      sanitized.history = [];
    }

    return sanitized;
  }

  /**
   * Convert VictoryResult (from evaluateVictory) to GameResult format.
   * Builds scores from current game state since VictoryResult doesn't include them.
   */
  private convertVictoryResultToGameResult(victory: VictoryResult): GameResult | null {
    if (!victory.isGameOver) {
      return null;
    }

    // Map orchestrator reasons to game result reasons
    const reasonMap: Record<string, GameResult['reason']> = {
      ring_elimination: 'ring_elimination',
      territory_control: 'territory_control',
      last_player_standing: 'last_player_standing',
      game_completed: 'game_completed',
      draw: 'draw',
      resignation: 'resignation',
      timeout: 'timeout',
      abandonment: 'abandonment',
    };

    const reason = reasonMap[victory.reason || ''] || 'game_completed';
    if (victory.winner === undefined && reason !== 'draw') {
      return null;
    }

    return {
      ...(victory.winner !== undefined ? { winner: victory.winner } : {}),
      reason,
      // Delegate to canonical scorePosition so buried rings in mixed stacks are
      // credited to their actual ring owner rather than stack.controllingPlayer.
      finalScore: scorePosition(this.currentState),
    };
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// FACTORY FUNCTION
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Create a CanonicalReplayEngine from a game detail object.
 *
 * Convenience factory for use with SelfPlayGameService.getGame() results.
 */
export function createCanonicalReplayEngine(
  gameId: string,
  boardType: BoardType,
  numPlayers: number,
  initialState?: unknown,
  debugHook?: (label: string, state: GameState) => void
): CanonicalReplayEngine {
  const options: CanonicalReplayEngineOptions = {
    gameId,
    boardType,
    numPlayers,
  };
  if (initialState !== undefined) {
    options.initialState = initialState;
  }
  if (debugHook !== undefined) {
    options.debugHook = debugHook;
  }
  return new CanonicalReplayEngine(options);
}
