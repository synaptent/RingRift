import type { GameState, GameResult, Move } from '../../shared/engine';
import { computeProgressSnapshot, hashGameState } from '../../shared/engine';
import { getRulesMode } from '../../shared/utils/envFlags';
import { GameEngine } from './GameEngine';
import { PythonRulesClient, RulesEvalResponse } from '../services/PythonRulesClient';
import {
  rulesParityMetrics,
  logRulesMismatch,
  recordRulesParityMismatch,
} from '../utils/rulesParityMetrics';

export interface RulesResult {
  success: boolean;
  error?: string | undefined;
  gameState?: GameState | undefined;
  gameResult?: GameResult | undefined;
}

/**
 * Lightweight diagnostics for Python rules engine usage. These counters are
 * incremented when Python evaluation fails (transport/runtime) or when the
 * backend falls back to the TS GameEngine in python mode. Game/session layers
 * can aggregate these values to detect rules-service degradation.
 */
export interface RulesDiagnostics {
  /** Number of Python /rules/evaluate_move calls that threw or failed. */
  pythonEvalFailures: number;
  /**
   * Number of times we fell back to the TS GameEngine as a result of a
   * Python evaluation failure while running in python mode.
   */
  pythonBackendFallbacks: number;
}

/**
 * RulesBackendFacade
 *
 * Single entry point for applying moves through the backend rules engine.
 * FSM is now the canonical validator (RR-CANON compliance).
 *
 * Modes (RINGRIFT_RULES_MODE):
 *   - ts (default): TypeScript GameEngine is authoritative.
 *   - python: Python rules engine validates, with TS fallback on errors.
 */
export class RulesBackendFacade {
  private diagnostics: RulesDiagnostics = {
    pythonEvalFailures: 0,
    pythonBackendFallbacks: 0,
  };

  constructor(
    private readonly engine: Pick<
      GameEngine,
      'runningHumanClock' | 'getGameState' | 'getValidMoves' | 'makeMove' | 'makeMoveById'
    >,
    private readonly pythonClient: Pick<PythonRulesClient, 'evaluateMove'>
  ) {}

  // The timeout callback may still be waiting for the game lock or retrying
  // it. A late move could otherwise cancel that clock and earn an increment,
  // or swap the expired seat to the opponent. Leave adjudication to the timer.
  private expiredClock(): RulesResult | undefined {
    if (this.engine.runningHumanClock()?.timeRemaining === 0) {
      return { success: false, error: 'Player clock has expired' };
    }
    return undefined;
  }

  /**
   * Apply a canonical Move payload for the current game using the
   * configured rules backend mode.
   */
  async applyMove(move: Omit<Move, 'id' | 'timestamp' | 'moveNumber'>): Promise<RulesResult> {
    const expired = this.expiredClock();
    if (expired) return expired;

    // swap_sides is a backend-only meta-move; do not route it through
    // the Python rules service even in python/shadow modes.
    if (move.type === 'swap_sides') {
      const tsResult = await this.engine.makeMove(move);
      return {
        success: tsResult.success,
        error: tsResult.error,
        gameState: tsResult.gameState,
        gameResult: tsResult.gameResult,
      };
    }

    const mode = getRulesMode();
    const beforeState = this.engine.getGameState();

    if (mode === 'python') {
      // Construct a canonical Move payload for Python. The TS GameEngine
      // will generate its own id/timestamp/moveNumber when applying the
      // move; these fields are only used here to keep Python's view of
      // history consistent.
      const pyMove: Move = {
        ...(move as Move),
        id: 'python-eval',
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: beforeState.moveHistory.length + 1,
      };

      let py: RulesEvalResponse;
      try {
        py = await this.pythonClient.evaluateMove(beforeState, pyMove);
      } catch (err) {
        // On Python transport/runtime failures in python mode, fall back to
        // the TS GameEngine and emit a backend_fallback parity log so
        // operators can track the error rate.
        this.diagnostics.pythonEvalFailures += 1;
        this.diagnostics.pythonBackendFallbacks += 1;

        logRulesMismatch('backend_fallback', {
          note: 'RINGRIFT_RULES_MODE=python: Python rules evaluation failed; falling back to TS GameEngine',
          error: err instanceof Error ? err.message : String(err),
        });

        return this.engine.makeMove(move);
      }

      if (!py.valid) {
        // Python treats this move as invalid; do not mutate the TS engine.
        return {
          success: false,
          error: py.validationError || 'Invalid move',
          gameState: beforeState,
        };
      }

      // Python accepted the move; apply it once via the TS GameEngine and
      // compare TS vs Python for parity metrics.
      const tsResult = await this.engine.makeMove(move);

      this.compareTsAndPython(tsResult, py);

      return tsResult;
    }

    // TS-authoritative path: use the TS GameEngine as the source of truth.
    return this.engine.makeMove(move);
  }

  /**
   * Apply a canonical Move selected by its stable identifier (Move.id).
   * This mirrors GameEngine.makeMoveById.
   */
  async applyMoveById(playerNumber: number, moveId: string): Promise<RulesResult> {
    const expired = this.expiredClock();
    if (expired) return expired;

    const mode = getRulesMode();
    const beforeState = this.engine.getGameState();

    // Resolve the canonical Move for this id up front so we can
    // short-circuit swap_sides without involving Python.
    const candidates = this.engine.getValidMoves(playerNumber);
    const selected = candidates.find((m) => m.id === moveId);

    if (!selected) {
      return {
        success: false,
        error: `No valid move with id ${moveId} for player ${playerNumber}`,
        gameState: beforeState,
      };
    }

    if (selected.type === 'swap_sides') {
      const tsResult = await this.engine.makeMoveById(playerNumber, moveId);
      return {
        success: tsResult.success,
        error: tsResult.error,
        gameState: tsResult.gameState,
        gameResult: tsResult.gameResult,
      };
    }

    if (mode === 'python') {
      let py: RulesEvalResponse;
      try {
        py = await this.pythonClient.evaluateMove(beforeState, selected as Move);
      } catch (err) {
        this.diagnostics.pythonEvalFailures += 1;
        this.diagnostics.pythonBackendFallbacks += 1;

        logRulesMismatch('backend_fallback', {
          note: 'RINGRIFT_RULES_MODE=python: Python rules evaluation failed in applyMoveById; falling back to TS GameEngine',
          error: err instanceof Error ? err.message : String(err),
        });

        return this.engine.makeMoveById(playerNumber, moveId);
      }

      if (!py.valid) {
        return {
          success: false,
          error: py.validationError || 'Invalid move selection',
          gameState: beforeState,
        };
      }

      const tsResult = await this.engine.makeMoveById(playerNumber, moveId);

      this.compareTsAndPython(tsResult, py);

      return tsResult;
    }

    // TS-authoritative path: use the TS GameEngine as the source of truth.
    return this.engine.makeMoveById(playerNumber, moveId);
  }

  /**
   * Expose a snapshot of Python-rules diagnostics for observability and
   * tests. The returned object is a shallow clone to prevent external
   * mutation of internal counters.
   */
  getDiagnostics(): RulesDiagnostics {
    return { ...this.diagnostics };
  }

  /**
   * Internal helper: compare a TS RulesResult against a Python
   * RulesEvalResponse and increment parity metrics / logs on mismatch.
   * Used in python-authoritative mode to track parity.
   */
  private compareTsAndPython(tsResult: RulesResult, py: RulesEvalResponse): void {
    const tsValid = tsResult.success;
    const pyValid = py.valid;

    const mode = getRulesMode();
    const suite = mode === 'python' ? 'runtime_python_mode' : 'runtime_ts';

    if (tsValid !== pyValid) {
      rulesParityMetrics.validMismatch.inc();
      logRulesMismatch('valid', {
        tsValid,
        pyValid,
        mode,
      });
      recordRulesParityMismatch({ mismatchType: 'validation', suite });
    }

    if (!tsResult.gameState) {
      return;
    }

    const pyHash = py.stateHash;
    const pyS = py.sInvariant;
    const pyStatus = py.gameStatus;
    const hasFinitePyS = typeof pyS === 'number' && Number.isFinite(pyS);

    if (!py.nextState && !pyHash && !hasFinitePyS && !pyStatus) {
      return;
    }

    const tsAfter = tsResult.gameState;
    const tsStatus = tsAfter.gameStatus;

    if (pyHash) {
      const tsHash = hashGameState(tsAfter);
      if (tsHash !== pyHash) {
        rulesParityMetrics.hashMismatch.inc();
        logRulesMismatch('hash', {
          tsHash,
          pyHash,
          mode,
        });
        recordRulesParityMismatch({ mismatchType: 'hash', suite });
      }
    }

    if (hasFinitePyS) {
      const tsS = computeProgressSnapshot(tsAfter).S;
      if (tsS !== pyS) {
        rulesParityMetrics.sMismatch.inc();
        logRulesMismatch('S', {
          tsS,
          pyS,
          mode,
        });
        recordRulesParityMismatch({ mismatchType: 's_invariant', suite });
      }
    }

    if (pyStatus && tsStatus !== pyStatus) {
      rulesParityMetrics.gameStatusMismatch.inc();
      logRulesMismatch('gameStatus', {
        tsStatus,
        pyStatus,
        mode,
      });
      recordRulesParityMismatch({ mismatchType: 'game_status', suite });
    }
  }
}
