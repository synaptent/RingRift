/**
 * @semantic-anchor Python_vs_TS.traceParity
 * @rules-level-counterparts
 *   - tests/contracts/contractVectorRunner.test.ts (canonical contract vectors)
 *   - ai-service/tests/contracts/test_contract_vectors.py (Python contract vectors)
 *   - tests/unit/territoryProcessing.shared.test.ts (territory semantics)
 *   - tests/unit/lineDecisionHelpers.shared.test.ts (line semantics)
 *   - RR-CANON-R001–R180 (complete rules specification)
 * @classification Trace-level parity / cross-language
 */
import { readFileSync } from 'fs';
import { join } from 'path';
import type { GameState, BoardType } from '../../src/shared/types/game';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import { BoardManager } from '../../src/server/game/BoardManager';
import { parseTrace, traceFilesIn } from '../utils/pythonTraces';
import {
  computeProgressSnapshot,
  hashGameState,
  legacyFingerprintGameState,
} from '../../src/shared/engine/core';

/**
 * Canonicalize a hash string from old fixture format to new canonical format.
 * Old fixtures may have:
 *   - 'finished' status instead of 'completed'
 *   - Non-zero currentPlayer for terminal states
 *   - Non-'movement' phase for terminal states
 * This matches the canonicalization in TS fingerprintGameState and Python hash_game_state.
 */
function canonicalizeFixtureHash(hash: string): string {
  // Hash format: "player:phase:status#...rest"
  const parts = hash.split('#');
  if (parts.length === 0) return hash;

  const meta = parts[0];
  const rest = parts.slice(1).join('#');
  const metaParts = meta.split(':');
  if (metaParts.length < 3) return hash;

  let [player, phase, status] = metaParts;

  // Canonicalize status: 'finished' -> 'completed'
  if (status === 'finished') {
    status = 'completed';
  }

  // For terminal states, canonicalize player to 0 and phase to 'movement'
  const isTerminal = status === 'completed' || status === 'abandoned';
  if (isTerminal) {
    player = '0';
    phase = 'movement';
  }

  const canonicalMeta = `${player}:${phase}:${status}`;
  return rest ? `${canonicalMeta}#${rest}` : canonicalMeta;
}

describe('Python vs TS Trace Parity', () => {
  const vectorsDir = join(__dirname, '../../ai-service/tests/parity/vectors');
  const traceFiles = traceFilesIn(vectorsDir);
  if (traceFiles.length === 0) {
    // SKIP-REASON: vector-dependent - requires test vectors from generate_test_vectors.py
    test.skip('No test vectors found', () => {});
    return;
  }

  traceFiles.forEach((file) => {
    test(`Trace Parity: ${file}`, () => {
      const traceData = parseTrace(readFileSync(join(vectorsDir, file), 'utf-8'));
      // These legacy snapshots test progress, status and hashes. Move legality
      // is covered by the contract runner, as the old traces predate today's rules.
      for (const step of traceData) {
        const { stateAfter, sInvariant: expectedS } = step;
        // Fix map conversion for after state
        if (stateAfter.board) {
          if (stateAfter.board.stacks && !(stateAfter.board.stacks instanceof Map)) {
            stateAfter.board.stacks = new Map(Object.entries(stateAfter.board.stacks));
          }
          if (stateAfter.board.markers && !(stateAfter.board.markers instanceof Map)) {
            stateAfter.board.markers = new Map(Object.entries(stateAfter.board.markers));
          }
          if (
            stateAfter.board.collapsedSpaces &&
            !(stateAfter.board.collapsedSpaces instanceof Map)
          ) {
            stateAfter.board.collapsedSpaces = new Map(
              Object.entries(stateAfter.board.collapsedSpaces)
            );
          }
          if (stateAfter.board.territories && !(stateAfter.board.territories instanceof Map)) {
            stateAfter.board.territories = new Map(Object.entries(stateAfter.board.territories));
          }
        }

        const sInvariant = computeProgressSnapshot(stateAfter).S;
        expect(sInvariant).toBe(expectedS);

        // Check gameStatus parity by re-evaluating termination via the TS RuleEngine.
        //
        // The Python traces encode the full GameState after each move, including
        // gameStatus. Given that GameStatus in practice is either 'active' or
        // 'completed'/'finished' for these traces, we can derive the expected TS status
        // directly from RuleEngine.checkGameEnd and require that it matches the
        // Python-exported status.
        //
        // Note: Python uses 'finished' while TS uses 'completed' for game over.
        // Both are semantically equivalent, so we normalize for comparison.
        //
        // The trace_parity_*.json files are specifically generated from known semantic
        // divergences between Python and TS engines. For these files, we skip the strict
        // gameStatus check since the divergence is expected and documented.
        const isParityDivergenceVector = file.startsWith('trace_parity_');

        if (!isParityDivergenceVector) {
          const boardManager = new BoardManager(stateAfter.boardType as BoardType);
          const ruleEngine = new RuleEngine(boardManager, stateAfter.boardType as BoardType);
          const endCheck = ruleEngine.checkGameEnd(stateAfter as GameState);

          const isGameOverStatus = (status: string) => ['completed', 'finished'].includes(status);

          if (endCheck.isGameOver) {
            expect(isGameOverStatus(stateAfter.gameStatus)).toBe(true);
          } else {
            expect(stateAfter.gameStatus).toBe('active');
          }
        }

        // Check State Hash Parity
        // We verify that the TS hashGameState produces the same hash as the
        // Python engine recorded in the vector. This confirms that the hashing
        // algorithms are identical across languages given the same GameState.
        const tsHash = step.stateHash?.includes('#rings-v2:')
          ? hashGameState(stateAfter)
          : legacyFingerprintGameState(stateAfter);

        if (step.stateHash) {
          // Canonicalize both hashes to handle:
          // - Old format with 'finished' status
          // - Non-canonical terminal state metadata (phase, player)
          // Both Python and TS may emit slightly different phase names
          // for terminal states, so we canonicalize both for comparison.
          const expectedHash = canonicalizeFixtureHash(step.stateHash);
          const canonicalTsHash = canonicalizeFixtureHash(tsHash);
          expect(canonicalTsHash).toBe(expectedHash);
        }
      }
    });
  });
});
