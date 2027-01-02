import { BoardType } from '../../src/shared/types/game';
import { runSandboxAITrace, createBackendEngineFromInitialState } from '../utils/traces';
import { hashGameState, summarizeBoard } from '../../src/shared/engine/core';
import { findMatchingBackendMove } from '../utils/moveMatching';

/**
 * Replays the sandbox's seed-17 game on a fresh backend GameEngine and compares
 * phase and state hash after every move. It fails at the FIRST move that the
 * backend doesn't offer, refuses or answers with another state, and prints both
 * sides of that step.
 *
 * To keep core CI fast, this suite is opt-in via the
 * RINGRIFT_ENABLE_SEED17_PARITY env var. When unset/false it is skipped;
 * when set to '1' or 'true' it runs as a normal describe().
 */
const SEED17_PARITY_ENABLED =
  typeof process !== 'undefined' &&
  !!(process as any).env &&
  ['1', 'true', 'TRUE'].includes((process as any).env.RINGRIFT_ENABLE_SEED17_PARITY ?? '');

const maybeDescribe = SEED17_PARITY_ENABLED ? describe : describe.skip;

maybeDescribe('Trace parity first-divergence helper: square8 / 2p / seed=17', () => {
  const boardType: BoardType = 'square8';
  const numPlayers = 2;
  const seed = 17;
  const MAX_STEPS = 80;

  test('backend and sandbox agree on phase and state hash after every move of seed 17', async () => {
    const trace = await runSandboxAITrace(boardType, numPlayers, seed, MAX_STEPS);
    const engine = createBackendEngineFromInitialState(trace.initialState);

    let firstMismatchIndex = -1;

    for (let i = 0; i < trace.entries.length; i++) {
      const entry = trace.entries[i];
      const move = entry.action;

      const backendBefore = engine.getGameState();
      const backendMoves = engine.getValidMoves(backendBefore.currentPlayer);
      const matching = findMatchingBackendMove(move, backendMoves);

      if (!matching) {
        firstMismatchIndex = i;
        // eslint-disable-next-line no-console
        console.log('FIRST MOVE MATCH FAILURE at index', i, 'moveNumber', move.moveNumber);
        // eslint-disable-next-line no-console
        console.log('Sandbox Move:', JSON.stringify(move, null, 2));
        // eslint-disable-next-line no-console
        console.log(
          'Backend State Summary (before move):',
          JSON.stringify(summarizeBoard(backendBefore.board), null, 2)
        );
        // eslint-disable-next-line no-console
        console.log('Backend State Hash (before move):', hashGameState(backendBefore));
        // eslint-disable-next-line no-console
        console.log('Backend currentPlayer/currentPhase BEFORE move:', {
          currentPlayer: backendBefore.currentPlayer,
          currentPhase: backendBefore.currentPhase,
          gameStatus: backendBefore.gameStatus,
        });
        // eslint-disable-next-line no-console
        console.log('Sandbox phase/status BEFORE move (from trace entry):', {
          actor: entry.actor,
          phaseBefore: entry.phaseBefore,
          statusBefore: entry.statusBefore,
        });
        break;
      }

      const { id, timestamp, moveNumber, ...payload } = matching;
      const result = await engine.makeMove(payload);
      if (!result.success) {
        firstMismatchIndex = i;
        // eslint-disable-next-line no-console
        console.log(
          'BACKEND makeMove failure at index',
          i,
          'moveNumber',
          move.moveNumber,
          'error:',
          result.error
        );
        break;
      }

      const backendAfter = engine.getGameState();
      const backendHashAfter = hashGameState(backendAfter);
      const sandboxHashAfter = entry.stateHashAfter;

      const backendPhaseAfter = backendAfter.currentPhase;
      const backendPlayerAfter = backendAfter.currentPlayer;
      const sandboxPhaseAfter = entry.phaseAfter;
      const sandboxActor = entry.actor;

      if (backendPhaseAfter !== sandboxPhaseAfter) {
        firstMismatchIndex = i;
        // eslint-disable-next-line no-console
        console.log('FIRST PHASE DIVERGENCE at index', i, 'moveNumber', move.moveNumber);
        // eslint-disable-next-line no-console
        console.log('Sandbox phases/status (from trace entry):', {
          actor: sandboxActor,
          phaseBefore: entry.phaseBefore,
          phaseAfter: entry.phaseAfter,
          statusBefore: entry.statusBefore,
          statusAfter: entry.statusAfter,
        });
        // eslint-disable-next-line no-console
        console.log('Backend phases/status AFTER move (from live state):', {
          currentPlayer: backendPlayerAfter,
          currentPhase: backendPhaseAfter,
          gameStatus: backendAfter.gameStatus,
        });

        const backendHistoryLast = backendAfter.history[backendAfter.history.length - 1];
        // eslint-disable-next-line no-console
        console.log(
          'Backend last history entry (if any):',
          backendHistoryLast && {
            actor: backendHistoryLast.actor,
            phaseBefore: backendHistoryLast.phaseBefore,
            phaseAfter: backendHistoryLast.phaseAfter,
            statusBefore: backendHistoryLast.statusBefore,
            statusAfter: backendHistoryLast.statusAfter,
          }
        );

        // eslint-disable-next-line no-console
        console.log(
          'Sandbox State Summary AFTER move:',
          JSON.stringify(entry.boardAfterSummary, null, 2)
        );
        // eslint-disable-next-line no-console
        console.log(
          'Backend State Summary AFTER move:',
          JSON.stringify(summarizeBoard(backendAfter.board), null, 2)
        );
        break;
      }

      if (backendHashAfter !== sandboxHashAfter) {
        firstMismatchIndex = i;
        // eslint-disable-next-line no-console
        console.log('FIRST HASH DIVERGENCE at index', i, 'moveNumber', move.moveNumber);
        // eslint-disable-next-line no-console
        console.log('Sandbox Move at divergence:', JSON.stringify(move, null, 2));
        // eslint-disable-next-line no-console
        console.log(
          'Sandbox State Summary BEFORE move (from trace entry):',
          JSON.stringify(entry.boardBeforeSummary, null, 2)
        );
        // eslint-disable-next-line no-console
        console.log('Sandbox State Hash (before move):', entry.stateHashBefore);
        // eslint-disable-next-line no-console
        console.log(
          'Sandbox State Summary AFTER move:',
          JSON.stringify(entry.boardAfterSummary, null, 2)
        );
        // eslint-disable-next-line no-console
        console.log('Sandbox State Hash (after move):', sandboxHashAfter);
        // eslint-disable-next-line no-console
        console.log(
          'Backend State Summary AFTER move:',
          JSON.stringify(summarizeBoard(backendAfter.board), null, 2)
        );
        // eslint-disable-next-line no-console
        console.log('Backend State Hash (after move):', backendHashAfter);
        // eslint-disable-next-line no-console
        console.log('Backend currentPlayer/currentPhase AFTER move:', {
          currentPlayer: backendPlayerAfter,
          currentPhase: backendPhaseAfter,
          gameStatus: backendAfter.gameStatus,
        });
        // eslint-disable-next-line no-console
        console.log('Sandbox phase/status AFTER move (from trace entry):', {
          actor: sandboxActor,
          phaseAfter: entry.phaseAfter,
          statusAfter: entry.statusAfter,
        });
        break;
      }
    }

    if (firstMismatchIndex === -1) {
      // eslint-disable-next-line no-console
      console.log('No hash/phase divergence found for seed 17 up to maxSteps', MAX_STEPS);
    } else {
      throw new Error(
        `Backend vs Sandbox trace parity divergence for seed 17 at index ${firstMismatchIndex}. ` +
          'See earlier console diagnostics for phase/hash mismatch details.'
      );
    }

    expect(trace.entries.length).toBeGreaterThan(0);
  });
});
