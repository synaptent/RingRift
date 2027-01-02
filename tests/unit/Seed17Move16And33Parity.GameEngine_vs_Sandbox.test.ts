import { BoardType, GameState, Move } from '../../src/shared/types/game';
import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import { summarizeBoard, computeProgressSnapshot } from '../../src/shared/engine/core';
import { runSandboxAITrace, createBackendEngineFromInitialState } from '../utils/traces';
import {
  describeMoveForLog,
  describeMovesListForLog,
  findMatchingBackendMove,
  positionsEqual,
} from '../utils/moveMatching';

/**
 * Backend and sandbox once disagreed on two captures of the seed-17 game on
 * square8: an overtaking_capture at move 16 that the backend didn't offer, and
 * a continue_capture_segment at move 33 after the backend had already left
 * chain_capture.
 *
 * The sandbox AI chooses other moves today, so neither move number is a capture
 * any more. These tests replay today's game on both engines and compare them
 * before and after every capture and every further step of a chain. They fail
 * if the game contains none.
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

maybeDescribe('Seed17 early capture parity: GameEngine vs ClientSandboxEngine', () => {
  const boardType: BoardType = 'square8';
  const numPlayers = 2;
  const seed = 17;
  const MAX_STEPS = 80;

  function createDeterministicSandboxHandler(): SandboxInteractionHandler {
    const handler: SandboxInteractionHandler = {
      async requestChoice<TChoice>(choice: TChoice): Promise<any> {
        const anyChoice: any = choice;

        if (anyChoice.type === 'capture_direction') {
          const options = anyChoice.options || [];
          if (options.length === 0) {
            throw new Error('SandboxInteractionHandler: no options for capture_direction');
          }

          // Deterministically pick the option with the smallest landing x,y
          // to keep simulations reproducible given a fixed Math.random.
          let selected = options[0];
          for (const opt of options) {
            if (
              opt.landingPosition.x < selected.landingPosition.x ||
              (opt.landingPosition.x === selected.landingPosition.x &&
                opt.landingPosition.y < selected.landingPosition.y)
            ) {
              selected = opt;
            }
          }

          return {
            choiceId: anyChoice.id,
            playerNumber: anyChoice.playerNumber,
            choiceType: anyChoice.type,
            selectedOption: selected,
          } as any;
        }

        const selectedOption = anyChoice.options ? anyChoice.options[0] : undefined;
        return {
          choiceId: anyChoice.id,
          playerNumber: anyChoice.playerNumber,
          choiceType: anyChoice.type,
          selectedOption,
        } as any;
      },
    };

    return handler;
  }

  function createSandboxEngineFromInitialState(initial: GameState): ClientSandboxEngine {
    const boardType = initial.boardType;
    const numPlayers = initial.players.length;

    const config: SandboxConfig = {
      boardType,
      numPlayers,
      playerKinds: initial.players
        .slice()
        .sort((a, b) => a.playerNumber - b.playerNumber)
        .map((p) => p.type as 'human' | 'ai'),
    };

    const handler = createDeterministicSandboxHandler();
    return new ClientSandboxEngine({ config, interactionHandler: handler, traceMode: true });
  }

  function comparableState(move: Move, state: GameState) {
    return {
      move: `${move.moveNumber}: ${describeMoveForLog(move)}`,
      currentPlayer: state.currentPlayer,
      currentPhase: state.currentPhase,
      board: summarizeBoard(state.board),
      progress: computeProgressSnapshot(state),
    };
  }

  /**
   * Replays the sandbox game on a fresh sandbox engine and a fresh backend
   * engine. Around every move of the given type, both must be in the same
   * state, and the backend must offer exactly that move.
   */
  async function compareEnginesAtEvery(
    type: 'overtaking_capture' | 'continue_capture_segment'
  ): Promise<number> {
    const trace = await runSandboxAITrace(boardType, numPlayers, seed, MAX_STEPS);
    const sandboxEngine = createSandboxEngineFromInitialState(trace.initialState);
    const backendEngine = createBackendEngineFromInitialState(trace.initialState);
    let compared = 0;

    for (const [index, { action: move }] of trace.entries.entries()) {
      const isCompared = move.type === type;
      const backendBefore = backendEngine.getGameState();

      if (isCompared) {
        const sandboxBefore = sandboxEngine.getGameState();
        expect(comparableState(move, backendBefore)).toEqual(comparableState(move, sandboxBefore));
        expect(backendBefore.currentPlayer).toBe(move.player);
        if (type === 'continue_capture_segment') {
          expect(backendBefore.currentPhase).toBe('chain_capture');
        }
      }

      const backendMoves = backendEngine.getValidMoves(backendBefore.currentPlayer);
      const matching = findMatchingBackendMove(move, backendMoves);
      if (!matching || !positionsEqual(matching.captureTarget, move.captureTarget)) {
        throw new Error(
          `The backend doesn't offer move ${move.moveNumber} (${describeMoveForLog(move)}) in ` +
            `${backendBefore.currentPhase}. It offers: ${describeMovesListForLog(backendMoves)}`
        );
      }

      const { id, timestamp, moveNumber, ...payload } = matching;
      const result = await backendEngine.makeMove(payload);
      if (!result.success) {
        throw new Error(`The backend refuses move ${move.moveNumber}: ${result.error}`);
      }
      await sandboxEngine.applyCanonicalMove(move);

      if (isCompared) {
        const backendAfter = backendEngine.getGameState();
        expect(comparableState(move, backendAfter)).toEqual(
          comparableState(move, sandboxEngine.getGameState())
        );
        const next = trace.entries[index + 1]?.action;
        if (next) {
          const chainGoesOn = next.type === 'continue_capture_segment';
          expect(backendAfter.currentPhase === 'chain_capture').toBe(chainGoesOn);
        }
        compared++;
      }
    }

    return compared;
  }

  test('both engines offer and apply every overtaking_capture alike', async () => {
    expect(await compareEnginesAtEvery('overtaking_capture')).toBeGreaterThan(0);
  });

  test('both engines stay in chain_capture for every further step and leave it together', async () => {
    expect(await compareEnginesAtEvery('continue_capture_segment')).toBeGreaterThan(0);
  });
});
