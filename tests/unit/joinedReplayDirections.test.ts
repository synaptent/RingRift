import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../src/client/services/gameReview';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame, type RulesChoice } from '../../src/shared/engine/standardRules';
import { readStoredMove } from '../../src/shared/replay/storedMove';
import type { BoardState, Move } from '../../src/shared/types/game';
import { moveToMoveRecord } from '../../src/shared/types/gameRecord';
import { addMarker, addStack, pos } from '../utils/fixtures';

function sandbox(choice: RulesChoice) {
  return new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      rulesOptions: rulesForNewGame('square8', 2, choice),
    },
    interactionHandler: { requestChoice: jest.fn() },
  });
}

function movement(
  choice: RulesChoice,
  rings: [number, number],
  setup?: (board: BoardState) => void
) {
  const engine = sandbox(choice);
  const opening = engine.getGameState();
  opening.currentPhase = 'movement';
  addStack(opening.board, pos(0, 0), 1, 2);
  const origin = opening.board.stacks.get('0,0');
  if (!origin) throw new Error('Missing stack');
  origin.rings = rings;
  origin.capHeight = rings[0] === rings[1] ? 2 : 1;
  setup?.(opening.board);
  engine.initFromSerializedState(serializeGameState(opening), ['human', 'human'], {
    requestChoice: jest.fn(),
  });
  return engine;
}

async function playStep(
  engine: ClientSandboxEngine,
  toX: number,
  direction?: number,
  leaves?: Move['leaves']
) {
  const step = engine
    .getValidMoves(1)
    .find(
      (m) =>
        m.type === 'move_stack' &&
        m.to.x === toX &&
        m.to.y === 0 &&
        m.direction?.x === direction &&
        m.leaves === leaves
    );
  if (!step) throw new Error('Missing legal move');
  await engine.applyCanonicalMove(step);
  return step;
}

function reviewSaved(saved: ClientSandboxEngine, change?: (moves: Move[]) => void) {
  // Reload from JSON so review must reconstruct each board from the saved opening and moves.
  const engine = sandbox({});
  engine.initFromSerializedState(
    JSON.parse(JSON.stringify(saved.getSerializedState())),
    ['human', 'human'],
    { requestChoice: jest.fn() },
    undefined,
    undefined,
    saved.getSerializedOpening() ?? undefined
  );
  expect(engine.getGameState().history).toHaveLength(0);
  expect(engine.forfeitOnTime(engine.getGameState().currentPlayer)).toBe(true);
  const game = engine.getGameState();
  change?.(game.moveHistory);
  return loadSandboxReview(game, (i) => engine.getStateAtMoveIndex(i), engine.getVictoryResult());
}

describe('structured movement replays', () => {
  it.each(['sides', 'corners'] as const)(
    'reviews a move across joined edges (%s)',
    async (edges) => {
      const engine = sandbox({ edges });
      expect(await engine.tryPlaceRings(pos(0, 0), 1)).toBe(true);
      await playStep(engine, 7, -1);
      const review = await reviewSaved(engine);
      expect(review.boardAt(2)?.stacks.get('7,0')?.rings).toEqual([1]);
      await expect(
        reviewSaved(engine, (moves) => {
          delete moves[1].direction;
        })
      ).rejects.toThrow('Cannot replay move 2');
    }
  );

  it.each([-1, 1])(
    'keeps the path to e1 with direction %i, including the marker it crosses',
    async (x) => {
      const engine = movement({ edges: 'sides' }, [1, 1], (board) =>
        addMarker(board, pos(6, 0), 2)
      );
      await playStep(engine, 4, x);
      const review = await reviewSaved(engine);
      expect(review.boardAt(1)?.markers.get('6,0')?.player).toBe(x === -1 ? 1 : 2);
    }
  );

  it('replays a capture over h1 instead of the other jump to f1', async () => {
    const engine = movement({ edges: 'corners' }, [1, 1], (board) => {
      addStack(board, pos(7, 0), 2);
      addStack(board, pos(3, 0), 2);
    });
    const jump = engine
      .getValidMoves(1)
      .find(
        (m) =>
          m.type === 'overtaking_capture' && m.to.x === 5 && m.to.y === 0 && m.direction?.x === -1
      );
    if (!jump) throw new Error('Expected a jump over h1');
    await engine.applyCanonicalMove(jump);
    const next = engine
      .getValidMoves(1)
      .find((m) => m.type === 'continue_capture_segment' && m.direction?.x === -1);
    if (!next) throw new Error('Expected a continuation over d1');
    await engine.applyCanonicalMove(next);
    const review = await reviewSaved(engine);
    expect(review.boardAt(1)?.stacks.has('7,0')).toBe(false);
    expect(review.boardAt(1)?.stacks.has('3,0')).toBe(true);
    expect(review.boardAt(1)?.stacks.get('5,0')?.rings).toEqual([1, 1, 2]);
    expect(review.boardAt(2)?.stacks.has('3,0')).toBe(false);

    expect(review.moves.slice(0, 2).map((m) => m.type)).toEqual([
      'overtaking_capture',
      'continue_capture_segment',
    ]);
    for (const move of review.moves.slice(0, 2)) {
      const record = moveToMoveRecord(move);
      const row = {
        moveNumber: move.moveNumber,
        moveType: move.type,
        moveData: JSON.stringify(record),
      };
      expect(readStoredMove(row, move.moveNumber, 2)).toMatchObject({
        direction: pos(-1, 0),
        captureTarget: move.captureTarget,
      });
    }
  });

  it('refuses a fractional direction in a saved move', () => {
    const moveData = {
      type: 'move_stack',
      player: 1,
      from: pos(0, 0),
      to: pos(7, 0),
      direction: pos(-0.5, 0),
    };
    expect(() =>
      readStoredMove({ moveNumber: 1, moveType: moveData.type, moveData }, 1, 2)
    ).toThrow('Cannot replay move 1');
  });

  it.each([undefined, 'top', 'bottom'] as const)(
    'still reviews an unjoined move leaving %s',
    async (leaves) => {
      const engine = movement({ level: leaves ? 'expert' : 'simple' }, [1, 2]);
      const step = await playStep(engine, 2, undefined, leaves);
      expect(moveToMoveRecord(step)).not.toHaveProperty('direction');
      const review = await reviewSaved(engine);
      expect(review.boardAt(1)?.stacks.get('2,0')?.rings).toEqual(
        leaves === 'top' ? [2] : leaves === 'bottom' ? [1] : [1, 2]
      );
    }
  );
});
