import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';

async function finishAfterReload(boardType: 'square8' | 'hex8', numPlayers: number) {
  const playerKinds = Array(numPlayers).fill('human');
  const interactionHandler = { requestChoice: jest.fn() };
  const create = () =>
    new ClientSandboxEngine({
      config: { boardType, numPlayers, playerKinds },
      interactionHandler,
    });
  const first = create();
  const at = boardType === 'square8' ? { x: 3, y: 3 } : { x: 0, y: 0, z: 0 };
  expect(await first.tryPlaceRings(at, 1)).toBe(true);
  const restored = create();
  restored.initFromSerializedState(
    JSON.parse(JSON.stringify(first.getSerializedState())),
    playerKinds,
    interactionHandler,
    undefined,
    undefined,
    first.getSerializedOpening() ?? undefined
  );
  expect(restored.getGameState().moveHistory).toHaveLength(1);
  expect(restored.getGameState().history).toHaveLength(0);
  expect(restored.forfeitOnTime(1)).toBe(true);
  if (numPlayers === 3) {
    expect(await restored.tryPlaceRings({ x: 4, y: 4 }, 2)).toBe(true);
    expect(restored.forfeitOnTime(2)).toBe(true);
  }
  const game = restored.getGameState();
  const result = restored.getVictoryResult();
  expect(game).toMatchObject({ gameStatus: 'completed', winner: numPlayers });
  expect(result?.winner).toEqual(numPlayers);
  const frame = (index: number) => restored.getStateAtMoveIndex(index);
  expect(frame(0)?.board.stacks.size).toBe(0);
  expect(frame(1)?.board.stacks.size).toBe(1);
  return { game, result, frame };
}

it.each(['square8', 'hex8'] as const)(
  'reviews the saved %s placement before a clock ending',
  async (board) => {
    const { game, result, frame } = await finishAfterReload(board, 2);
    const read = jest.fn(frame);
    const review = await loadSandboxReview(game, read, result);
    expect(review.moves.map((m) => m.type)).toEqual(['place_ring']);
    expect(review.boardAt(0)?.stacks.size).toBe(0);
    expect(review.stateAt?.(1)).toMatchObject({ gameStatus: 'completed', winner: 2 });
    expect(read).toHaveBeenCalledTimes(2);
  }
);

it('validates the moves after reload against the matching tail of the game', async () => {
  const { game, result, frame } = await finishAfterReload('square8', 3);
  expect(game.history).toHaveLength(3);
  const review = await loadSandboxReview(game, frame, result);
  expect(review.moves.map((m) => m.type)).toEqual([
    'place_ring',
    'timeout',
    'place_ring',
    'timeout',
  ]);
  expect([0, 1, 2, 3, 4].map((n) => review.boardAt(n)?.stacks.size)).toEqual([0, 1, 0, 1, 0]);
});

it('does not infer an ending or an opening when the log is partial', async () => {
  const { game, result, frame } = await finishAfterReload('square8', 2);
  await expect(loadSandboxReview(game, frame)).rejects.toThrow(/no complete set/i);
  await expect(
    loadSandboxReview(game, (index) => (index ? frame(index) : null), result)
  ).rejects.toThrow(/no complete set/i);
  if (!result) throw new Error('Expected a result');
  await expect(loadSandboxReview(game, frame, { ...result, winner: 1 })).rejects.toThrow();
  await expect(loadSandboxReview(game, frame, { ...result, reason: 'draw' })).rejects.toThrow();
  const moves = [{ ...game.moveHistory[0], player: 2 }];
  await expect(loadSandboxReview({ ...game, moveHistory: moves }, frame, result)).rejects.toThrow(
    /move 1/i
  );
});

it('rejects a different saved placement even if both timeouts remove the stacks', async () => {
  const { game, result, frame } = await finishAfterReload('square8', 3);
  const moves = game.moveHistory.slice();
  moves[0] = { ...moves[0], to: { x: 2, y: 3 } };
  await expect(loadSandboxReview({ ...game, moveHistory: moves }, frame, result)).rejects.toThrow();
});

it('keeps checking the surviving action and the board on each side of the reload', async () => {
  const { game, result, frame } = await finishAfterReload('square8', 3);
  const [entry, ...rest] = game.history;
  await expect(
    loadSandboxReview({ ...game, history: [{ ...entry, moveNumber: 1 }, ...rest] }, frame, result)
  ).rejects.toThrow(/move 2/i);
  await expect(
    loadSandboxReview({ ...game, history: [{ ...entry, actor: 2 }, ...rest] }, frame, result)
  ).rejects.toThrow(/move 2/i);
  await expect(
    loadSandboxReview(game, (i) => (i === 1 ? frame(0) : frame(i)), result)
  ).rejects.toThrow();
  await expect(
    loadSandboxReview(game, (i) => (i === 3 ? frame(0) : frame(i)), result)
  ).rejects.toThrow();
});

it.each(['square8', 'hex8'] as const)(
  'identifies the expired clock after a saved %s placement',
  async (board) => {
    const { game, result, frame } = await finishAfterReload(board, 2);
    const review = await loadSandboxReview(game, frame, result);
    expect(review.clockEnding).toEqual({ expiredSeat: 1, winner: 2 });
    await expect(loadSandboxReview({ ...game, currentPlayer: 2 }, frame, result)).rejects.toThrow();
  }
);

it('does not append an extra clock to a review that already records the departures', async () => {
  const { game, result, frame } = await finishAfterReload('square8', 3);
  const review = await loadSandboxReview(game, frame, result);
  expect(review.clockEnding).toBeUndefined();
  expect(review.moves.filter((move) => move.type === 'timeout').map((move) => move.player)).toEqual(
    [1, 2]
  );
});

it('reviews the original placement under the new live scenario id', async () => {
  const playerKinds = ['human', 'human'] as const;
  const interactionHandler = { requestChoice: jest.fn() };
  const create = () =>
    new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: [...playerKinds] },
      interactionHandler,
    });
  const first = create();
  expect(await first.tryPlaceRings({ x: 3, y: 3 }, 1)).toBe(true);
  const saved = first.getSerializedState();
  const opening = first.getSerializedOpening();
  if (!opening) throw new Error('Expected a saved opening');
  const before = JSON.stringify(opening);
  const next = create();
  const gameId = 'different-live-scenario-id';
  next.initFromSerializedState(
    { ...saved, gameId },
    [...playerKinds],
    interactionHandler,
    undefined,
    undefined,
    opening,
    true
  );
  expect(next.forfeitOnTime(1)).toBe(true);
  const review = await loadSandboxReview(
    next.getGameState(),
    (i) => next.getStateAtMoveIndex(i),
    next.getVictoryResult()
  );
  expect(review.stateAt?.(0)?.id).toBe(gameId);
  expect(review.stateAt?.(1)).toMatchObject({ id: gameId, gameStatus: 'completed', winner: 2 });
  expect(JSON.stringify(opening)).toEqual(before);
});

it.each([
  ['square8', false],
  ['hex8', false],
  ['square8', true],
  ['hex8', true],
] as const)(
  'replays a %s position played to a board result after reload (multiplier %s)',
  async (boardType, multiplier) => {
    const playerKinds: 'human'[] = ['human', 'human'];
    const interactionHandler = {
      requestChoice: jest.fn().mockImplementation(async (choice) => ({
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption: choice.options[0],
      })),
    };
    const create = () =>
      new ClientSandboxEngine({
        config: {
          boardType,
          numPlayers: 2,
          playerKinds,
          ...(multiplier && { rulesOptions: rulesForNewGame(boardType, 2) }),
        },
        interactionHandler,
      });
    let game = create();
    // Use the same deterministic actions as gameReview.sandbox, across a real save boundary.
    for (let i = 0; i < 250; i++) {
      if (i === 4) {
        const resumed = create();
        resumed.initFromSerializedState(
          game.getSerializedState(),
          playerKinds,
          interactionHandler,
          undefined,
          undefined,
          game.getSerializedOpening() ?? undefined,
          true
        );
        expect(resumed.getGameState().history).toHaveLength(0);
        game = resumed;
      }
      const state = game.getGameState();
      if (state.gameStatus !== 'active') break;
      const moves = game.getValidMoves(state.currentPlayer);
      await game.applyCanonicalMove(moves[(i * 31 + 11) % moves.length]);
    }
    const end = game.getGameState();
    expect(end.gameStatus).toBe('completed');
    expect(end.moveHistory.length).toBeGreaterThan(end.history.length);
    const frame = (i: number) => game.getStateAtMoveIndex(i);
    const result = game.getVictoryResult();
    const review = await loadSandboxReview(end, frame, result);
    expect(review.stateAt?.(end.moveHistory.length)).toMatchObject({
      gameStatus: 'completed',
      winner: end.winner,
    });
    expect(review.clockEnding).toBeUndefined();
    if (multiplier) {
      const score = end.turnPoints;
      if (!score) throw new Error('Expected multiplier points after reload');
      expect(review.stateAt?.(end.moveHistory.length)?.turnPoints).toEqual(score);
      const changed = { ...score, points: [score.points[0], score.points[1] + 1] };
      await expect(
        loadSandboxReview({ ...end, turnPoints: changed }, frame, result)
      ).rejects.toThrow(/recorded/);
    }
  }
);
