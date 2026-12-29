import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { scoreOfTurn } from '../../src/shared/engine/multiplierScoring';

const interactionHandler = { requestChoice: jest.fn() };
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value));

describe.each(['square8', 'hex8'] as const)(
  'points when playing on from a finished %s game',
  (boardType) => {
    const center = boardType === 'square8' ? { x: 3, y: 3 } : { x: 0, y: 0, z: 0 };
    const seats = (n: number) => Array.from({ length: n }, () => 'human' as const);
    function create(n: number) {
      return new ClientSandboxEngine({
        config: {
          boardType,
          numPlayers: n,
          playerKinds: seats(n),
          rulesOptions: rulesForNewGame(boardType, n),
        },
        interactionHandler,
      });
    }
    function gameWithCredits(credits: number[]) {
      const game = create(credits.length);
      const start = game.getSerializedState();
      credits.forEach((rings, i) => {
        start.players[i].eliminatedRings = rings;
        start.players[i].ringsInHand -= rings;
        start.board.eliminatedRings[i + 1] = rings;
        start.totalRingsEliminated = (start.totalRingsEliminated ?? 0) + rings;
      });
      start.turnPoints = { points: [...credits], ringsAtTurnStart: credits[0] };
      game.initFromSerializedState(copy(start), seats(credits.length), interactionHandler);
      return game;
    }

    function reload(
      game: ClientSandboxEngine,
      state = copy(game.getSerializedState()),
      reopen = true
    ) {
      const n = state.players.length;
      const result = create(n);
      result.initFromSerializedState(
        state,
        seats(n),
        interactionHandler,
        undefined,
        undefined,
        game.getSerializedOpening() ?? undefined,
        reopen
      );
      return result;
    }

    function practice() {
      const finished = gameWithCredits([0, 2, 1]);
      expect(finished.forfeitOnTime(1)).toBe(true);
      expect(finished.forfeitOnTime(2)).toBe(true);
      return reload(finished);
    }

    it('keeps the opening when practice reaches a new round victory', async () => {
      const game = practice();
      const turns =
        boardType === 'square8'
          ? [
              [
                { x: 3, y: 3 },
                { x: 3, y: 4 },
              ],
              [
                { x: 0, y: 1 },
                { x: 0, y: 2 },
              ],
              [
                { x: 7, y: 6 },
                { x: 7, y: 7 },
              ],
            ]
          : [
              [
                { x: 0, y: 0, z: 0 },
                { x: 0, y: 1, z: -1 },
              ],
              [
                { x: -3, y: 1, z: 2 },
                { x: -3, y: 2, z: 1 },
              ],
              [
                { x: 3, y: 0, z: -3 },
                { x: 3, y: -1, z: -2 },
              ],
            ];
      for (const [from, to] of turns) {
        expect(await game.tryPlaceRings(from, 1)).toBe(true);
        await game.handleHumanCellClick(to);
      }
      expect(game.getVictoryResult()?.reason).toBe('last_player_standing');
      const again = reload(game);
      expect(again.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
      expect(again.getStateAtMoveIndex(2)?.gameStatus).toBe('active');
    });
    it('keeps the original opening after saving a reopened position again', () => {
      const game = practice();
      const again = reload(game);
      expect(again.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
      expect(again.getStateAtMoveIndex(1)?.currentPlayer).toBe(2);
      expect(again.getGameState().turnPoints).toEqual({ points: [0, 2, 1], ringsAtTurnStart: 1 });
    });

    it('keeps the original opening when saved after placing a practice ring', async () => {
      const game = practice();
      expect(await game.tryPlaceRings(center, 1)).toBe(true);
      const again = reload(game);
      // A history rebuild should cross the same practice boundary.
      again['_stateSnapshots'].pop();
      expect(again.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
      expect(again.getStateAtMoveIndex(2)).toMatchObject({
        gameStatus: 'active',
        currentPlayer: 3,
        currentPhase: 'ring_placement',
        turnPoints: { points: [0, 2, 1], ringsAtTurnStart: 1 },
      });
      expect(again.getUndoIndex()).toBe(2);
      const before = again.getPlaybackUntil(2);
      if (!before) throw new Error('No practice position');
      const back = create(3);
      back.resumeFrom(again, before, interactionHandler);
      expect(back.getGameState().turnPoints).toEqual({ points: [0, 2, 1], ringsAtTurnStart: 1 });
    });

    it('keeps the original opening when saved after a practice turn', async () => {
      const game = practice();
      expect(await game.tryPlaceRings(center, 1)).toBe(true);
      const landing = boardType === 'square8' ? { x: 3, y: 4 } : { x: 0, y: 1, z: -1 };
      await game.handleHumanCellClick(landing);
      const again = reload(game);
      expect(again.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
      expect(again.getStateAtMoveIndex(2)).toMatchObject({
        gameStatus: 'active',
        currentPlayer: 3,
        currentPhase: 'ring_placement',
        turnPoints: { points: [0, 2, 1], ringsAtTurnStart: 1 },
      });
      expect(again.getGameState().turnPoints).toEqual({ points: [0, 2, 1], ringsAtTurnStart: 1 });
    });

    it.each(['points', 'starting count'])(
      'rejects a different %s when rebuilding the history',
      (field) => {
        const game = practice();
        const saved = copy(game.getSerializedState());
        if (!saved.turnPoints) throw new Error('Missing score');
        if (field === 'points') saved.turnPoints.points[2]++;
        else saved.turnPoints.ringsAtTurnStart = 0;
        const altered = reload(game, saved);
        expect(altered.getGameState().turnPoints).toEqual(saved.turnPoints);
        expect(altered.getStateAtMoveIndex(0)).toBeNull();
        expect(altered.getUndoIndex()).toBeNull();
      }
    );

    it('never reconstructs a practice continuation for a recording', async () => {
      const game = practice();
      expect(await game.tryPlaceRings(center, 1)).toBe(true);
      const review = reload(game, undefined, false);
      expect(review.getStateAtMoveIndex(0)).toBeNull();
      expect(review.getUndoIndex()).toBeNull();
    });

    it.each([
      [0, 2],
      [2, 0],
    ])(
      'starts the winning seat at %i credits when the last to leave had %i',
      async (winner, leaving) => {
        const points = [0, leaving, winner];
        const finished = gameWithCredits(points);
        expect(finished.forfeitOnTime(1)).toBe(true);
        expect(finished.forfeitOnTime(2)).toBe(true);
        const save = copy(finished.getSerializedState());
        expect(save).toMatchObject({
          gameStatus: 'completed',
          currentPlayer: 3,
          winner: 3,
          turnPoints: { points, ringsAtTurnStart: leaving },
        });
        const game = reload(finished, save);
        expect(game.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
        expect(game.getStateAtMoveIndex(1)?.currentPlayer).toBe(2);
        expect(save.turnPoints?.ringsAtTurnStart).toBe(leaving);
        expect(game.getGameState()).toMatchObject({
          gameStatus: 'active',
          currentPlayer: 3,
          currentPhase: 'ring_placement',
          turnPoints: { points, ringsAtTurnStart: winner },
        });
        const landing = boardType === 'square8' ? { x: 3, y: 4 } : { x: 0, y: 1, z: -1 };
        expect(await game.tryPlaceRings(center, 1)).toBe(true);
        const earned = scoreOfTurn(game.getGameState());
        const index = game.getUndoIndex();
        expect(index).toBe(2);
        const playback = index === null ? null : game.getPlaybackUntil(index);
        if (!playback) throw new Error('Cannot undo the practice placement');
        const back = create(3);
        back.resumeFrom(game, playback, interactionHandler);
        expect(back.getGameState()).toMatchObject({
          gameStatus: 'active',
          currentPlayer: 3,
          turnPoints: { points, ringsAtTurnStart: winner },
        });
        await game.handleHumanCellClick(landing);
        const after = game.getGameState();
        expect(after.currentPhase).toBe('ring_placement');
        expect(after.moveHistory.map((m) => m.type)).toContain('move_stack');
        expect(after.turnPoints?.points).toEqual(points);
        expect(earned.points).toBe(0);
        expect(game.getStateAtMoveIndex(2)?.turnPoints).toEqual({
          points,
          ringsAtTurnStart: winner,
        });
      }
    );

    it('uses seat four’s own count after three clocks expire', () => {
      const game = gameWithCredits([0, 1, 4, 2]);
      for (const seat of [1, 2, 3]) expect(game.forfeitOnTime(seat)).toBe(true);
      const resumed = reload(game);
      expect(resumed.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
      expect(resumed.getGameState()).toMatchObject({
        currentPlayer: 4,
        currentPhase: 'ring_placement',
        turnPoints: { points: [0, 1, 4, 2], ringsAtTurnStart: 2 },
      });
    });

    it('does not credit a previous turn when only a finished position is available', () => {
      const finished = gameWithCredits([2, 0, 1]);
      expect(finished.forfeitOnTime(1)).toBe(true);
      expect(finished.forfeitOnTime(2)).toBe(true);
      const saved = { ...copy(finished.getSerializedState()), moveHistory: [] };
      const game = create(3);
      game.initFromSerializedState(
        saved,
        seats(3),
        interactionHandler,
        undefined,
        undefined,
        undefined,
        true
      );
      expect(game.getGameState().turnPoints).toEqual({ points: [2, 0, 1], ringsAtTurnStart: 1 });
      expect(saved.turnPoints?.ringsAtTurnStart).toBe(0);
      const review = create(3);
      review.initFromSerializedState(saved, seats(3), interactionHandler);
      expect(review.getGameState()).toMatchObject({
        gameStatus: 'completed',
        winner: 3,
        turnPoints: saved.turnPoints,
      });
    });

    it('continues the original turn when a two-player clock stops mid-move', async () => {
      const game = gameWithCredits([1, 0]);
      expect(await game.tryPlaceRings(center, 1)).toBe(true);
      expect(game.forfeitOnTime(1)).toBe(true);
      const restored = reload(game);
      expect(restored.getGameState()).toMatchObject({
        currentPhase: 'movement',
        currentPlayer: 1,
        turnPoints: { points: [1, 0], ringsAtTurnStart: 1 },
      });
      expect(restored.getStateAtMoveIndex(0)?.currentPlayer).toBe(1);
    });
  }
);
