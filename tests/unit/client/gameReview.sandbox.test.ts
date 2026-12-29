import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import { legacyFingerprintGameState, summarizeBoard } from '../../../src/shared/engine/core';
import { scorePosition } from '../../../src/shared/engine/finalScore';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import { moveToMoveRecord } from '../../../src/shared/types/gameRecord';
import { games, toRecord } from '../../utils/differentialRecords';

describe('completed sandbox review', () => {
  it.each(['edges', 'corner connections', 'edge rule', 'corner rule', 'claim cost'] as const)(
    'rejects a joined opening frame with different %s',
    async (change) => {
      const { rulesForNewGame } = await import('../../../src/shared/engine/standardRules');
      const rulesOptions = rulesForNewGame('square8', 2, { edges: 'corners' });
      const engine = new ClientSandboxEngine({
        config: {
          boardType: 'square8',
          numPlayers: 2,
          playerKinds: ['human', 'human'],
          rulesOptions,
        },
        interactionHandler: { requestChoice: jest.fn() },
      });
      expect(await engine.tryPlaceRings({ x: 3, y: 3 }, 1)).toBe(true);
      expect(engine.forfeitOnTime(1)).toBe(true);
      const game = engine.getGameState();
      const result = engine.getVictoryResult();
      const read = (step: number) => engine.getStateAtMoveIndex(step);
      const opening = read(0);
      if (!opening || !result) throw new Error('Missing joined game');
      const review = await loadSandboxReview(game, read, result);
      expect(review.boardAt(0)).toMatchObject({ edges: 'joined', territoryJoins: 'corners' });
      const board = { ...opening.board };
      const rules = { ...opening.rulesOptions };
      if (change === 'edges') delete board.edges;
      if (change === 'corner connections') delete board.territoryJoins;
      if (change === 'edge rule') delete rules.boardEdges;
      if (change === 'corner rule') delete rules.territoryJoins;
      if (change === 'claim cost') delete rules.territoryClaim;
      const wrong = { ...opening, board, rulesOptions: rules };
      await expect(
        loadSandboxReview(game, (step) => (step === 0 ? wrong : read(step)), result)
      ).rejects.toThrow(/snapshots/);
    }
  );

  it.each(['square8', 'hex8'] as const)(
    'checks the %s final frame score by seat before displaying the review',
    async (boardType) => {
      const rulesOptions = (
        await import('../../../src/shared/engine/standardRules')
      ).rulesForNewGame(boardType, 2);
      const engine = new ClientSandboxEngine({
        config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'], rulesOptions },
        interactionHandler: { requestChoice: jest.fn() },
      });
      const to = boardType === 'hex8' ? { x: 0, y: 0, z: 0 } : { x: 3, y: 3 };
      expect(await engine.tryPlaceRings(to, 1)).toBe(true);
      expect(engine.forfeitOnTime(1)).toBe(true);
      const result = engine.getVictoryResult();
      const end = engine.getStateAtMoveIndex(1);
      if (!end || !result) throw new Error('Missing final snapshot');
      const game = engine.getGameState();
      const review = (frame: typeof end, current = game) =>
        loadSandboxReview(
          current,
          (step) => (step === 1 ? frame : engine.getStateAtMoveIndex(step)),
          result
        );
      await expect(review(end)).resolves.toBeDefined();
      await expect(review({ ...end, players: [...end.players].reverse() })).resolves.toBeDefined();
      // Unequal totals distinguish the seat from its position in the player array.
      const scored = { ...game, turnPoints: { points: [3, 8], ringsAtTurnStart: 0 } };
      const reversed = { ...end, players: [...end.players].reverse() };
      await expect(
        review({ ...reversed, turnPoints: { points: [8, 3], ringsAtTurnStart: 0 } }, scored)
      ).resolves.toBeDefined();
      await expect(review({ ...reversed, turnPoints: scored.turnPoints }, scored)).rejects.toThrow(
        /recorded score/
      );
      await expect(
        review({ ...end, turnPoints: { points: [0, 9], ringsAtTurnStart: 0 } })
      ).rejects.toThrow(/recorded score/);
      const players = end.players.map((p) => ({
        ...p,
        eliminatedRings: p.playerNumber === 1 ? 3 : 0,
      }));
      await expect(review({ ...end, players })).rejects.toThrow(/recorded score/);
      await expect(review(end)).resolves.toBeDefined();
    }
  );

  it.each(['square8', 'hex8', 'square19', 'hexagonal'] as const)(
    'checks the rings left in each hand on the last %s snapshot',
    async (boardType) => {
      const engine = new ClientSandboxEngine({
        config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
        interactionHandler: { requestChoice: jest.fn() },
      });
      const to = boardType.startsWith('hex') ? { x: 0, y: 0, z: 0 } : { x: 3, y: 3 };
      expect(await engine.tryPlaceRings(to, 1)).toBe(true);
      expect(engine.forfeitOnTime(1)).toBe(true);
      const game = engine.getGameState();
      const result = engine.getVictoryResult();
      const last = engine.getStateAtMoveIndex(1);
      if (!last || !result) throw new Error('Missing final snapshot');
      const review = (players: typeof game.players) =>
        loadSandboxReview(
          game,
          (step) => (step === 1 ? { ...last, players } : engine.getStateAtMoveIndex(step)),
          result
        );
      // Keep the total constant but debit the non-moving player for the placement.
      const reversed = [...last.players].reverse();
      const wrong = reversed.map((player) => ({
        ...player,
        ringsInHand: player.ringsInHand + (player.playerNumber === 1 ? 1 : -1),
      }));
      await expect(review(reversed)).resolves.toBeDefined();
      await expect(review(wrong)).rejects.toThrow(/rings in hand/);
      await expect(review(reversed)).resolves.toBeDefined();
    }
  );

  it('does not mix the sandbox and replay ring counts in one final score', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    expect(await engine.tryPlaceRings({ x: 3, y: 3 }, 1)).toBe(true);
    expect(engine.forfeitOnTime(1)).toBe(true);
    const game = engine.getGameState();
    const result = engine.getVictoryResult();
    if (!result) throw new Error('Missing clock result');
    const frame = (step: number) => engine.getStateAtMoveIndex(step);
    const finalScore = scorePosition(game);
    expect(result.finalScore.ringsRemaining).toEqual({ 1: 1, 2: 0 });
    await expect(loadSandboxReview(game, frame, result)).resolves.toBeDefined();
    await expect(loadSandboxReview(game, frame, { ...result, finalScore })).resolves.toBeDefined();
    finalScore.ringsRemaining[1] = result.finalScore.ringsRemaining[1];
    await expect(loadSandboxReview(game, frame, { ...result, finalScore })).rejects.toThrow(
      /score/
    );
  });

  it('rejects an unsupported or inconsistent opening clock ending', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'hex8', numPlayers: 2, playerKinds: ['human', 'ai'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    const frame = (step: number) => engine.getStateAtMoveIndex(step);
    expect(engine.forfeitOnTime(1)).toBe(true);
    const game = engine.getGameState();
    const result = engine.getVictoryResult();
    if (!result) throw new Error('Expected a timeout');
    await expect(loadSandboxReview(game, frame)).rejects.toThrow();
    await expect(loadSandboxReview(game, frame, { ...result, reason: 'draw' })).rejects.toThrow();
    await expect(loadSandboxReview(game, frame, { ...result, winner: 1 })).rejects.toThrow();
    await expect(loadSandboxReview({ ...game, currentPlayer: 2 }, frame, result)).rejects.toThrow();
    await expect(
      loadSandboxReview(game, () => ({ ...game, currentPlayer: 2 }), result)
    ).rejects.toThrow();
    await expect(loadSandboxReview(game, () => null, result)).rejects.toThrow();
  });

  it.each(['winner', 'clock', 'snapshot', 'phase', 'computer'])(
    'rejects a conflicting %s after a placement followed by a timeout',
    async (conflict) => {
      const engine = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
        interactionHandler: { requestChoice: jest.fn() },
      });
      expect(await engine.tryPlaceRings({ x: 3, y: 3 }, 1)).toBe(true);
      expect(engine.forfeitOnTime(1)).toBe(true);
      const game = engine.getGameState();
      const result = engine.getVictoryResult();
      if (!result) throw new Error('Expected a timeout');
      const frame = (step: number) => {
        const state = engine.getStateAtMoveIndex(step);
        return state && step === 1 && conflict === 'snapshot'
          ? { ...state, currentPlayer: 2 }
          : state;
      };
      await expect(
        loadSandboxReview(
          {
            ...game,
            ...(conflict === 'clock' && { currentPlayer: 2 }),
            ...(conflict === 'phase' && { currentPhase: 'movement' as const }),
            ...(conflict === 'computer' && {
              players: game.players.map((p) => ({ ...p, type: 'ai' as const })),
            }),
          },
          frame,
          conflict === 'winner' ? { ...result, winner: 1 } : result
        )
      ).rejects.toThrow();
    }
  );

  it('shows a game for three in which two clocks ran out', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 3, playerKinds: ['human', 'human', 'human'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    expect(await engine.tryPlaceRings({ x: 3, y: 3 }, 1)).toBe(true);
    expect(engine.forfeitOnTime(1)).toBe(true);
    expect(await engine.tryPlaceRings({ x: 4, y: 4 }, 2)).toBe(true);
    expect(engine.forfeitOnTime(2)).toBe(true);
    const game = engine.getGameState();
    expect(game).toMatchObject({ gameStatus: 'completed', winner: 3 });
    const review = await loadSandboxReview(
      game,
      (step) => engine.getStateAtMoveIndex(step),
      engine.getVictoryResult()
    );
    expect(review.clockEnding).toBeUndefined();
    expect(review.moves.map((m) => m.type)).toEqual([
      'place_ring',
      'timeout',
      'place_ring',
      'timeout',
    ]);
    expect([0, 1, 2, 3, 4].map((step) => review.boardAt(step)?.stacks.size)).toEqual([
      0, 1, 0, 1, 0,
    ]);
  });

  describe.each(['square8', 'hex8'] as const)('real %s game', (boardType) => {
    let engine: ClientSandboxEngine;
    beforeAll(async () => {
      engine = new ClientSandboxEngine({
        config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
        interactionHandler: {
          requestChoice: async (c: any) =>
            ({
              choiceId: c.id,
              playerNumber: c.playerNumber,
              choiceType: c.type,
              selectedOption: c.options[0],
            }) as any,
        },
        traceMode: false,
      });
      for (let i = 0; i < 250; i++) {
        const state = engine.getGameState();
        if (state.gameStatus !== 'active') break;
        const moves = engine.getValidMoves(state.currentPlayer);
        expect(moves.length).toBeGreaterThan(0);
        await engine.applyCanonicalMove(moves[(i * 31 + 11) % moves.length]);
      }
      expect(engine.getGameState().gameStatus).toBe('completed');
    });

    function frameAt(step: number) {
      const frame = engine.getStateAtMoveIndex(step);
      if (!frame) throw new Error(`Missing fixture frame ${step}`);
      return frame;
    }

    it.each(['before', 'after', 'both'])(
      'rejects a different buried ring in a middle snapshot with %s stack evidence',
      async (available) => {
        const game = engine.getGameState();
        for (let step = 1; step < game.moveHistory.length; step++) {
          const frame = frameAt(step);
          for (const [key, stack] of frame.board.stacks) {
            // Leave the cap and the first ring below it intact.
            if (stack.rings.length < stack.capHeight + 2) continue;
            const rings = stack.rings.slice();
            const last = rings.length - 1;
            rings[last] = rings[last] === 1 ? 2 : 1;
            const stacks = new Map(frame.board.stacks);
            stacks.set(key, { ...stack, rings });
            const changed = { ...frame, board: { ...frame.board, stacks } };
            expect(summarizeBoard(changed.board)).toEqual(summarizeBoard(frame.board));

            const history = game.history.map((entry) => ({ ...entry }));
            if (available === 'before') delete history[step - 1].stateHashAfter;
            if (available === 'after') delete history[step].stateHashBefore;
            await expect(
              loadSandboxReview({ ...game, history }, (index) =>
                index === step ? changed : frameAt(index)
              )
            ).rejects.toThrow(/no complete set of snapshots/i);
            return;
          }
        }
        throw new Error('Expected a stack with a buried ring in this fixture');
      }
    );

    it.each(['before', 'after'])(
      'rejects a conflicting %s fingerprint even when the other one matches',
      async (side) => {
        const game = engine.getGameState();
        const history = game.history.map((entry) => ({ ...entry }));
        // The opening has no stack. The first placement adds one.
        const opening = history[0].stateHashBefore;
        if (!opening?.includes('#rings-v2:')) throw new Error('Missing opening ring order');
        if (side === 'before') history[1].stateHashBefore = opening;
        else history[0].stateHashAfter = opening;
        await expect(loadSandboxReview({ ...game, history }, frameAt)).rejects.toThrow(
          /no complete set of snapshots/i
        );
      }
    );

    it('checks the final snapshot winner before opening the review', async () => {
      const game = engine.getGameState();
      const result = engine.getVictoryResult();
      const last = game.moveHistory.length;
      const end = frameAt(last);
      if (!result || !game.winner) throw new Error('Expected a decisive ending');
      const other = game.winner === 1 ? 2 : 1;
      const read = (frame: typeof end) =>
        loadSandboxReview(game, (step) => (step === last ? frame : frameAt(step)), result);
      await expect(read(end)).resolves.toBeDefined();
      await expect(read({ ...end, winner: other })).rejects.toThrow(/winner/);
      await expect(read({ ...end, winner: undefined })).rejects.toThrow(/winner/);
      // The board can be captured before the host announces the result.
      await expect(
        read({ ...end, gameStatus: 'active', winner: undefined })
      ).resolves.toBeDefined();
    });

    it('rejects a different winner or a draw in the practice result', async () => {
      const game = engine.getGameState();
      const result = engine.getVictoryResult();
      if (!result || !game.winner) throw new Error('Expected a decisive ending');
      const winner = game.winner === 1 ? 2 : 1;
      await expect(loadSandboxReview(game, frameAt, { ...result, winner })).rejects.toThrow(
        /winner/
      );
      await expect(loadSandboxReview(game, frameAt, { ...result, reason: 'draw' })).rejects.toThrow(
        /winner/
      );
    });

    it('checks the complete practice score and accepts legacy unknown scores', async () => {
      const game = engine.getGameState();
      const result = engine.getVictoryResult();
      if (!result) throw new Error('Missing game result');
      const read = (finalScore: typeof result.finalScore) =>
        loadSandboxReview(game, frameAt, { ...result, finalScore });
      await expect(read(result.finalScore)).resolves.toBeDefined();
      const score = scorePosition(game);
      await expect(read(score)).resolves.toBeDefined();
      await expect(
        read({ ringsEliminated: {}, ringsRemaining: {}, territorySpaces: {} })
      ).resolves.toBeDefined();
      const wrong = scorePosition(game);
      wrong.ringsRemaining[1]++;
      await expect(read(wrong)).rejects.toThrow(/score/);
      const altered = scorePosition(game);
      altered.ringsEliminated[1]++;
      await expect(read(altered)).rejects.toThrow(/score/);
    });

    it('accepts a complete review with legacy fingerprints and board summaries', async () => {
      const game = engine.getGameState();
      const history = game.history.map((entry, step) => ({
        ...entry,
        stateHashBefore: legacyFingerprintGameState(frameAt(step)),
        stateHashAfter: legacyFingerprintGameState(frameAt(step + 1)),
      }));
      const review = await loadSandboxReview({ ...game, history }, frameAt);
      expect(review.boardAt(1)).toEqual(frameAt(1).board);
    });

    it.each(['missing middle', 'missing final', 'wrong game', 'wrong step', 'wrong final'])(
      'rejects a broken sandbox snapshot before showing the opening (%s)',
      async (defect) => {
        const game = engine.getGameState();
        const last = game.moveHistory.length;
        const read = (step: number) => engine.getStateAtMoveIndex(step);
        await expect(
          loadSandboxReview(game, (step) => {
            if (step === 1) {
              if (defect === 'missing middle') return null;
              if (defect === 'wrong step') return read(0);
            }
            if (step === last) {
              if (defect === 'wrong game') return { ...game, id: 'different' };
              if (defect === 'missing final') return null;
              if (defect === 'wrong final') return read(0);
            }
            return read(step);
          })
        ).rejects.toThrow(/no complete set of snapshots/i);
      }
    );

    describe('sandbox action agreement', () => {
      it.each([
        'player',
        'actor',
        'type',
        'destination',
        'origin',
        'count',
        'earlier summary',
        'missing action',
      ])('rejects contradictory %s before displaying a step', async (field) => {
        const game = engine.getGameState();
        const index = game.moveHistory.findIndex(
          (move) => move.type === (field === 'origin' ? 'move_stack' : 'place_ring')
        );
        expect(index).toBeGreaterThanOrEqual(0);
        expect(index + 1).toBeLessThan(game.history.length);
        const move = { ...game.moveHistory[index] };
        const entry = { ...game.history[index] };
        if (field === 'player') move.player = 3 - move.player;
        if (field === 'actor') entry.actor = 3 - entry.actor;
        if (field === 'type') move.type = 'skip_placement';
        if (field === 'destination') move.to = { ...move.to, x: move.to.x + 1 };
        if (field === 'origin' && move.from) move.from = { ...move.from, y: move.from.y + 1 };
        if (field === 'count') move.placementCount = (move.placementCount ?? 1) + 1;
        if (field === 'missing action') Reflect.deleteProperty(entry, 'action');
        if (field === 'earlier summary') {
          expect(game.history[index + 1].boardBeforeSummary).toBeDefined();
          entry.boardAfterSummary = { stacks: ['wrong'], markers: [], collapsedSpaces: [] };
        }
        const history = game.history.slice();
        const moveHistory = game.moveHistory.slice();
        history[index] = entry;
        moveHistory[index] = move;
        await expect(
          loadSandboxReview({ ...game, history, moveHistory }, (step) =>
            engine.getStateAtMoveIndex(step)
          )
        ).rejects.toThrow(/no complete set of snapshots|cannot replay move/i);
      });

      it('permits regenerated identifiers and timings and one available board summary', async () => {
        const game = engine.getGameState();
        const history = game.history.slice();
        const entry = { ...history[1] };
        delete entry.boardBeforeSummary;
        history[1] = entry;
        const moveHistory = game.moveHistory.map((move) => ({
          ...move,
          id: 'copy-' + move.id,
          thinkTime: move.thinkTime + 1,
        }));
        const review = await loadSandboxReview({ ...game, history, moveHistory }, (step) =>
          engine.getStateAtMoveIndex(step)
        );
        expect(review.moves).toEqual(moveHistory);
        expect(review.boardAt(1)).toEqual(engine.getStateAtMoveIndex(1)?.board);
      });
    });

    it('holds a stable sandbox snapshot timeline after the source changes', async () => {
      const game = engine.getGameState();
      const read = jest.fn((step: number) => engine.getStateAtMoveIndex(step));
      const review = await loadSandboxReview(game, read);
      read.mockReturnValue(null);
      expect(review.boardAt(1)).toEqual(engine.getStateAtMoveIndex(1)?.board);
      expect(review.boardAt(0.5)).toBeNull();
      expect(read).toHaveBeenCalledTimes(game.moveHistory.length + 1);
    });

    it('shows every recorded position', async () => {
      const game = engine.getGameState();
      const review = await loadSandboxReview(game, (step) => engine.getStateAtMoveIndex(step));
      const moves = game.moveHistory.map((m) => moveToMoveRecord(m));
      const fixture = games.find((g) => g.board === boardType && g.players === 2);
      if (!fixture || game.winner === undefined) throw new Error('Expected a completed fixture');
      const record = {
        ...toRecord(fixture),
        moves,
        totalMoves: moves.length,
        winner: game.winner,
      };
      const last = reconstructStateAtMoveWithOptions(record, moves.length, {
        onBeforeMove: (s, i) => {
          const board = review.boardAt(i);
          expect({ step: i, board: board && summarizeBoard(board) }).toEqual({
            step: i,
            board: summarizeBoard(s.board),
          });
        },
      });
      expect(summarizeBoard(review.boardAt(moves.length)!)).toEqual(summarizeBoard(last.board));
      expect(review.boardAt(-1)).toBeNull();
      expect(review.boardAt(moves.length + 1)).toBeNull();
    });
  });
});
