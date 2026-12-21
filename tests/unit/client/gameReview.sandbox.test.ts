import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import { summarizeBoard } from '../../../src/shared/engine/core';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import { moveToMoveRecord } from '../../../src/shared/types/gameRecord';
import { games, toRecord } from '../../utils/differentialRecords';

describe('completed sandbox review', () => {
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
      const record = {
        ...toRecord(games.find((g) => g.board === boardType && g.players === 2)!),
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
