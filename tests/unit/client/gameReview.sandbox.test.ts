import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import { summarizeBoard } from '../../../src/shared/engine/core';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import { moveToMoveRecord } from '../../../src/shared/types/gameRecord';
import { games, toRecord } from '../../utils/differentialRecords';

describe('completed sandbox review', () => {
  it.each(['square8', 'hex8'] as const)(
    'shows every recorded position from a real %s game',
    async (boardType) => {
      const engine = new ClientSandboxEngine({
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
      const game = engine.getGameState();
      expect(game.gameStatus).toBe('completed');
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
    }
  );
});
