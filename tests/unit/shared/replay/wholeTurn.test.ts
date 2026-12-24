import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { GameEngine } from '../../../../src/server/game/GameEngine';
import { hashGameState } from '../../../../src/shared/engine/core';
import { rankingForResult } from '../../../../src/shared/engine/finalRanking';
import { CanonicalReplayEngine } from '../../../../src/shared/replay/CanonicalReplayEngine';
import type { BoardType, Move } from '../../../../src/shared/types/game';

// Random Python prefixes up to "cut", followed by legal server decisions.
// Seed 3029 already has the two required bookkeeping steps in the Python log.
const turns: Array<{
  board: BoardType;
  players: number;
  seed: number;
  cut: number;
  winner: number;
  reason: string;
  moves: Move[];
}> = JSON.parse(
  readFileSync(resolve(__dirname, '../../../fixtures/py-differential/whole-turn.json'), 'utf8')
);

describe('last material still owes the rest of the turn', () => {
  it.each(turns)(
    'replays $board $players players seed $seed to the exact same terminal step',
    async (game) => {
      const gameId = 'turn-' + game.seed;
      const reader = new CanonicalReplayEngine({
        gameId,
        boardType: game.board,
        numPlayers: game.players,
        strictReplay: true,
      });
      const initial = reader.getState();
      const host = new GameEngine(
        gameId,
        game.board,
        initial.players,
        initial.timeControl,
        false,
        undefined,
        game.seed
      );
      const moves = game.moves.map((m, i) => ({
        ...m,
        id: String(i + 1),
        timestamp: new Date(0),
        thinkTime: 0,
        to: m.to ?? { x: 0, y: 0 },
      }));
      // Seat 4 is the last with rings after seed 4034, and still needs three rounds (R172).
      const goesOn = game.seed === 4034;
      const target = { winner: game.winner, reason: game.reason };
      const terminal = goesOn
        ? { currentPlayer: 4, currentPhase: 'ring_placement', gameStatus: 'active' }
        : {
            winner: game.winner,
            currentPlayer: game.winner,
            currentPhase: 'game_over',
            gameStatus: 'completed',
          };
      const result = await host.recoverMoves(moves);
      if (goesOn) expect(result).toBeUndefined();
      else expect(result).toMatchObject(target);
      expect(host.getGameState()).toMatchObject(terminal);
      for (const move of moves) {
        const step = await reader.applyMove(move);
        expect(step.error).toBeUndefined();
        expect({ number: move.moveNumber, done: step.isGameOver }).toEqual({
          number: move.moveNumber,
          done: !goesOn && move.moveNumber === moves.length,
        });
        if (move.moveNumber === game.cut) {
          expect(step.state.currentPhase).toBe(
            move.type === 'place_ring' ? 'movement' : 'line_processing'
          );
          expect(step.state.winner).toBeUndefined();
        }
        if (move.moveNumber < moves.length) expect(step.victoryResult).toBeUndefined();
      }
      expect(reader.getState()).toMatchObject(terminal);
      if (result) {
        // The host saves the places with the result. The replay works them out when shown.
        const { finalRanking, ...played } = result;
        expect(reader.getVictoryResult()).toEqual(played);
        expect(rankingForResult(reader.getState(), played)).toEqual(finalRanking);
      } else expect(reader.getVictoryResult() ?? undefined).toBeUndefined();
      expect(hashGameState(reader.getState())).toBe(hashGameState(host.getGameState()));
    }
  );
});
