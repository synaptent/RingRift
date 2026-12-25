/**
 * RR-CANON-R170: a player who reaches the ring threshold mid-turn wins after
 * completing the turn, not during it. The landing of a move_stack can spend a
 * ring on a marker and leave an optional capture open (R093). processTurn once
 * judged that position without the move being processed, saw no capture from
 * the landing, and ended the game before the capture, line and territory steps.
 */
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { BoardType, GameState, Move } from '../../src/shared/types/game';
import { optionalCaptureGame as game } from '../utils/differentialRecords';

const LANDING = 123;

const toMove = (row: Record<string, unknown>, moveNumber: number) =>
  ({
    to: { x: 0, y: 0 },
    ...row,
    id: String(moveNumber),
    moveNumber,
    timestamp: new Date(0),
    thinkTime: 0,
  }) as Move;

async function replayTo(count: number) {
  const engine = new CanonicalReplayEngine({
    strictReplay: true,
    gameId: 'optional-capture-at-threshold',
    boardType: game.board as BoardType,
    numPlayers: game.players,
  });
  for (const [i, row] of game.moves.slice(0, count).entries()) {
    const result = await engine.applyMove(toMove(row, i + 1));
    expect(result.error).toBeUndefined();
  }
  return engine;
}

const view = (state: GameState) => ({
  gameStatus: state.gameStatus,
  currentPhase: state.currentPhase,
  currentPlayer: state.currentPlayer,
  winner: state.winner,
});

describe('ring threshold reached with an optional capture open', () => {
  it('keeps the turn open and offers the capture', async () => {
    const engine = await replayTo(LANDING - 1);
    const before = engine.getState() as GameState;
    expect(before.players[0].eliminatedRings).toBe(before.victoryThreshold - 1);

    await engine.applyMove(toMove(game.moves[LANDING - 1], LANDING));
    const state = engine.getState() as GameState;
    expect(state.players[0].eliminatedRings).toBe(state.victoryThreshold);
    expect(view(state)).toEqual({
      gameStatus: 'active',
      currentPhase: 'capture',
      currentPlayer: 1,
      winner: undefined,
    });
    expect(new Set(getValidMoves(state).map((m) => m.type))).toEqual(
      new Set(['overtaking_capture', 'skip_capture'])
    );
  });

  it.each(['overtaking_capture', 'skip_capture'])(
    'declares the same winner once the turn is complete after %s',
    async (choice) => {
      const engine = await replayTo(LANDING);
      const played = [choice];
      while (engine.getState().gameStatus === 'active') {
        const state = engine.getState() as GameState;
        const legal = getValidMoves(state);
        const move =
          played.length === 1 && state.currentPhase === 'capture'
            ? legal.find((m) => m.type === choice)!
            : (legal.find((m) => m.type.startsWith('skip_')) ??
              toMove(
                {
                  type:
                    state.currentPhase === 'line_processing'
                      ? 'no_line_action'
                      : 'no_territory_action',
                  player: 1,
                },
                state.moveHistory.length + 1
              ));
        if (state.currentPhase !== 'capture') played.push(state.currentPhase);
        expect(played.length).toBeLessThanOrEqual(3);
        expect((await engine.applyMove(move)).error).toBeUndefined();
      }
      expect(played).toEqual([choice, 'line_processing', 'territory_processing']);
      expect(view(engine.getState() as GameState)).toEqual({
        gameStatus: 'completed',
        currentPhase: 'game_over',
        currentPlayer: 1,
        winner: 1,
      });
      expect(engine.getVictoryResult()).toMatchObject({ winner: 1, reason: 'ring_elimination' });
    }
  );
});
