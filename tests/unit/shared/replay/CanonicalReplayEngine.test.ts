import { serializeGameState } from '../../../../src/shared/engine/contracts/serialization';
import { getValidMoves } from '../../../../src/shared/engine/orchestration/turnOrchestrator';
import { CanonicalReplayEngine } from '../../../../src/shared/replay';
import type { Move } from '../../../../src/shared/types/game';

describe('CanonicalReplayEngine', () => {
  it('applies a no_placement_action in ring_placement and advances turn', async () => {
    const engine = new CanonicalReplayEngine({
      gameId: 'test-game',
      boardType: 'square8',
      numPlayers: 2,
    });

    const move: Move = {
      id: 'm1',
      type: 'no_placement_action',
      player: 1,
      to: { x: 0, y: 0, z: null },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };

    const result = await engine.applyMove(move);

    expect(result.success).toBe(true);
    expect(result.state.currentPlayer).toBe(1);
    expect(result.state.currentPhase).toBe('movement');
    // CanonicalReplayEngine uses 'active' for parity with Python's selfplay state
    expect(result.state.gameStatus).toBe('active');
  });

  it.each(['finished', 'completed', 'abandoned'] as const)(
    'rejects actions against a %s recording even with a stale placement phase',
    async (gameStatus) => {
      const options = { gameId: 'terminal', boardType: 'square8', numPlayers: 2 } as const;
      const initial = new CanonicalReplayEngine(options).getState();
      const placement = getValidMoves(initial).find((move) => move.type === 'place_ring');
      if (!placement) throw new Error('Expected an opening placement');
      const saved = serializeGameState({ ...initial, gameStatus });

      for (const strictReplay of [false, true]) {
        const engine = new CanonicalReplayEngine({ ...options, initialState: saved, strictReplay });
        const before = engine.getStateHash();
        const result = await engine.applyMove(placement);
        expect(result).toMatchObject({
          success: false,
          isGameOver: true,
          stateHash: before,
          error: 'Cannot replay another action after game over',
        });
        expect(engine.getState().gameStatus).toBe(gameStatus);
        expect(engine.getMoveCount()).toBe(0);
        expect(engine.getState().moveHistory).toHaveLength(0);
      }
    }
  );

  it.each(['completed', 'finished'] as const)('scores buried rings (%s)', (gameStatus) => {
    const base = new CanonicalReplayEngine({
      gameId: 'buried-score-game',
      boardType: 'square8',
      numPlayers: 2,
    }).getState();

    // Completed state where player 1 won by elimination, with a mixed stack [1, 2, 2]
    // (player 1 controls cap, player 2 owns 2 buried rings)
    const stacks = new Map(base.board.stacks);
    stacks.set('3,3', {
      position: { x: 3, y: 3 },
      rings: [1, 2, 2],
      stackHeight: 3,
      capHeight: 1,
      controllingPlayer: 1,
    });
    const terminalState = {
      ...base,
      gameStatus,
      currentPhase: 'game_over' as const,
      winner: 1,
      board: {
        ...base.board,
        stacks,
      },
      players: base.players.map((p) =>
        p.playerNumber === 1
          ? { ...p, ringsInHand: 4, eliminatedRings: 18 }
          : { ...p, ringsInHand: 2, eliminatedRings: 5 }
      ),
    };

    const replay = new CanonicalReplayEngine({
      gameId: 'buried-score-game',
      boardType: 'square8',
      numPlayers: 2,
      initialState: terminalState,
    });

    const result = replay.getVictoryResult();
    expect(result).not.toBeNull();
    expect(result?.winner).toBe(1);
    // Player 1: 4 in hand + 1 ring in stack = 5 (NOT 4 + 3 = 7)
    // Player 2: 2 in hand + 2 buried rings in stack = 4 (NOT 2 + 0 = 2)
    expect(result?.finalScore.ringsRemaining[1]).toBe(5);
    expect(result?.finalScore.ringsRemaining[2]).toBe(4);
  });
});
