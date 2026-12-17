/**
 * Hosted games end by last player standing (RR-CANON-R172).
 *
 * Live moves go through the orchestrator, which did not track rounds, so a
 * hosted game never ended this way (only the sandbox and Python applied
 * it). Here P2 still has material (a ring buried under P1's stack) but no
 * real action; after the required rounds P1 must win by LPS.
 */

import type { GameState, Player, Position, TimeControl } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { createOrchestratorBackendEngine } from '../helpers/orchestratorTestUtils';

const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

function players(): Player[] {
  return [1, 2].map((n) => ({
    id: `p${n}`,
    username: `Player${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 0,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];
}

function setStack(state: GameState, pos: Position, rings: number[]): void {
  let cap = 1;
  while (cap < rings.length && rings[cap] === rings[0]) cap++;
  state.board.stacks.set(positionToString(pos), {
    position: pos,
    rings,
    stackHeight: rings.length,
    capHeight: cap,
    controllingPlayer: rings[0],
  } as never);
}

describe('GameEngine hosted last-player-standing', () => {
  it('ends the game for the only player with real actions after the required rounds', async () => {
    const engine = createOrchestratorBackendEngine('lps-hosted', 'square8', players(), timeControl);
    const engineAny = engine as unknown as { gameState: GameState };
    const state = engineAny.gameState;
    // Four 1-high P2 stacks in the corners (and one on an edge), each boxed in by 8-high P1
    // stacks (too tall to move on an 8x8 board, too tall for P2 to
    // capture). P2 has no real action and forced-eliminates one stack per
    // turn; P1's single free stack keeps moving.
    const corners: Array<[number, number, number, number]> = [
      [0, 0, 1, 1],
      [7, 0, -1, 1],
      [0, 7, 1, -1],
      [7, 7, -1, -1],
    ];
    for (const [x, y, dx, dy] of corners) {
      setStack(state, { x, y }, [2]);
      for (const [bx, by] of [
        [x + dx, y],
        [x, y + dy],
        [x + dx, y + dy],
      ]) {
        setStack(state, { x: bx, y: by }, [1, 1, 1, 1, 1, 1, 1, 1]);
      }
    }
    // A fifth boxed P2 stack on the bottom edge: rounds are counted from
    // P2's first turn, so P2 must survive four forced eliminations.
    setStack(state, { x: 3, y: 0 }, [2]);
    for (const [bx, by] of [
      [2, 0],
      [4, 0],
      [2, 1],
      [3, 1],
      [4, 1],
    ]) {
      setStack(state, { x: bx, y: by }, [1, 1, 1, 1, 1, 1, 1, 1]);
    }
    setStack(state, { x: 3, y: 4 }, [1]);
    state.totalRingsInPlay = 5 + 17 * 8 + 1;
    state.victoryThreshold = 100;
    expect(state.gameStatus).toBe('active');
    expect(state.currentPlayer).toBe(1);
    // Pin "who has a real action" so the scenario cannot drift (P1's lone
    // stack can lose its ring by landing on a marker); the rounds, the
    // turn-start hook and the result are the engine's own.
    jest
      .spyOn(
        engine as unknown as { hasAnyRealActionForPlayer: (pn: number) => boolean },
        'hasAnyRealActionForPlayer'
      )
      .mockImplementation((pn: number) => pn === 1);

    let result: { reason?: string; winner?: number } | undefined;
    for (let i = 0; i < 60 && !result; i++) {
      const s = engine.getGameState();
      if (s.gameStatus !== 'active') break;
      const moves = engine.getValidMoves(s.currentPlayer);
      expect(moves.length).toBeGreaterThan(0);
      // P1 keeps its free stack near the centre so it always has a move.
      // (Landing on a marker costs the stack's top ring, so avoid it.)
      const markers = s.board.markers;
      const centre = (mv: (typeof moves)[number]) =>
        !mv.to
          ? 99
          : (markers.has(positionToString(mv.to)) ? 50 : 0) +
            Math.abs(mv.to.x - 3.5) +
            Math.abs(mv.to.y - 3.5);
      const m = [...moves].sort((a, b) => centre(a) - centre(b))[0];
      const { id: _id, timestamp: _ts, moveNumber: _mn, ...rest } = m;
      void _id;
      void _ts;
      void _mn;
      const res = await engine.makeMove(rest);
      expect(res.success).toBe(true);
      result = res.gameResult as typeof result;
    }

    expect(result).toBeDefined();
    expect(result?.winner).toBe(1);
    expect(result?.reason).toBe('last_player_standing');
    const p2Stacks = [...engine.getGameState().board.stacks.values()].filter(
      (s) => s.controllingPlayer === 2
    ).length;
    expect(p2Stacks).toBeGreaterThan(0);
  });
});
