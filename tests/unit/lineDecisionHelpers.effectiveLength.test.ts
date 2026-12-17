import { createInitialGameState } from '../../src/shared/engine/initialState';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  enumerateProcessLineMoves,
  applyProcessLineDecision,
} from '../../src/shared/engine/lineDecisionHelpers';

/**
 * Square8 2-player lines are 4 long (RR-CANON-R120); the base board length is 3.
 * The legacy helpers (used by the hosted server and the sandbox) filtered by
 * the base length, so hosted players were offered a 3-marker "line" that the
 * rules engine ignored, and the helper's own apply collapsed it for free.
 */
describe('line helpers use the effective line length', () => {
  function position() {
    const players: any = [1, 2].map((i) => ({
      id: `p${i}`,
      username: `p${i}`,
      type: 'human',
      playerNumber: i,
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 5,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const s: any = createInitialGameState('g', 'square8', players, {
      initialTime: 600,
      increment: 0,
      type: 'rapid',
    } as any);
    const mk = (x: number, y: number) =>
      s.board.markers.set(`${x},${y}`, { player: 1, position: { x, y }, type: 'regular' });
    for (let x = 0; x < 4; x++) mk(x, 0);
    for (let x = 0; x < 3; x++) mk(x, 3);
    s.board.stacks.set('6,6', {
      position: { x: 6, y: 6 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    s.board.stacks.set('6,2', {
      position: { x: 6, y: 2 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
    s.currentPlayer = 1;
    s.currentPhase = 'line_processing';
    s.gameStatus = 'active';
    return s;
  }

  it('square8 2-player: only the 4-long line is offered, as by the orchestrator', () => {
    const s = position();
    const lens = (ms: any[]) => ms.map((m) => m.formedLines?.[0]?.length).sort();
    expect(lens(enumerateProcessLineMoves(s, 1, { detectionMode: 'detect_now' }))).toEqual([4]);
    expect(lens(getValidMoves(s).filter((m) => m.type === 'process_line'))).toEqual([4]);
  });

  it('applying a 3-marker row in square8 2-player changes nothing', () => {
    const s = position();
    const three = {
      id: 'x',
      type: 'process_line',
      player: 1,
      to: { x: 0, y: 3 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
      formedLines: [
        {
          positions: [0, 1, 2].map((x) => ({ x, y: 3 })),
          player: 1,
          length: 3,
          direction: { x: 1, y: 0 },
        },
      ],
    } as any;
    const out = applyProcessLineDecision(s, three);
    expect(out.nextState.board.collapsedSpaces.size).toBe(0);
  });
});
