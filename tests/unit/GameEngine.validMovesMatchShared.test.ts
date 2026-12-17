import type { GameState, Move, Player, TimeControl } from '../../src/shared/types/game';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { BOARD_CONFIGS } from '../../src/shared/types/game';
import { GameEngine } from '../../src/server/game/GameEngine';
import { PlayerInteractionManager } from '../../src/server/game/PlayerInteractionManager';

const tc: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
function key(m: Move): string {
  const p = (q: any) => (q ? `${q.x},${q.y}${q.z != null ? ',' + q.z : ''}` : '');
  return [m.type, p(m.from), p(m.to), p((m as any).captureTarget)].join('|');
}
function players(n: number, board: 'square8' | 'hex8'): Player[] {
  return Array.from({ length: n }, (_, i) => ({
    id: `p${i + 1}`,
    username: `P${i + 1}`,
    type: 'human',
    playerNumber: i + 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: BOARD_CONFIGS[board].ringsPerPlayer,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];
}
let seed = 12345;
const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;

/**
 * Hosted games show players GameEngine.getValidMoves and check AI moves
 * against it, while moves are validated and applied by the shared
 * orchestrator. The two lists must agree. They did not: the capture phase had
 * no skip_capture and listed captures by stacks that had not just moved;
 * recovery slides were missing; and after a placement the snapshot dropped
 * the must-move-this-stack constraint.
 */
describe('server valid moves vs shared orchestrator', () => {
  jest.setTimeout(180000);
  for (const [board, n] of [
    ['square8', 2],
    ['hex8', 2],
    ['square8', 3],
  ] as const) {
    it(`${board} ${n}p`, async () => {
      const diffs: Record<string, { count: number; ex: string }> = {};
      let states = 0;
      for (let g = 0; g < 4; g++) {
        const engine = new GameEngine(
          `d-${board}-${g}`,
          board,
          players(n, board),
          tc,
          false,
          new PlayerInteractionManager({
            requestChoice: async (c: any) =>
              ({
                choiceId: c.id,
                playerNumber: c.playerNumber,
                choiceType: c.type,
                selectedOption: c.options[0],
              }) as any,
          })
        );
        engine.startGame();
        for (let step = 0; step < 400; step++) {
          const st = engine.getGameState() as GameState;
          if (st.gameStatus !== 'active') break;
          const srv = engine.getValidMoves(st.currentPlayer);
          const orc = getValidMoves(st);
          states++;
          const ids = srv.map((m) => m.id);
          if (ids.some((i) => !i) || new Set(ids).size !== ids.length) {
            const tg = 'bad ids in ' + st.currentPhase;
            diffs[tg] = diffs[tg] || { count: 0, ex: JSON.stringify(ids).slice(0, 200) };
            diffs[tg].count++;
          }
          const a = new Set(srv.map(key)),
            b = new Set(orc.map(key));
          const onlySrv = [...a].filter((k) => !b.has(k)),
            onlyOrc = [...b].filter((k) => !a.has(k));
          if (onlySrv.length || onlyOrc.length) {
            const tag = `${st.currentPhase}: server-only[${[...new Set(onlySrv.map((k) => k.split('|')[0]))]}] shared-only[${[...new Set(onlyOrc.map((k) => k.split('|')[0]))]}]`;
            diffs[tag] = diffs[tag] || {
              count: 0,
              ex: `${board}-${g} step ${step} srv=${srv.length} orc=${orc.length}`,
            };
            diffs[tag].count++;
            if (diffs[tag].count === 1)
              diffs[tag].ex +=
                ` stateKey=${(st as any).mustMoveFromStackKey} engineKey=${(engine as any).mustMoveFromStackKey} last=${JSON.stringify(st.moveHistory.slice(-2).map((m) => [m.type, m.to]))}`;
          }
          if (!srv.length) {
            diffs['stop: no server moves in ' + st.currentPhase] = {
              count: 1,
              ex: `step ${step} orc=${orc.length}`,
            };
            break;
          }
          const m = srv[Math.floor(rnd() * srv.length)];
          const { id: _i, timestamp: _t, moveNumber: _n, ...rest } = m as any;
          const r = await engine.makeMove(rest);
          if (!r.success) {
            diffs['makeMove failed ' + m.type] = { count: 1, ex: String(r.error) };
            break;
          }
        }
      }
      expect(states).toBeGreaterThan(100);
      expect(diffs).toEqual({});
    });
  }
});
