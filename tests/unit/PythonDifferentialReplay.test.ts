/**
 * TS/Python differential replay.
 *
 * tests/fixtures/py-differential/games.json holds random games played by the
 * Python engine (ai-service/scripts/generate_py_differential_fixture.py): each
 * move and, after it, the player to move, phase, status, winner and a digest
 * of the board and player counts. The TS engine replays the moves and must
 * reach the same summary after every move. The single archived dead placement is replayed in
 * compatibility mode only. Strict tests also pin its first illegal action.
 * optionalCaptureGame is a recorded self-play game, not a random one.
 */
import * as crypto from 'crypto';
import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { games, deadPlacementGame, optionalCaptureGame } from '../utils/differentialRecords';
import { isLastPlayerWithRings } from '../../src/shared/engine/turnStartLps';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';

const byKey = <T>(entries: Array<[string, T]>) =>
  entries.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

/** Same digest as the Python generator (rings listed top-first there). */
function digest(state: any): string {
  const body = {
    stacks: byKey(
      [...state.board.stacks.entries()].map(([k, v]: [string, any]) => [k, [...v.rings].reverse()])
    ),
    markers: byKey(
      [...state.board.markers.entries()].map(([k, v]: [string, any]) => [k, v.player])
    ),
    collapsed: byKey([...state.board.collapsedSpaces.entries()] as Array<[string, number]>),
    players: state.players.map((p: any) => [p.ringsInHand, p.eliminatedRings]),
  };
  return crypto.createHash('sha1').update(JSON.stringify(body)).digest('hex').slice(0, 16);
}

describe('TS replays Python games move for move', () => {
  it.each(
    [...games, optionalCaptureGame, deadPlacementGame].map(
      (g) =>
        [
          `${g === deadPlacementGame ? 'legacy compatibility' : 'strict'} ${g.board} ${g.players}p seed ${g.seed}`,
          g,
        ] as const
    )
  )(
    '%s',
    async (_name, game) => {
      const engine = new CanonicalReplayEngine({
        strictReplay: game !== deadPlacementGame,
        gameId: `py-${game.seed}`,
        boardType: game.board as any,
        numPlayers: game.players,
      });
      for (let i = 0; i < game.moves.length; i++) {
        const move: any = {
          ...game.moves[i],
          id: String(i + 1),
          timestamp: new Date(0),
          thinkTime: 0,
        };
        if (!move.to) move.to = { x: 0, y: 0 };
        // Explicit forced bookkeeping steps have no interactive candidate.
        if (game.board === 'square8' || game.board === 'hex8') {
          const legal = getValidMoves(engine.getState());
          if (!legal.length && ['no_line_action', 'no_territory_action'].includes(move.type)) {
            expect(move.type).toBe(
              engine.getState().currentPhase === 'line_processing'
                ? 'no_line_action'
                : 'no_territory_action'
            );
          } else {
            const key = moveMatchKey(move);
            expect({
              step: i + 1,
              matches: legal.filter((m) => moveMatchKey(m) === key).length,
            }).toEqual({ step: i + 1, matches: 1 });
          }
        }
        const result: any = await engine.applyMove(move);
        expect({ i, ok: result.success, error: result.error }).toEqual({
          i,
          ok: true,
          error: undefined,
        });

        const s: any = engine.getState();
        const [cp, phase, status, winner, boardDigest] = game.states[i];
        const credited = s.players.reduce(
          (sum: number, p: { eliminatedRings: number }) => sum + p.eliminatedRings,
          0
        );
        expect({ move: i + 1, total: s.totalRingsEliminated }).toEqual({
          move: i + 1,
          total: credited,
        });
        const ts = [s.currentPlayer, s.currentPhase, s.gameStatus, s.winner ?? null, digest(s)];
        // These recordings are older than the three rounds that the last player
        // with rings needs (RR-CANON-R172). The game now goes on from there.
        if (status === 'completed' && isLastPlayerWithRings(s, winner)) {
          expect(ts).toEqual([winner, 'ring_placement', 'active', null, boardDigest]);
          continue;
        }
        expect({ i, state: ts }).toEqual({ i, state: [cp, phase, status, winner, boardDigest] });
      }
    },
    120_000
  );
});
