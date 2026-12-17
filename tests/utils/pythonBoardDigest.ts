import type { GameState } from '../../src/shared/types/game';
import * as crypto from 'crypto';
const byKey = <T>(entries: Array<[string, T]>) =>
  entries.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

/** Same digest as the Python generator and PythonDifferentialReplay.test.ts. */
export function digest(state: GameState): string {
  const body = {
    stacks: byKey(
      [...state.board.stacks.entries()].map(
        ([k, v]) => [k, [...v.rings].reverse()] as [string, number[]]
      )
    ),
    markers: byKey(
      [...state.board.markers.entries()].map(([k, v]) => [k, v.player] as [string, number])
    ),
    collapsed: byKey([...state.board.collapsedSpaces.entries()] as Array<[string, number]>),
    players: state.players.map((p) => [p.ringsInHand, p.eliminatedRings]),
  };
  return crypto.createHash('sha1').update(JSON.stringify(body)).digest('hex').slice(0, 16);
}
