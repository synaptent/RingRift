import vectors from '../fixtures/r172-completed-rounds.json';
import { completedRoundWinner } from '../../src/shared/engine/completedTurns';
import type { TurnEvidence } from '../../src/shared/types/game';

it.each(vectors)('$name', ({ turns, winner }) => {
  expect(completedRoundWinner(turns as TurnEvidence[], 3) ?? null).toBe(winner);
});

for (const n of [2, 3, 4]) {
  for (let start = 1; start <= n; start++) {
    for (let winner = 1; winner <= n; winner++) {
      it('checks ' + n + ' seats starting on ' + start + ' for seat ' + winner, () => {
        const all = (1 << n) - 1,
          able = 1 << (winner - 1);
        const rows = Array.from({ length: 3 * n }, (_, i): TurnEvidence => {
          const seat = 1 + ((start + i - 1) % n);
          return [seat, all, able, Number(seat === winner), all, able];
        });
        expect(completedRoundWinner(rows.slice(0, 2 * n), 2)).toBe(winner);
        expect(completedRoundWinner(rows.slice(0, -1), 3)).toBeUndefined();
        expect(completedRoundWinner(rows, 3)).toBe(winner);
      });
    }
  }
}
