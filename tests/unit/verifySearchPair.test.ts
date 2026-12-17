import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { verifyPair as verifyCurrent } from '../../scripts/verify-search-pair';

function verifyPair(
  openings: Parameters<typeof verifyCurrent>[0],
  pair: Parameters<typeof verifyCurrent>[1]
) {
  return verifyCurrent(openings, pair, { format: 'legacy-v1' });
}
it('requires ordered hashes for new pairs even when given an old result', async () => {
  const { openings, pair } = files('square8-96');
  await expect(verifyCurrent(openings, pair)).rejects.toThrow('state');
});

function files(name: string) {
  const read = (kind: string) =>
    JSON.parse(
      readFileSync(
        resolve(
          __dirname,
          '../fixtures/search-qualification/pairs',
          name + '-' + kind + '.json'
        ),
        'utf8'
      )
    );
  return { openings: read('opening'), pair: read('pair') };
}

describe('TypeScript verification of local search continuations', () => {
  it.each([
    ['hex8-156', 156, 11, 2],
    ['square8-96', 96, 8, 1],
  ] as const)(
    'replays both seats in %s and checks each continuation hash',
    async (name, start, steps, winner) => {
      const { openings, pair } = files(name);
      const report = await verifyPair(openings, pair);
      expect(report.promotion).toBe(false);
      expect(report.openingLength).toBe(start);
      expect(report.legs.map((leg) => leg.play)).toEqual([null, null]);
      expect(report.legs.map((l) => l.winner)).toEqual([winner, winner]);
      expect(report.legs.map((l) => l.statesCompared)).toEqual([steps, steps]);
      expect(report.legs.map((l) => l.outcome).sort()).toEqual(['candidate', 'incumbent']);
    }
  );
  it('replays both legs after the clock repair even when the pair is ineligible', async () => {
    const { openings, pair } = files('square8-79-v3');
    const report = await verifyPair(openings, pair);
    expect(report.legs.map((leg) => leg.statesCompared)).toEqual([12, 18]);
    expect(report.legs.map((leg) => leg.winner)).toEqual([2, 2]);
  });

  it.each([
    ['hex8-empty', [140, 148], [1, 2], 'candidate'],
    ['square8-empty', [90, 88], [2, 1], 'incumbent'],
  ] as const)(
    'replays complete games from the initial position in %s',
    async (name, counts, winners, arm) => {
      const { openings, pair } = files(name);
      const report = await verifyPair(openings, pair);
      expect(report.openingLength).toBe(0);
      expect(report.legs.map((leg) => leg.statesCompared)).toEqual(counts);
      expect(report.legs.map((leg) => leg.winner)).toEqual(winners);
      expect(report.legs.map((leg) => leg.reason)).toEqual([
        'ring_elimination',
        'ring_elimination',
      ]);
      expect(report.legs.map((leg) => leg.outcome)).toEqual([arm, arm]);
      const stats = report.legs.map((leg) => leg.play);
      expect(stats.map((play) => [play?.turns, play?.decisions, play?.noActions])).toEqual(
        name === 'hex8-empty'
          ? [
              [29, 73, 58],
              [34, 70, 76],
            ]
          : [
              [20, 45, 40],
              [21, 42, 45],
            ]
      );
      for (const leg of report.legs) {
        const play = leg.play;
        if (!play) throw new Error('expected full game metrics');
        expect(play.decisions + play.forced).toBe(leg.actions);
        expect(play.noActions).toBeLessThanOrEqual(play.forced);
        expect(play.candidate.decisions + play.incumbent.decisions).toBe(play.decisions);
        expect(play.candidate.turns + play.incumbent.turns).toBe(play.turns);
        expect(Object.values(play.byPhase).reduce((a, b) => a + b, 0)).toBe(play.decisions);
        expect(play.maxChoicesInTurn).toBeGreaterThan(2);
        expect(play.maxOptions).toBeGreaterThanOrEqual(180);
        expect(play.medianOptions).toBeGreaterThan(1);
      }
    }
  );

  it('retains the timeout instead of treating it as a result', async () => {
    const { openings, pair } = files('square8-79');
    await expect(verifyPair(openings, pair)).rejects.toThrow('failed leg');
  });
  it('rejects incorrect actors and prefixes before the first scored position', async () => {
    const { openings, pair } = files('hex8-156');
    openings[0].moves[0].player = 2;
    await expect(verifyPair(openings, pair)).rejects.toThrow('actor');
  });
  it('rejects a damaged intermediate hash even with the right final result', async () => {
    const { openings, pair } = files('square8-96');
    pair.legs[0].steps[2].hash = 'incorrect';
    await expect(verifyPair(openings, pair)).rejects.toThrow('state');
  });
  it('rejects a false seat-to-opponent mapping', async () => {
    const { openings, pair } = files('square8-96');
    pair.legs[0].steps[0].arm = 'incumbent';
    await expect(verifyPair(openings, pair)).rejects.toThrow('opponent');
  });
});

it('refuses mismatched rules or damaged prefix fingerprints on private continuations', async () => {
  const { openings, pair } = files('square8-96');
  pair.plan.turn_protocol = 'explicit-v2';
  await expect(verifyPair(openings, pair)).rejects.toThrow('turn protocol');
  pair.plan.format = 4;
  await expect(verifyPair(openings, pair)).rejects.toThrow('fingerprint');
  openings[0].fingerprints = openings[0].moves.map(() => 'wrong');
  await expect(verifyPair(openings, pair)).rejects.toThrow('action 1 fingerprint');
  pair.plan.turn_protocol = 'unknown';
  await expect(verifyPair(openings, pair)).rejects.toThrow('turn protocol');
});
