import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { generateGoldenFixtures } from '../../../scripts/generate-golden-fixtures';
import { scorePosition } from '../../../src/shared/engine/finalScore';
import { CanonicalReplayEngine } from '../../../src/shared/replay/CanonicalReplayEngine';
import * as random from '../../../src/shared/utils/rng';
import {
  assertFinalStateMatchesOutcome,
  loadGoldenGames,
  replayAndAssertInvariants,
} from '../../golden/goldenReplayHelpers';

describe('golden fixture generation', () => {
  let root: string;
  let args: string[];
  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-gen-'));
    args = ['--output', root, '--limit', '1'];
    jest.spyOn(console, 'debug').mockImplementation(() => undefined);
    jest.spyOn(console, 'error').mockImplementation(() => undefined);
  });
  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(root, { recursive: true, force: true });
  });

  it.each([
    ['square8', 1, 'territory_control'],
    ['hex8', 1, 'ring_elimination'],
    ['hex8', 5, 'last_player_standing'],
  ] as const)('replays %s seed %i as %s with complete scores', async (board, seed, outcome) => {
    jest.spyOn(random, 'generateGameSeed').mockReturnValue(seed);
    expect(await generateGoldenFixtures([...args, '--boards', board])).toBe(0);
    const games = loadGoldenGames(root);
    expect(games).toHaveLength(1);
    const { record } = games[0];
    expect(record).toMatchObject({
      boardType: board,
      rngSeed: seed,
      isRated: false,
      outcome,
      metadata: {
        eligibleForTraining: false,
        tags: expect.arrayContaining(['golden', 'generated', 'fsm-canonical']),
      },
    });
    expect(record.moves.map((m) => m.moveNumber)).toEqual(record.moves.map((_, i) => i + 1));
    const types = record.moves.map((m) => m.type);
    expect(types).toEqual(expect.arrayContaining(['no_line_action', 'no_territory_action']));
    if (board === 'hex8') expect(types).toContain('forced_elimination');
    const replay = replayAndAssertInvariants(record);
    expect(replay.invariantViolations).toEqual([]);
    const end = replay.finalState;
    if (!end) throw new Error(replay.error);
    expect(assertFinalStateMatchesOutcome(end, record)).toEqual([]);
    expect(end.gameStatus).toBe('completed');
    expect(end.winner).toBe(record.winner);
    expect(record.finalScore).toEqual(scorePosition(end));
    expect(Object.values(record.finalScore.ringsRemaining).some((n) => n > 0)).toBe(true);
  });
  it('rejects a capped game even with more than ten moves', async () => {
    jest.spyOn(random, 'generateGameSeed').mockReturnValue(1);
    const apply = jest.spyOn(CanonicalReplayEngine.prototype, 'applyMove');
    expect(await generateGoldenFixtures([...args, '--max-turns', '4'])).toBe(1);
    expect(apply.mock.calls.length).toBeGreaterThan(10);
    expect(fs.readdirSync(root)).toEqual([]);
  });
  it('reports a failed game and still verifies the next one', async () => {
    jest.spyOn(random, 'generateGameSeed').mockReturnValue(1);
    jest
      .spyOn(CanonicalReplayEngine.prototype, 'applyMove')
      .mockRejectedValueOnce(new Error('Synthetic stop'));
    expect(await generateGoldenFixtures([...args, '--boards', 'square8,hex8'])).toBe(1);
    expect(loadGoldenGames(root).map(({ record }) => record.boardType)).toEqual(['hex8']);
  });
  it.each([
    ['--boards', 'square8,missing'],
    ['--limit', '0'],
    ['--max-turns', '2oops'],
  ])('checks %s before writing', async (flag, value) => {
    await expect(generateGoldenFixtures([...args, flag, value])).rejects.toThrow();
    expect(fs.readdirSync(root)).toEqual([]);
  });
});
