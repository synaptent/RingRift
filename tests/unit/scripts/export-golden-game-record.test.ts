import fs from 'fs';
import os from 'os';
import path from 'path';

import { exportGoldenGameRecord } from '../../../scripts/export-golden-game-record';
import { SelfPlayGameService } from '../../../src/server/services/SelfPlayGameService';
import type { SerializedGameState } from '../../../src/shared/engine/contracts/serialization';
import { reconstructStateAtMove } from '../../../src/shared/engine/replayHelpers';
import { jsonlLineToGameRecord } from '../../../src/shared/types/gameRecord';
import { selfPlayFixture } from '../../utils/selfPlayDetail';

describe('single golden game export', () => {
  let root: string;

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-golden-'));
    jest.spyOn(console, 'log').mockImplementation(() => undefined);
  });

  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(root, { recursive: true, force: true });
  });

  it.each([
    [2, 'ring_elimination', 'json'],
    [3, 'last_player_standing', 'jsonl'],
    [4, 'territory_control', 'json'],
  ] as const)('preserves a %i-player %s result in %s', (count, outcome, ext) => {
    const { detail, final } = selfPlayFixture(count);
    const start = detail.initialState as SerializedGameState;
    start.rngSeed = count * 1000;
    if (count === 4) detail.terminationReason = 'territory';
    // The archive may be replaced immediately after the first read.
    const read = jest
      .spyOn(SelfPlayGameService.prototype, 'getGame')
      .mockReturnValueOnce(detail)
      .mockReturnValue(null);
    const close = jest.spyOn(SelfPlayGameService.prototype, 'closeAll');
    const dest = path.join(root, 'fixtures', 'result=1.' + ext);
    const source = path.join(root, 'games=1.db');
    exportGoldenGameRecord(['--db=' + source, '--game-id', detail.gameId, '--output=' + dest]);
    expect(read).toHaveBeenCalledWith(source, detail.gameId);
    expect(read).toHaveBeenCalledTimes(1);
    expect(close).toHaveBeenCalledTimes(1);
    const text = fs.readFileSync(dest, 'utf8');
    if (ext === 'jsonl') expect(text.trim().split('\n')).toHaveLength(1);
    const record = jsonlLineToGameRecord(text);
    expect(record).toMatchObject({
      outcome,
      winner: detail.winner,
      rngSeed: start.rngSeed,
      totalMoves: detail.totalMoves,
      metadata: {
        eligibleForTraining: false,
        sourceId: detail.gameId,
        tags: expect.arrayContaining([
          'golden_candidate',
          'db:games=1.db',
          'game_id:' + detail.gameId,
        ]),
      },
    });
    expect(record.players[0]).toMatchObject({
      playerNumber: 1,
      username: 'Player 1',
      playerType: 'ai',
    });
    if (count === 4) expect(record.finalScore.ringsRemaining).toEqual({ 1: 8, 2: 3, 3: 7, 4: 12 });
    expect(reconstructStateAtMove(record, record.totalMoves).winner).toBe(final.winner);
  });

  it('does not publish a missing, unfinished, truncated or inconsistent result', () => {
    const { detail } = selfPlayFixture();
    const read = jest.spyOn(SelfPlayGameService.prototype, 'getGame');
    const dest = path.join(root, 'result.json');
    for (const bad of [
      null,
      { ...detail, completed: false },
      { ...detail, completedAt: null },
      { ...detail, moves: detail.moves.slice(1) },
      { ...detail, terminationReason: 'territory' },
    ]) {
      read.mockReturnValue(bad);
      expect(() =>
        exportGoldenGameRecord(['--db', 'source.db', '--game-id', detail.gameId, '--output', dest])
      ).toThrow();
      expect(fs.existsSync(dest)).toBe(false);
    }
  });

  it('never replaces the database or another existing file', () => {
    const { detail } = selfPlayFixture();
    jest.spyOn(SelfPlayGameService.prototype, 'getGame').mockReturnValue(detail);
    const source = path.join(root, 'source.db');
    for (const dest of [source, path.join(root, 'result.json')]) {
      fs.writeFileSync(dest, 'keep');
      expect(() =>
        exportGoldenGameRecord(['--db', source, '--game-id', detail.gameId, '--output', dest])
      ).toThrow(/EEXIST/);
      expect(fs.readFileSync(dest, 'utf8')).toBe('keep');
    }
  });
});
