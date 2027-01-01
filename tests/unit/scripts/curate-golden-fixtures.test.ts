import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { curateGoldenFixtures } from '../../../scripts/curate-golden-fixtures';
import {
  SelfPlayGameService,
  type SelfPlayGameDetail,
} from '../../../src/server/services/SelfPlayGameService';
import { selfPlayFixture } from '../../utils/selfPlayDetail';

describe('batch golden fixture selection', () => {
  const { detail } = selfPlayFixture(4);
  let root: string;
  let output: string;
  let args: string[];

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-curate-'));
    output = path.join(root, 'gold');
    args = [
      '--db',
      path.join(root, 'input.db'),
      '--output',
      output,
      '--categories',
      'full_game',
      '--limit',
      '1',
    ];
    jest.spyOn(console, 'debug').mockImplementation(() => undefined);
    jest.spyOn(console, 'error').mockImplementation(() => undefined);
  });

  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(root, { recursive: true, force: true });
  });

  function supply(...games: SelfPlayGameDetail[]) {
    jest.spyOn(SelfPlayGameService.prototype, 'listGames').mockReturnValue(games);
    return jest.spyOn(SelfPlayGameService.prototype, 'getGame').mockImplementation((_, id) => {
      if (id === 'damaged') throw new Error('Bad row');
      return games.find((g) => g.gameId === id) ?? null;
    });
  }

  it('uses the same verified replacement in preview and write, reporting each failure', () => {
    const read = supply(
      { ...detail, gameId: 'damaged' },
      { ...detail, gameId: 'wrong', terminationReason: 'ring_elimination' },
      { ...detail, gameId: 'active', completed: false },
      { ...detail, gameId: 'good' },
      { ...detail, gameId: 'later' }
    );
    const close = jest.spyOn(SelfPlayGameService.prototype, 'closeAll');
    expect(curateGoldenFixtures([...args, '--dry-run'])).toBe(1);
    expect(fs.existsSync(output)).toBe(false);
    const filename = 'full_game_hex8_4p_good.json';
    expect(console.debug).toHaveBeenCalledWith(expect.stringContaining('Would curate ' + filename));
    expect(curateGoldenFixtures(args)).toBe(1);
    expect(fs.readdirSync(output)).toEqual([filename]);
    expect(JSON.parse(fs.readFileSync(path.join(output, filename), 'utf8'))).toMatchObject({
      id: 'good',
      outcome: 'territory_control',
      winner: detail.winner,
      metadata: {
        tags: expect.arrayContaining(['golden', 'fsm-canonical']),
        eligibleForTraining: false,
      },
    });
    expect(console.error).toHaveBeenCalledTimes(6);
    expect(read).not.toHaveBeenCalledWith(expect.anything(), 'later');
    expect(close).toHaveBeenCalledTimes(2);
  });

  it('uses one file across requested categories, tolerates reruns and preserves the first category name', () => {
    const read = supply(detail, { ...detail, gameId: 'unused' });
    args[5] = 'chain_captures,full_game';
    expect(curateGoldenFixtures(args)).toBe(0);
    expect(curateGoldenFixtures(args)).toBe(0);
    expect(fs.readdirSync(output)).toEqual(['chain_captures_hex8_4p_sp-1.json']);
    expect(read).not.toHaveBeenCalledWith(expect.anything(), 'unused');
    expect(read).toHaveBeenCalledTimes(2); // One read per run, including verification.
  });

  it('never replaces conflicting output or counts it as a successful selection', () => {
    supply({ ...detail, gameId: 'conflict' }, detail);
    fs.mkdirSync(output);
    const existing = path.join(output, 'full_game_hex8_4p_conflict.json');
    fs.writeFileSync(existing, 'keep');
    expect(curateGoldenFixtures([...args, '--dry-run'])).toBe(1);
    expect(fs.readdirSync(output)).toHaveLength(1);
    expect(curateGoldenFixtures(args)).toBe(1);
    expect(fs.readFileSync(existing, 'utf8')).toBe('keep');
    expect(fs.existsSync(path.join(output, 'full_game_hex8_4p_sp-1.json'))).toBe(true);
  });

  it('reserves the same short filenames in preview and write', () => {
    supply(...['selfplay-1', 'selfplay-2', 'other'].map((gameId) => ({ ...detail, gameId })));
    const two = [...args.slice(0, -1), '2'];
    expect(curateGoldenFixtures([...two, '--dry-run'])).toBe(1);
    expect(fs.existsSync(output)).toBe(false);
    expect(console.debug).toHaveBeenCalledWith(
      expect.stringContaining('Would curate full_game_hex8_4p_other.json')
    );
    expect(curateGoldenFixtures(two)).toBe(1);
    expect(fs.readdirSync(output).sort()).toEqual([
      'full_game_hex8_4p_other.json',
      'full_game_hex8_4p_selfplay.json',
    ]);
  });

  it('cannot consume --dry-run as the missing value of a different option', () => {
    const list = jest.spyOn(SelfPlayGameService.prototype, 'listGames').mockReturnValue([]);
    expect(() => curateGoldenFixtures([...args, '--output', '--dry-run'])).toThrow('--output');
    expect(list).not.toHaveBeenCalled();
  });

  it.each(['0', '2more', 'bad', '9007199254740992'])(
    'rejects limit %s before reading any archive',
    (limit) => {
      const list = jest.spyOn(SelfPlayGameService.prototype, 'listGames');
      expect(() => curateGoldenFixtures([...args.slice(0, -1), limit])).toThrow('--limit');
      expect(list).not.toHaveBeenCalled();
    }
  );
});
