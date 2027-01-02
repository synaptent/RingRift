import curatedBundle from '../../../src/client/public/scenarios/curated.json';
import { rematchChoice, usesClassicRules } from '../../../src/client/sandbox/scenarioRules';
import { rulesForNewGame, type RulesChoice } from '../../../src/shared/engine/standardRules';
import type { BoardType } from '../../../src/shared/types/game';
import type { CuratedScenarioBundle } from '../../../src/client/sandbox/scenarioTypes';

const { scenarios } = curatedBundle as unknown as CuratedScenarioBundle;

describe('rematchChoice', () => {
  it.each<[BoardType, number, RulesChoice]>([
    ['square8', 2, {}],
    ['square8', 2, { level: 'simple' }],
    ['square8', 3, { level: 'skilled' }],
    ['hex8', 4, { level: 'expert' }],
    ['square8', 2, { classic: true }],
    ['square8', 2, { edges: 'sides' }],
    ['square8', 2, { edges: 'sides', leaveRing: false }],
    ['square8', 2, { edges: 'corners', claim: 'last-stack' }],
    ['square19', 2, {}],
    ['square19', 3, { claim: 'last-stack' }],
  ])('repeats a game on %s with %i players and %j', (boardType, seats, choice) => {
    const rulesOptions = rulesForNewGame(boardType, seats, choice);
    // The setup shows something else by now.
    const setup: RulesChoice = { edges: 'corners', level: 'simple', claim: 'keep-a-stack' };
    const next = rematchChoice({ boardType, rulesOptions }, setup);
    expect(rulesForNewGame(boardType, seats, next)).toEqual(rulesOptions);
  });

  it('keeps a save without rules classic', () => {
    expect(rematchChoice({ boardType: 'square8' }, { level: 'expert' })).toEqual({ classic: true });
  });

  it.each<RulesChoice>([{ claimStacks: true }, { claimStacks: false }])(
    'retains only an explicitly selected trial: %j',
    (choice) => {
      const boardType = 'square8';
      const game = { boardType, rulesOptions: rulesForNewGame(boardType, 3, choice) } as const;
      expect(rematchChoice(game, choice)).toEqual({ level: 'skilled', ...choice });
      expect(rematchChoice(game)).toEqual({ level: 'skilled' });
      const { claimStacks } = choice;
      expect(rematchChoice(game, { claimStacks: !claimStacks })).toEqual({ level: 'skilled' });
    }
  );

  it.each([2, 3, 4])('plays a save from before the levels again as a simple game (%i)', (seats) => {
    const rulesOptions = {
      scoring: 'multiplier',
      pointsTarget: 24,
      ringsPerPlayer: 24,
      territoryClaim: 'keep-a-stack',
    } as const;
    const next = rematchChoice({ boardType: 'square8', rulesOptions });
    expect(next).toEqual({ level: 'simple' });
    // With a ring left on a jump or a move, skilled comes closest.
    const rings = { ...rulesOptions, leaveRing: 'either' } as const;
    expect(rematchChoice({ boardType: 'square8', rulesOptions: rings })).toEqual({
      level: 'skilled',
    });
    expect(rulesForNewGame('square8', seats, next)).toEqual(
      rulesForNewGame('square8', seats, { level: 'simple' })
    );
  });
});

describe('usesClassicRules', () => {
  it('knows a position with points from one without', () => {
    const points = { scoring: 'multiplier', pointsTarget: 48 } as const;
    expect(usesClassicRules({ rulesOptions: points })).toBe(false);
    expect(usesClassicRules({ rulesOptions: { swapRuleEnabled: false } })).toBe(true);
    expect(usesClassicRules({})).toBe(true);
  });

  it('treats every empty practice board as a new game', () => {
    const empty = scenarios.filter(({ id }) => id.includes('empty') || id.includes('ai_battle'));
    expect(empty.length).toBeGreaterThan(0);
    expect(empty.filter(({ state }) => usesClassicRules(state))).toEqual([]);
  });
});

describe('texts of classic practice positions', () => {
  it('never present enough eliminated rings as the way to win a new game', () => {
    const wrong = scenarios.filter(
      ({ description, rulesSnippet }) =>
        /Ring Elimination victory threshold/.test(rulesSnippet ?? '') &&
        !/classic/i.test(`${description} ${rulesSnippet}`)
    );
    expect(wrong.map(({ id }) => id)).toEqual([]);
  });
});
