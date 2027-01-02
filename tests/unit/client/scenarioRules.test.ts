import curatedBundle from '../../../src/client/public/scenarios/curated.json';
import { rematchChoice, usesClassicRules } from '../../../src/client/sandbox/scenarioRules';
import { rulesForNewGame, type RulesChoice } from '../../../src/shared/engine/standardRules';
import type { CuratedScenarioBundle } from '../../../src/client/sandbox/scenarioTypes';

const { scenarios } = curatedBundle as unknown as CuratedScenarioBundle;

describe('rematchChoice', () => {
  it.each<[string, RulesChoice]>([
    ['standard', {}],
    ['sudden death', { claim: 'last-stack' }],
    ['classic', { classic: true }],
    ['joined sides', { edges: 'sides' }],
    ['joined corners with sudden death', { edges: 'corners', claim: 'last-stack' }],
  ])('repeats %s even with unrelated setup choices', (_, choice) => {
    const rulesOptions = rulesForNewGame('square8', 2, choice);
    const next = rematchChoice(
      { rulesOptions },
      { edges: 'sides', leaveRing: true, realMoves: true }
    );
    expect(rulesForNewGame('square8', 2, next)).toEqual(rulesOptions);
  });

  it('keeps a save without rules classic', () => {
    expect(rematchChoice({}, { claim: 'last-stack' })).toEqual({ classic: true });
  });

  it.each<[number, RulesChoice]>([
    [3, { claimStacks: true }],
    [3, { claimStacks: false }],
  ])('retains only explicitly selected trials for %i seats', (seats, choice) => {
    const game = { rulesOptions: rulesForNewGame('square8', seats, choice) };
    expect(rematchChoice(game, choice)).toEqual(choice);
    expect(rematchChoice(game)).toEqual({});
  });

  it.each(['square8', 'hex8'] as const)('plays the starter rules on %s again', (boardType) => {
    const starter = rulesForNewGame(boardType, 2, { leaveRing: false });
    const players = [1, 2];
    const again = rematchChoice({ boardType, players, rulesOptions: starter });
    expect(again).toEqual({ leaveRing: false });
    expect(rulesForNewGame(boardType, 2, again)).toEqual(starter);
    const usual = rulesForNewGame(boardType, 2);
    expect(rematchChoice({ boardType, players, rulesOptions: usual }, again)).toEqual({});
    // Sudden death leaves only markers too, and stays sudden death.
    const sudden = rulesForNewGame(boardType, 2, { claim: 'last-stack' });
    expect(rematchChoice({ boardType, players, rulesOptions: sudden })).toEqual({
      claim: 'last-stack',
    });
  });

  it('plays joined sides from before leaving rings again by the rules of a new game', () => {
    const before = { leaveRing: false, realMoves: false };
    const game = { rulesOptions: rulesForNewGame('square8', 2, { edges: 'sides', ...before }) };
    expect(game.rulesOptions).toMatchObject({ pointsTarget: 40 });
    const next = rulesForNewGame('square8', 2, rematchChoice(game));
    expect(next).toMatchObject({ pointsTarget: 54, leaveRing: 'either', realMoves: 'played' });
    // With the board known, its stacks still leave only markers.
    const again = rematchChoice({ ...game, boardType: 'square8', players: [1, 2] }, before);
    expect(rulesForNewGame('square8', 2, again)).toEqual(game.rulesOptions);
  });

  it('drops a trial that the game did not have', () => {
    const game = { rulesOptions: rulesForNewGame('square8', 3) };
    expect(rematchChoice(game, { claimStacks: false })).toEqual({});
  });

  it.each([3, 4])('plays an older save of %i players again by the rules of a new game', (seats) => {
    const older = {
      rulesOptions: {
        scoring: 'multiplier',
        pointsTarget: 24,
        ringsPerPlayer: 24,
        territoryClaim: 'keep-a-stack',
      },
    } as const;
    const next = rulesForNewGame('square8', seats, rematchChoice(older));
    expect(next).toEqual(rulesForNewGame('square8', seats));
    expect(next).toMatchObject({ landTarget: 'alone', claimStacks: 'one-player' });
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
