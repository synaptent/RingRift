import curatedBundle from '../../../src/client/public/scenarios/curated.json';
import { usesClassicRules } from '../../../src/client/sandbox/scenarioRules';
import type { CuratedScenarioBundle } from '../../../src/client/sandbox/scenarioTypes';

const { scenarios } = curatedBundle as unknown as CuratedScenarioBundle;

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
