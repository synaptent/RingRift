import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { computeTerritoryVictoryMinimum } from '../../src/shared/engine/core';
import { LPS_DEFAULT_REQUIRED_ROUNDS } from '../../src/shared/engine/lpsTracking';
import {
  getEffectiveLineLengthThreshold,
  getEffectiveRingsPerPlayer,
} from '../../src/shared/engine/rulesConfig';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { BOARD_CONFIGS } from '../../src/shared/types/game';

const readGuide = (name: string) =>
  readFileSync(resolve(__dirname, '../../docs/getting-started', name), 'utf8').replace(/\*\*/g, '');

it('teaches the same two-player square8 game the sandbox starts', () => {
  const guide = readGuide('GUIDED_FIRST_GAME_TUTORIAL.md');
  const quick = readGuide('LEARN_IN_2_MINUTES.md');
  const rules = rulesForNewGame('square8', 2);
  const rings = getEffectiveRingsPerPlayer('square8', rules);
  const line = getEffectiveLineLengthThreshold('square8', 2, rules);
  const spaces = computeTerritoryVictoryMinimum(BOARD_CONFIGS.square8.totalSpaces, 2);

  expect(rules.scoring).toBe('multiplier');
  expect(rules.territoryClaim).toBe('keep-a-stack');
  expect(guide).toContain(`starts with ${rings} rings`);
  expect(guide).toContain(`Reach ${rules.pointsTarget} points`);
  expect(guide).toContain(`line of ${line} markers`);
  expect(guide).toContain(`Own ${spaces} spaces`);
  expect(guide).toContain(`${LPS_DEFAULT_REQUIRED_ROUNDS} consecutive rounds`);
  expect(quick).toContain(`${rules.pointsTarget} wins on 8×8 2-player`);
  expect(quick).toContain(`${spaces} on 8×8 2-player`);
});
