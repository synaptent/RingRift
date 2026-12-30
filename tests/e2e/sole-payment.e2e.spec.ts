import { expect, test } from '@playwright/test';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { addStack, createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

test('a saved line debt takes one ring, not the entire cap', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const state = createTestGameState({
    currentPhase: 'line_processing',
    currentPlayer: 1,
    pendingLineRewardElimination: true,
  });
  addStack(state.board, { x: 5, y: 4 }, 1, 2);
  state.players[0].ringsInHand -= 2;
  const saved = {
    id: 'one-payment',
    name: 'One stack can pay',
    createdAt: new Date().toISOString(),
    description: 'The line is already taken.',
    boardType: state.boardType,
    playerCount: 2,
    source: 'custom',
    category: 'custom',
    tags: [],
    keepSeats: true,
    state: serializeGameState(state),
  };
  await goToSandbox(page, '/sandbox?preset=sq8-2h');
  await page.evaluate(
    ([key, value]) => localStorage.setItem(key, value),
    [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
  );
  await openGameTools(page);
  await page.getByRole('button', { name: 'Load a position' }).click();
  await page.getByRole('button', { name: /My Scenarios/ }).click();
  await page.getByRole('button', { name: 'Load', exact: true }).click();
  const payer = page.getByTestId('board-view').locator('[data-x="5"][data-y="4"]');
  await expect(payer).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 1/);
  const log = page.getByTestId('move-history');
  await expect(log.getByRole('listitem').filter({ hasText: /Remove 1 ring/ })).toHaveCount(1);
  await info.attach('line-payment', { body: await log.screenshot(), contentType: 'image/png' });
  expect(errors).toEqual([]);
});
