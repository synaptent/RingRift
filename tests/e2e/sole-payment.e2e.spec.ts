import { expect, test, type Page } from '@playwright/test';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });

async function loadPosition(page: Page, state: ReturnType<typeof createTestGameState>) {
  const saved = {
    id: 'line-choice',
    name: 'Five in a row',
    createdAt: new Date().toISOString(),
    description: 'Take a line or pay for it.',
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
}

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
  await loadPosition(page, state);
  const payer = page.getByTestId('board-view').locator('[data-x="5"][data-y="4"]');
  await expect(payer).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 1/);
  const log = page.getByTestId('move-history');
  await expect(log.getByRole('listitem').filter({ hasText: /Remove 1 ring/ })).toHaveCount(1);
  await info.attach('line-payment', { body: await log.screenshot(), contentType: 'image/png' });
  expect(errors).toEqual([]);
});

test('a shared marker reveals both free ranges together at double text size', async ({ page }) => {
  const state = createTestGameState({ currentPlayer: 1, currentPhase: 'movement' });
  for (const x of [1, 2, 3, 4]) addMarker(state.board, { x, y: 1 }, 1);
  addStack(state.board, { x: 5, y: 1 }, 1, 2);
  addStack(state.board, { x: 7, y: 0 }, 1, 3);
  addStack(state.board, { x: 0, y: 0 }, 2, 2);
  state.players[0].ringsInHand -= 5;
  state.players[1].ringsInHand -= 2;
  await loadPosition(page, state);
  await page.setViewportSize({ width: 320, height: 568 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));

  const board = page.getByTestId('board-view');
  const cell = (x: number, y: number) => board.locator(`[data-x="${x}"][data-y="${y}"]`);
  await cell(5, 1).click();
  await cell(5, 3).click();
  const menu = page.getByRole('group', { name: 'Ways to take this line' });
  const buttons = menu.getByRole('button');
  await expect(buttons).toHaveCount(3);
  await expect(cell(3, 1)).toHaveAttribute('data-decision-highlight', /.+/);
  await cell(3, 1).press('Enter');
  await expect(menu).toBeFocused();
  await expect(buttons.last()).toBeInViewport({ ratio: 1 });
  await expect(buttons.first()).toBeInViewport({ ratio: 1 });
});
