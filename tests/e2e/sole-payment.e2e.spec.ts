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

async function loadFiveMarkers(page: Page, stacks: 1 | 2 = 2) {
  const state = createTestGameState({ currentPlayer: 1, currentPhase: 'movement' });
  for (const x of [1, 2, 3, 4]) addMarker(state.board, { x, y: 1 }, 1);
  addStack(state.board, { x: 5, y: 1 }, 1, 2);
  if (stacks === 2) addStack(state.board, { x: 7, y: 0 }, 1, 3);
  addStack(state.board, { x: 0, y: 0 }, 2, 2);
  state.players[0].ringsInHand -= stacks === 2 ? 5 : 2;
  state.players[1].ringsInHand -= 2;
  await loadPosition(page, state);
}

test('choosing a line brings the board back for automatic payment and a free choice after Undo', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await loadFiveMarkers(page, 1);
  await page.setViewportSize({ width: 320, height: 480 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  const board = page.getByTestId('board-view');
  const start = board.locator('button[data-x="5"][data-y="1"]');
  const end = board.locator('button[data-x="5"][data-y="3"]');
  const menu = page.getByRole('group', { name: 'Ways to take this line' });
  const choose = async (name: string) => {
    await expect(start).toHaveAccessibleName(/Stack height 2/);
    await start.click();
    await expect(end).toHaveClass(/valid-move-cell/);
    await end.click();
    const choice = menu.getByRole('button', { name });
    await choice.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(board).not.toBeInViewport();
    await choice.click();
    // Inspect the landing before another board or toolbar click can scroll.
    await expect(board).toBeInViewport({ ratio: 0.99 });
  };
  await choose('Take all 5 spaces for a ring');
  await expect(end).toHaveAccessibleName(/Stack height 1, cap 1, player 1/);
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  await choose('Take 4 spaces for free (c7–f7)');
  await expect(menu).toHaveCount(0);
  await expect(end).toHaveAccessibleName(/Stack height 2, cap 2, player 1/);
});

async function openLandscapeMenu(page: Page) {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
  await loadFiveMarkers(page);
  await page.setViewportSize({ width: 667, height: 375 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const board = page.getByTestId('board-view');
  const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
  await expect(cell(5, 1)).toHaveAccessibleName(/Stack height 2/);
  await cell(5, 1).click();
  await expect(cell(5, 3)).toHaveClass(/valid-move-cell/);
  await cell(5, 3).click();
  const menu = page.getByRole('group', { name: 'Ways to take this line' });
  const buttons = menu.getByRole('button');
  await expect(buttons).toHaveCount(3);
  await menu.evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }));
  await expect(buttons.first()).toBeInViewport();
  return { board, menu, buttons };
}

test('the line choices fit after a late resize in portrait', async ({ page }) => {
  const { menu } = await openLandscapeMenu(page);
  // Keep the menu taller than the screen through the rotation frames,
  // as when the labels have yet to wrap to the new column width.
  await menu.evaluate((el) => {
    el.style.minHeight = 'calc(100vh + 44px)';
  });
  await page.setViewportSize({ width: 320, height: 480 });
  await menu.evaluate(async (el) => {
    for (let i = 0; i < 4; i++) {
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    }
    el.style.removeProperty('min-height');
  });
  await expect(menu).toBeInViewport({ ratio: 1 });
});

test('turning upright keeps the whole-line price and both free choices in view', async ({
  page,
}) => {
  const { board, menu, buttons } = await openLandscapeMenu(page);
  await page.setViewportSize({ width: 320, height: 480 });
  // Check all three before clicking. A locator click can scroll a hidden price into view.
  // Scrolling rounds to device pixels, even with fractional line heights.
  await expect
    .poll(() =>
      menu.evaluate((el) => {
        const { left, top, right, bottom } = el.getBoundingClientRect();
        return Math.max(-left, -top, right - window.innerWidth, bottom - window.innerHeight);
      })
    )
    .toBeLessThanOrEqual(1);
  await expect(buttons.first()).toHaveAccessibleName('Take all 5 spaces for a ring');
  await expect(buttons.nth(1)).toHaveAccessibleName('Take 4 spaces for free (b7–e7)');
  await expect(buttons.last()).toHaveAccessibleName('Take 4 spaces for free (c7–f7)');
  await buttons.first().click();
  await expect(board.getByRole('button', { name: /Remove 1 ring from this stack/ })).toHaveCount(2);
});

test('a phone shows the long line question without hiding the markers', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.addInitScript(() => localStorage.setItem('ringrift:look', 'lattice'));
  await loadFiveMarkers(page);
  await page.setViewportSize({ width: 320, height: 480 });
  await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const board = page.getByTestId('board-view');
  const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
  await expect(cell(5, 1)).toHaveAccessibleName(/Stack height 2/);
  await cell(5, 1).click();
  await expect(cell(5, 3)).toHaveClass(/valid-move-cell/);
  await cell(5, 3).click();
  const guide = page.getByTestId('turn-guide');
  const menu = page.getByRole('group', { name: 'Ways to take this line' });
  await expect(menu.getByRole('button')).toHaveCount(3);
  await expect(guide.getByRole('heading')).toBeInViewport({ ratio: 1 });
  await expect(guide.getByRole('heading')).toHaveText('Take all or part?');
  await expect(board).toBeInViewport({ ratio: 0.99 });
  await expect(cell(3, 1)).toHaveAccessibleName(/Show line choices/);
  await cell(3, 1).click();
  await expect(menu).toBeFocused();
  await expect(menu).toBeInViewport({ ratio: 0.99 });
});

test('a shared marker reveals both free ranges together at double text size', async ({ page }) => {
  await loadFiveMarkers(page);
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
