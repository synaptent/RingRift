import { expect, test } from '@playwright/test';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.use({ hasTouch: true, viewport: { width: 393, height: 851 } });
test.describe.configure({ retries: 0 });

test('a beginner can change the Hex8 view mid-turn and finish the same move', async ({ page }) => {
  await goToSandbox(page, '/sandbox?preset=hex8-2h');
  const board = page.getByTestId('board-view');
  const start = board.locator('button[aria-label^="Cell e5."]');
  const landing = board.locator('button[aria-label^="Cell f5."]');
  await start.tap();
  await expect(landing).toHaveAttribute('aria-label', /Valid move target/);

  await openGameTools(page);
  const beginner = page.getByLabel('Beginner view', { exact: true });
  const marks = page.getByLabel('Mark the spaces I can use');
  await expect(beginner).toBeChecked();
  await expect(marks).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Swap colours' })).toHaveCount(0);
  await expect(page.getByTestId('sandbox-skip-recovery-button')).toHaveCount(0);
  await beginner.tap();
  await expect(marks).toBeChecked();
  await beginner.tap();
  await expect(marks).toHaveCount(0);

  await expect(landing).toHaveAttribute('aria-label', /Valid move target/);
  await landing.tap();
  await expect(start).toHaveAttribute('aria-label', /Marker of player 1/);
  await expect(landing).toHaveAttribute('aria-label', /Stack height 1, cap 1, player 1/);
});

test('a missed Hex8 landing keeps the next target under the finger', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await goToSandbox(page, '/sandbox?preset=hex8-2h');
  await openGameTools(page);
  await page.getByLabel('Beginner view', { exact: true }).tap();
  await page.getByLabel('Mark the spaces I can use').tap();
  await page.getByTestId('sandbox-advanced-sidebar-panels').locator('summary').first().tap();

  const board = page.getByTestId('board-view');
  const cell = (x: number) => board.locator(`button[data-x="${x}"][data-y="0"]`);
  await cell(0).tap();
  await page.getByRole('button', { name: '3', exact: true }).tap();
  const hint = page.getByText('Choose a landing in a straight line from your stack.');
  await expect(hint).toBeVisible();
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  await cell(1).scrollIntoViewIfNeeded();
  const point = await cell(3).evaluate((el) => {
    const { left, top, width, height } = el.getBoundingClientRect();
    return { x: left + width / 2, y: top + height / 2 };
  });

  await cell(1).tap();
  await expect(page.getByTestId('invalid-move-reason')).toBeVisible();
  await expect(hint).toBeHidden();
  // A locator tap would follow the cell if the shorter warning moved the board.
  await page.touchscreen.tap(point.x, point.y);
  await expect(cell(3)).toHaveAccessibleName(/Stack height 3, cap 3, player 1/);
});
