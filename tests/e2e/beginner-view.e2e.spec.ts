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
