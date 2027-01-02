import { expect, test } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

test.use({ hasTouch: true, viewport: { width: 667, height: 375 } });

test('large rule and board edge labels stay inside their own tap targets', async ({ page }) => {
  await goToSandbox(page);
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  await page.getByRole('button', { name: 'More options', exact: true }).tap();

  for (const [name, count] of [
    ['Rules', 4],
    ['Board edges', 3],
  ] as const) {
    const cards = page.getByRole('group', { name, exact: true }).locator('label');
    await expect(cards).toHaveCount(count);
    expect(
      await cards.evaluateAll((labels) =>
        labels.every((label) => label.scrollWidth <= label.clientWidth)
      )
    ).toBe(true);
  }

  const rules = page.getByRole('group', { name: 'Rules', exact: true });
  const edges = page.getByRole('group', { name: 'Board edges', exact: true });
  await rules.getByText('Expert', { exact: true }).tap();
  await expect(rules.getByRole('radio', { name: /^Expert/ })).toBeChecked();
  // Joined edges have rules of their own.
  await edges.getByText('Joined sides', { exact: true }).tap();
  await rules.getByText('Sudden death', { exact: true }).tap();
  await page.setViewportSize({ width: 375, height: 667 });
  await expect(rules.getByRole('radio', { name: /^Sudden death/ })).toBeChecked();
  await expect(edges.getByRole('radio', { name: /^Joined sides Left/ })).toBeChecked();
});
