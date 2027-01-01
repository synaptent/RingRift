import { expect, test } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

test.use({ hasTouch: true, viewport: { width: 320, height: 568 } });

test('enlarged board previews and text stay inside the choice they select', async ({ page }) => {
  await goToSandbox(page);
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  const boards = page.getByRole('group', { name: 'Board', exact: true });
  const square = boards.getByRole('radio', { name: /^Small square/ });
  const hex = boards.getByRole('radio', { name: /^Small hex/ });
  await expect(square).toBeChecked();
  const cards = boards.locator('label');
  await expect(cards).toHaveCount(5);
  const contained = await cards.evaluateAll((labels) =>
    labels.every((label) => {
      const card = label.getBoundingClientRect();
      const picture = label.querySelector('svg')?.getBoundingClientRect();
      return (
        picture &&
        picture.left >= card.left &&
        picture.right <= card.right &&
        label.scrollWidth <= label.clientWidth
      );
    })
  );
  expect(contained).toBe(true);

  const title = boards.getByText('Small hex', { exact: true });
  // Leave the lower part of the phone free for the setup bar.
  await title.evaluate((text) => {
    window.scrollTo({
      left: 0,
      top: window.scrollY + text.getBoundingClientRect().top - 60,
      behavior: 'instant',
    });
  });
  await expect(title).toBeInViewport({ ratio: 1 });
  await title.tap();
  await expect(hex).toBeChecked();
  await expect(square).not.toBeChecked();
  await expect(page.getByText(/^Small hex, /)).toBeVisible();
});
