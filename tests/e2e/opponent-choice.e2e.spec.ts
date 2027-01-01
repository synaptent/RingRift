import { expect, test } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

test.use({ hasTouch: true, viewport: { width: 320, height: 568 } });

test('double text keeps the level and opponent inside their phone tap targets', async ({
  page,
}) => {
  await page.route('**/games/sandbox/ai/ladder/health**', (route) =>
    route.fulfill({ json: { tiers: [] } })
  );
  await goToSandbox(page);
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });

  const levels = page.getByRole('group', { name: 'Computer’s level' });
  const ten = page.getByRole('radio', { name: /^Level 10,/ });
  const target = levels.locator('label').filter({ has: ten });
  await expect(target).toBeVisible();
  expect(
    await target.evaluate(
      (card) => card.clientWidth >= card.scrollWidth && card.getBoundingClientRect().width >= 44
    )
  ).toBe(true);
  await target.evaluate((card) => {
    window.scrollTo({
      left: 0,
      top: window.scrollY + card.getBoundingClientRect().top - 60,
      behavior: 'instant',
    });
  });
  await target.tap();
  await expect(ten).toBeChecked();

  await page.setViewportSize({ width: 667, height: 375 });
  await expect(page.getByText(/^Small square, .*level 10,/)).toBeVisible();
  const players = page.getByRole('group', { name: 'Who is playing?' });
  const options = players.locator('label');
  await expect(options).toHaveCount(3);
  expect(
    await options.evaluateAll((cards) =>
      cards.every((card) => card.scrollWidth <= card.clientWidth)
    )
  ).toBe(true);
  await players.getByText('Two computers', { exact: true }).tap();
  const second = page.getByRole('group', { name: 'Second computer’s level' });
  await expect(second.getByRole('radio', { name: /^Level 10,/ })).toBeChecked();
});

test('a player can switch the second seat on a narrow phone and rotate back', async ({ page }) => {
  await goToSandbox(page);
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  await page.getByRole('button', { name: 'More options', exact: true }).tap();
  const seat = page.getByRole('group', { name: 'Player 2', exact: true });
  const person = seat.getByRole('button', { name: 'Person', exact: true });
  const computer = seat.getByRole('button', { name: 'Computer', exact: true });
  await expect(computer).toBeVisible();
  expect(
    await seat.getByRole('button').evaluateAll((buttons) =>
      buttons.every((button) => {
        const box = button.getBoundingClientRect();
        return box.left >= 0 && box.right <= document.documentElement.clientWidth;
      })
    )
  ).toBe(true);

  await person.tap();
  await expect(person).toHaveAttribute('aria-pressed', 'true');
  await page.setViewportSize({ width: 667, height: 375 });
  await expect(page.getByText(/^Small square, .*two people,/)).toBeVisible();
  await page.setViewportSize({ width: 320, height: 568 });
  await computer.tap();
  await expect(computer).toHaveAttribute('aria-pressed', 'true');
  await expect(person).toHaveAttribute('aria-pressed', 'false');
});
