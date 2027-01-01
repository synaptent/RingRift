import { expect, test, type Locator } from '@playwright/test';

test.use({ hasTouch: true, viewport: { width: 320, height: 568 } });

async function expectFitsWidth(control: Locator) {
  await expect(control).toBeVisible();
  expect(
    await control.evaluate((element) => {
      const { left, right } = element.getBoundingClientRect();
      return left >= 0 && right <= document.documentElement.clientWidth;
    })
  ).toBe(true);
}

test('a long player name does not push phone controls off screen', async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem('token', 'phone-layout-fixture');
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    );
  });
  await page.route('**/users/profile', (route) =>
    route.fulfill({
      json: {
        success: true,
        data: { user: { id: 'fixture', username: 'LongTestPlayerName1234567', rating: 1510 } },
      },
    })
  );
  await page.goto('/help');
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });

  const open = page.getByRole('button', { name: 'Open menu', exact: true });
  // A tap can auto-scroll to an offscreen control. Check geometry first.
  await expectFitsWidth(open);
  await expect(open).toBeInViewport({ ratio: 1 });
  await open.tap();
  const menu = page.locator('#mobile-menu');
  const exit = menu.getByRole('button', { name: 'Sign out', exact: true });
  await expectFitsWidth(exit);
});

test('a guest can open Play from Learn with text doubled on a narrow phone', async ({ page }) => {
  await page.goto('/help');
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });

  const open = page.getByRole('button', { name: 'Open menu', exact: true });
  await expectFitsWidth(open);
  await expect(open).toBeInViewport({ ratio: 1 });
  await expect(
    page.locator('nav').getByRole('link', { name: 'Sign in', exact: true })
  ).toBeInViewport({
    ratio: 1,
  });
  await open.tap();
  const play = page.locator('#mobile-menu').getByRole('link', { name: 'Play', exact: true });
  await expect(play).toBeInViewport({ ratio: 1 });
  await play.tap();
  await expect(page).toHaveURL(/\/sandbox$/);
});
