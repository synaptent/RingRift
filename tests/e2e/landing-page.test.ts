import { test, expect } from '@playwright/test';

test.describe('Landing page', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  test('says what the game is and how to start', async ({ page }) => {
    await expect(page.locator('h1')).toHaveText('A board game about what you leave behind');
    await expect(page.getByRole('link', { name: 'Play the computer' })).toHaveAttribute(
      'href',
      '/sandbox'
    );
    await expect(page.getByRole('link', { name: 'Play a friend' })).toHaveAttribute(
      'href',
      '/friend'
    );
    await expect(page.getByRole('link', { name: 'Start the guided game' })).toHaveAttribute(
      'href',
      '/sandbox?preset=learn-basics'
    );
  });

  test('explains a turn and the three ways to win', async ({ page }) => {
    for (const name of ['Place', 'Move', 'Claim', 'Three ways to win']) {
      await expect(page.getByRole('heading', { name, exact: true })).toBeVisible();
    }
  });

  test('gives guests the site navigation', async ({ page }) => {
    const nav = page.getByRole('navigation', { name: 'Main' });
    for (const name of ['Play', 'Learn', 'Puzzles', 'Leaderboard', 'Sign in']) {
      await expect(nav.getByRole('link', { name, exact: true })).toBeVisible();
    }
  });

  test('tells a guest why the leaderboard needs an account', async ({ page }) => {
    await page.getByRole('link', { name: 'Leaderboard', exact: true }).click();
    await expect(page).toHaveURL(/\/login$/);
    await expect(page.getByText('Ratings are for players with an account.')).toBeVisible();
  });
});

test.describe('Play a friend', () => {
  test('offers a guest an account or a shared device', async ({ page }) => {
    await page.goto('/friend');
    const main = page.getByRole('main');
    await expect(main.getByRole('link', { name: 'Create an account' })).toBeVisible();
    await main.getByRole('link', { name: 'Start on the small hex board' }).click();
    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
  });
});
