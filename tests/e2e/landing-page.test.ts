import { test, expect, type Locator } from '@playwright/test';
import { assertNoErrors } from './helpers/test-utils';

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

for (const width of [375, 1280]) {
  const touch = width === 375;
  test.describe(`First game at ${width}px`, () => {
    test.use({ hasTouch: touch, viewport: { width, height: touch ? 667 : 800 } });
    test.describe.configure({ retries: 0 });

    test('a new guest can play a guided turn from the first screen', async ({ page }, info) => {
      const errors: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));
      const press = (target: Locator) => (touch ? target.tap() : target.click());
      // Start with a fresh guest profile, not the returning-player sandbox helper.
      await page.goto('/');
      const first = page.getByRole('main').getByRole('link').first();
      await expect(first).toHaveAccessibleName('Start the guided game');
      await expect(first).toBeInViewport({ ratio: 1 });
      await press(first);

      const board = page.getByTestId('board-view');
      const guide = page.getByTestId('turn-guide');
      await expect(board).toBeVisible({ timeout: 30_000 });
      await expect(guide).toContainText('Your turn: place a ring');
      const source = board.locator('button[data-x="3"][data-y="3"]');
      const landing = board.locator('button[data-x="4"][data-y="3"]');
      await press(source);
      await expect(guide).toContainText('Now move 1 or more spaces');
      await expect(landing).toHaveAttribute('aria-label', /valid move target/i);
      await info.attach(`guided-move-${width}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });
      const [reply] = await Promise.all([
        page.waitForRequest('**/sandbox/ai/move'),
        press(landing),
      ]);
      expect(reply.postDataJSON()).toMatchObject({
        playerNumber: 2,
        difficulty: 2,
        state: { board: { type: 'square8' }, currentPlayer: 2 },
      });
      await expect(guide).toContainText('Your turn:', { timeout: 30_000 });
      await assertNoErrors(page);
      expect(errors).toEqual([]);
    });
  });
}

test.describe('Play a friend', () => {
  test('offers a guest an account or a shared device', async ({ page }) => {
    await page.goto('/friend');
    const main = page.getByRole('main');
    await expect(main.getByRole('link', { name: 'Create an account' })).toBeVisible();
    await main.getByRole('link', { name: 'Start on the small hex board' }).click();
    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
  });
});
