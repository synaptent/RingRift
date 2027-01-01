import { test, expect, type Locator, type Response } from '@playwright/test';
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { matchServiceMove } from '../../src/shared/engine/serviceMove';
import { assertNoErrors, startAgainstLevel2 } from './helpers/test-utils';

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

async function checkReply(reply: Response, board: 'square8' | 'hex8') {
  expect(reply.ok()).toBe(true);
  const request = reply.request().postDataJSON();
  expect(request).toMatchObject({
    playerNumber: 2,
    difficulty: 2,
    state: {
      board: { type: board },
      currentPlayer: 2,
      rulesOptions: {
        scoring: 'multiplier',
        ringsPerPlayer: 24,
        pointsTarget: board === 'square8' ? 72 : 96,
        leaveRing: board === 'square8' ? 'either' : 'jumps',
        territoryClaim: 'keep-a-stack',
      },
    },
  });
  const result = await reply.json();
  // aiTier only echoes the request. Check what the service actually returned.
  expect(result).toMatchObject({
    aiTier: 2,
    difficulty: 2,
    fallbackUsed: false,
    fallbackReason: null,
    move: { player: 2 },
  });
  const state = deserializeGameState(request.state);
  const move = matchServiceMove(result.move, getValidMoves(state));
  if (!move) throw new Error(`Illegal Level 2 reply during ${state.currentPhase}`);
  return { state, move };
}

for (const [boardType, width] of [
  ['square8', 375],
  ['square8', 1280],
  ['hex8', 375],
  ['hex8', 1280],
] as const) {
  const touch = width === 375;
  test.describe(`First game on ${boardType} at ${width}px`, () => {
    test.use({ hasTouch: touch, viewport: { width, height: touch ? 667 : 800 } });
    test.describe.configure({ retries: 0 });

    test('a new guest plays a guided turn against Best of two on this device', async ({ page }) => {
      const errors: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));
      const asked: string[] = [];
      page.on('request', (request) => {
        if (request.url().includes('/sandbox/ai/move')) asked.push(request.url());
      });
      const press = (target: Locator) => (touch ? target.tap() : target.click());
      if (boardType === 'square8') {
        await page.goto('/');
        const first = page.getByRole('main').getByRole('link').first();
        await expect(first).toHaveAccessibleName('Start the guided game');
        await expect(first).toBeInViewport({ ratio: 1 });
        await press(first);
      } else {
        await page.goto('/sandbox?preset=learn-basics-hex8');
      }
      const board = page.getByTestId('board-view');
      const guide = page.getByTestId('turn-guide');
      const computer = page.getByTestId('player-panel-2');
      await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
      await expect(computer).toContainText('Best of two');
      await expect(computer).toContainText('24 rings to place');
      const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
      const center = boardType === 'square8' ? 3 : 0;
      await press(cell(center, center));
      await expect(guide).toContainText('Now move 1 or more spaces');
      await press(cell(center + 1, center));
      // The computer has placed a ring once its panel counts fewer than 24.
      await expect(computer).not.toContainText('24 rings to place', { timeout: 30_000 });
      await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
      expect(asked).toEqual([]);
      await expect(page.getByText('weaker than usual')).toHaveCount(0);
      await assertNoErrors(page);
      expect(errors).toEqual([]);
    });

    test('a new guest plays a turn and gets a Level 2 reply', async ({ page }, info) => {
      const errors: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));
      const press = (target: Locator) => (touch ? target.tap() : target.click());
      // Start with a fresh guest profile, not the returning-player sandbox helper.
      await startAgainstLevel2(page, boardType);

      const board = page.getByTestId('board-view');
      const guide = page.getByTestId('turn-guide');
      await expect(board).toBeVisible({ timeout: 30_000 });
      await expect(guide).toContainText('Your turn: place a ring');
      const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
      const center = boardType === 'square8' ? 3 : 0;
      const landing = cell(center + 1, center);
      await press(cell(center, center));
      await expect(guide).toContainText('Now move 1 or more spaces');
      await expect(landing).toHaveAttribute('aria-label', /valid move target/i);
      await info.attach(`guided-move-${boardType}-${width}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });
      const replies: Response[] = [];
      const record = (reply: Response) => {
        if (reply.request().method() === 'POST' && reply.url().endsWith('/sandbox/ai/move')) {
          replies.push(reply);
        }
      };
      page.on('response', record);
      await press(landing);
      await expect.poll(() => replies.length, { timeout: 30_000 }).toBeGreaterThanOrEqual(2);
      await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
      page.off('response', record);

      const [placement, movement] = await Promise.all(
        replies.map((reply) => checkReply(reply, boardType))
      );
      expect(placement.state.currentPhase).toBe('ring_placement');
      expect(placement.move.type).toBe('place_ring');
      expect(movement.state.currentPhase).toBe('movement');
      expect(matchServiceMove(placement.move, movement.state.moveHistory)).toBeDefined();
      // A move or jump leaves a marker where the computer placed its first stack.
      const { x, y } = placement.move.to;
      expect(movement.move.from).toMatchObject({ x, y });
      await expect(cell(x, y)).toHaveAttribute('aria-label', /Marker of player 2/);
      await expect(page.getByTestId('player-panel-2')).toContainText('Level 2');
      await info.attach(`guided-reply-${boardType}-${width}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });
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
