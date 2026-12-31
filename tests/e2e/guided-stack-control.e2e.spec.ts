import { expect, test } from '@playwright/test';
import { assertNoErrors } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

for (const preset of ['learn-basics', 'learn-basics-hex8']) {
  test(`${preset}: explain a stack takeover on a phone`, async ({ page }, info) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const point = (x: number) =>
      preset === 'learn-basics' ? { x: x + 3, y: 3 } : { x, y: 0, z: -x };
    const board = page.getByTestId('board-view');
    const cell = (x: number) => {
      const pos = point(x);
      return board.locator(`button[data-x="${pos.x}"][data-y="${pos.y}"]`);
    };
    // Fix only the opponent's choices. The sandbox validates and plays the reply.
    await page.route('**/sandbox/ai/move', (route) => {
      const placing = route.request().postDataJSON().state.currentPhase === 'ring_placement';
      const move = placing
        ? { type: 'place_ring', player: 2, to: point(1), placementCount: 1 }
        : { type: 'move_stack', player: 2, from: point(1), to: point(-1) };
      return route.fulfill({ json: { move } });
    });
    await page.goto(`/sandbox?preset=${preset}`);
    const guide = page.getByTestId('turn-guide');
    await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
    await cell(0).tap();
    await expect(guide).toContainText('Now move 1 or more spaces');
    await cell(1).tap();
    const recap = guide.getByText('Computer put its ring on top, so it could move your stack.');
    await expect(recap).toBeInViewport({ ratio: 1 });
    await expect(cell(-1)).toHaveAttribute('aria-label', /Stack height 2, cap 1, player 2/);
    await expect(guide).toContainText('Your turn: place a ring');
    await info.attach(`stack-control-${preset}`, {
      body: await page.screenshot({ animations: 'disabled' }),
      contentType: 'image/png',
    });
    await cell(2).tap();
    await expect(guide).toContainText('Now move 1 or more spaces');
    await expect(recap).toHaveCount(0);
    await assertNoErrors(page);
    expect(errors).toEqual([]);
  });
}
