import { expect, test } from '@playwright/test';
import { assertNoErrors } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

for (const [preset, reclaim] of [
  ['learn-basics', true],
  ['learn-basics-hex8', true],
  ['learn-basics', false],
  ['learn-basics-hex8', false],
] as const) {
  const choice = reclaim ? 'take the stack back' : 'choose another space';
  test(`${preset}: ${choice} on a phone`, async ({ page }, info) => {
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
    if (preset === 'learn-basics') {
      await page.goto('/');
      await page.getByRole('link', { name: 'Start the guided game' }).tap();
    } else {
      await page.goto(`/sandbox?preset=${preset}`);
    }
    const guide = page.getByTestId('turn-guide');
    await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
    await cell(0).tap();
    await expect(guide).toContainText('Now move 1 or more spaces');
    await cell(1).tap();
    const recap = guide.getByText('Computer put its ring on top, so it could move your stack.');
    await expect(recap).toBeInViewport({ ratio: 1 });
    const target = preset === 'learn-basics' ? 'c5' : 'e6';
    const stack = cell(-1);
    await expect(stack).toHaveAccessibleName(
      new RegExp(`^Cell ${target}[.] Stack height 2, cap 1, player 2`)
    );
    await expect(
      guide.getByText(`To take it back, press the stack on ${target}, then press it again.`)
    ).toBeInViewport({ ratio: 1 });
    await expect(guide).toContainText('Your turn: place a ring');
    if (reclaim) {
      await info.attach(`stack-control-${preset}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });
      await stack.tap();
      await expect(guide).toContainText('Press it again to add a ring');
      await stack.tap();
      await expect(guide).toContainText('Now move 3 or more spaces');
      await expect(stack).toHaveAttribute('aria-label', /Stack height 3, cap 1, player 1/);
      await expect(cell(2)).toHaveAttribute('aria-label', /valid move target/i);
      await info.attach(`reclaimed-${preset}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });
    } else {
      await cell(2).tap();
      await expect(guide).toContainText('Now move 1 or more spaces');
    }
    await expect(recap).toHaveCount(0);
    await assertNoErrors(page);
    expect(errors).toEqual([]);
  });
}
