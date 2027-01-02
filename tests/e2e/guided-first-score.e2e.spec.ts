import { expect, test, type Locator } from '@playwright/test';
import { SQUARE_MOORE_DIRECTIONS } from '../../src/shared/engine/core';
import { assertNoErrors } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 393, height: 851 } });

// Pick a clear two-space approach to the marker the computer actually left.
// Two rings can travel that far and one will survive the landing.
async function approach(board: Locator, marker: Locator) {
  const x = Number(await marker.getAttribute('data-x'));
  const y = Number(await marker.getAttribute('data-y'));
  const empty = board.getByRole('button', { name: /Empty cell/ });
  const offset = (dx: number, dy: number) =>
    board.locator(`button[data-x="${x + dx}"][data-y="${y + dy}"]`).and(empty);
  for (const step of SQUARE_MOORE_DIRECTIONS) {
    const source = offset(2 * step.x, 2 * step.y);
    if ((await source.count()) && (await offset(step.x, step.y).count())) return { source, x, y };
  }
  throw new Error(`No clear approach to the opening marker at ${x},${y}`);
}

test('a guided guest scores on the first Best of two marker', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const requests: string[] = [];
  page.on('request', (request) => {
    if (request.url().includes('/sandbox/ai/move')) requests.push(request.url());
  });
  await page.goto('/');
  await page.getByRole('link', { name: 'Start the guided game' }).tap();
  const board = page.getByTestId('board-view');
  const guide = page.getByTestId('turn-guide');
  const you = page.getByTestId('player-panel-1');
  const opponent = page.getByTestId('player-panel-2');
  const turn = guide.getByRole('heading', { name: /^Your turn:/ });
  await expect(turn).toBeVisible({ timeout: 30_000 });
  await expect(opponent).toContainText('Best of two');

  // A corner stack cannot be jumped. The reply can still take it over.
  await board.getByRole('button', { name: /^Cell a8\./ }).tap();
  const corner = board.getByRole('button', { name: /^Cell h1\./ });
  await expect(corner).toHaveAccessibleName(/Valid move target/);
  await corner.tap();
  await expect(opponent).toContainText(/2[1-3] rings to place/);
  await expect(turn).toBeVisible();
  await expect(you.getByText('0 of 36', { exact: true })).toBeVisible();

  const marker = board.getByRole('button', { name: /Marker of player 2/ });
  await expect(marker).toBeVisible();
  const held = await board.getByRole('button', { name: /Stack height .*player 1/ }).count();
  const { source, x, y } = await approach(board, marker);
  await source.tap();
  const counts = guide.getByRole('group', { name: 'Rings to place' });
  await counts.getByRole('button', { name: '2', exact: true }).tap();
  await expect(guide).toContainText('Now move 2 or more spaces');
  await expect(guide).toContainText('Landing on a marker costs your top ring.');
  await expect(marker).toHaveAccessibleName(/Valid move target/);
  await marker.tap();

  // Decline an optional jump so the only payment is the one ring on landing.
  const decline = guide.getByRole('button', { name: "Don't jump" });
  const gain = guide.getByText(/^Your last turn:/);
  await expect(decline.or(gain)).toBeVisible();
  if (await decline.isVisible()) await decline.tap();
  await expect(turn).toBeVisible();
  const calculation = held
    ? '1 ring out × 2 stacks = 2 points.'
    : '1 ring out × 1 stack = 1 point.';
  await expect(gain).toHaveText(`Your last turn: ${calculation}`);
  await expect(gain).toBeInViewport({ ratio: 1 });
  const points = held + 1;
  await expect(you.getByText(`${points} of 36`, { exact: true })).toBeVisible();
  await info.attach('guided-first-score', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });

  // Only simulate elapsed time, after the real opponent has finished its reply.
  const now = await page.evaluate(() => Date.now());
  await page.clock.setFixedTime(new Date(now + 16 * 60_000));
  const result = page.getByTestId('victory-modal');
  await expect(result).toContainText('You ran out of time.');
  const scores = result.getByRole('table', { name: 'Final scores' });
  const guest = scores.getByRole('row', { name: /^You\b/ });
  await expect(guest.locator('th[scope="row"] + td')).toHaveText(String(points));
  await result.getByRole('button', { name: 'Review game' }).tap();
  const review = page.getByRole('dialog', { name: 'Game review', exact: true });
  await review.getByRole('button', { name: 'Jump to end' }).tap();
  await expect(review.getByTestId('review-step')).toContainText(
    'Player 1 ran out of time. Player 2 won.'
  );
  await review.getByText('Points over time', { exact: true }).tap();
  const total = review.getByText(`Colour 1: ${points}`, { exact: true });
  await total.scrollIntoViewIfNeeded();
  await expect(total).toBeInViewport({ ratio: 1 });
  await info.attach('guided-score-review', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });

  // Find the guest's gain without assuming how many actions the computer took.
  const jump = review.getByRole('button', { name: /^Step \d+ · Colour 1 \+/ });
  await jump.tap();
  const step = review.getByTestId('review-step');
  await expect(step).not.toContainText('ran out of time');
  await expect(step).toContainText(`Turn score: ${calculation}`);
  await expect(step).toBeInViewport({ ratio: 1 });
  const scrubber = review.getByRole('slider', { name: 'Move scrubber' });
  await expect(jump).toHaveText(`Step ${await scrubber.inputValue()} · Colour 1 +${points}`);
  const landing = review.locator(`button[data-x="${x}"][data-y="${y}"]`);
  await expect(landing).toHaveAccessibleName(/Stack height 1, cap 1, player 1/);
  await expect(landing).toBeInViewport({ ratio: 1 });
  await expect(total).toBeVisible();
  await info.attach('guided-score-jump', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });

  await review.getByRole('button', { name: 'Step back' }).tap();
  await expect(step).not.toContainText('Turn score:');
  await expect(review.getByText('Colour 1: 0', { exact: true })).toBeVisible();
  await review.getByRole('button', { name: 'Step forward' }).tap();
  await expect(step).toContainText(`Turn score: ${calculation}`);
  await expect(total).toBeVisible();

  await review.getByRole('button', { name: 'Back to result' }).tap();
  await expect(result).toContainText('You ran out of time.');
  await result.getByRole('button', { name: 'Play again' }).tap();
  await expect(result).toBeHidden();
  await expect(turn).toBeVisible();
  await expect(gain).toHaveCount(0);
  await expect(opponent).toContainText('Best of two');
  await expect(page.getByTestId('player-clock-1')).toHaveText('15:00');
  for (const panel of [you, opponent]) {
    await expect(panel).toContainText('24 rings to place');
    await expect(panel.getByText('0 of 36', { exact: true })).toBeVisible();
  }
  await board.getByRole('button', { name: /^Cell a8\./ }).tap();
  await expect(guide).toContainText('Now move 1 or more spaces');
  await expect(you).toContainText('23 rings to place');
  await assertNoErrors(page);
  expect(errors).toEqual([]);
  expect(requests).toEqual([]);
});
