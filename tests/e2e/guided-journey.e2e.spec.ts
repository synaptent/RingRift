import { expect, test } from '@playwright/test';
import { parsePosition } from '../../src/shared/engine/gameNotation';
import { assertNoErrors, startAgainstLevel2 } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

// Build along opposite edges, then alternate between two spaces. Each new ring
// lands on a marker and disappears, leaving five guest stacks or six computer
// stacks. The sandbox, not the fixture, calculates the result.
const guest = ['b2-a1', 'd3-b1', 'e3-c1', 'c4-a2', 'c5-a3', 'c3-d3', 'd3-c3'];
const computer = ['g7-h8', 'e6-g8', 'd6-f8', 'f5-h7', 'f4-h6', 'f3-h5', 'c6-d6', 'd6-c6'];

function turn(moves: string[], round: number) {
  const start = moves.length - 2;
  const move = moves[round < start ? round : start + ((round - start) % 2)];
  const [from, to] = move.split('-');
  return { from: parsePosition(from, 'square8'), to: parsePosition(to, 'square8') };
}

test('a guest plays from setup to a points loss and plays again', async ({ page }, info) => {
  // All 28 turns include the normal board animations. Keep per-action timeouts and zero retries.
  test.setTimeout(120_000);
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  // Only script the opponent's decisions. The real Level 2 opening is covered
  // separately in landing-page.test.ts. No position load, clock jump or result injection.
  let choices = 0;
  await page.route('**/sandbox/ai/move', (route) => {
    const { state } = route.request().postDataJSON();
    expect(state.currentPlayer).toBe(2);
    const placing = choices % 2 === 0;
    expect(state.currentPhase).toBe(placing ? 'ring_placement' : 'movement');
    const { from, to } = turn(computer, Math.floor(choices / 2));
    const move = placing
      ? { type: 'place_ring', player: 2, to: from, placementCount: 1 }
      : { type: 'move_stack', player: 2, from, to };
    choices++;
    return route.fulfill({ json: { move } });
  });

  const board = page.getByTestId('board-view');
  const guide = page.getByTestId('turn-guide');
  const you = page.getByTestId('player-panel-1');
  const opponent = page.getByTestId('player-panel-2');
  const cell = ({ x, y }: { x: number; y: number }) =>
    board.locator(`button[data-x="${x}"][data-y="${y}"]`);
  const capture = async (name: string) =>
    info.attach(name, {
      body: await page.screenshot({ animations: 'disabled' }),
      contentType: 'image/png',
    });
  const opening = async () => {
    await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
    await expect(board.getByRole('button', { name: /Empty cell/ })).toHaveCount(64);
    await expect(opponent).toContainText('Level 2');
    for (const panel of [you, opponent]) {
      await expect(panel).toContainText('24 rings to place');
      await expect(panel.getByText('0 of 48', { exact: true })).toBeVisible();
    }
  };

  // The guided game's own opponent plays on the device and cannot be scripted.
  await startAgainstLevel2(page, 'square8', 'Starter');
  await opening();
  for (let round = 0; round < 14; round++) {
    const { from, to } = turn(guest, round);
    await expect(guide).toContainText('Your turn: place a ring');
    await expect(cell(from)).toHaveAttribute('aria-label', /valid move target/i);
    await cell(from).tap();
    await expect(guide).toContainText('Now move 1 or more spaces');
    await expect(cell(to)).toHaveAttribute('aria-label', /valid move target/i);
    await cell(to).tap();

    if (round === 5) {
      const gain = guide.getByText('Your last turn: 1 ring out × 5 stacks = 5 points.');
      await expect(gain).toBeInViewport({ ratio: 1 });
      await expect(you.getByText('5 of 48', { exact: true })).toBeVisible();
      await capture('first-guest-points');
    }
    if (round === 12) {
      await expect(you.getByText('40 of 48', { exact: true })).toBeVisible();
      await expect(opponent.getByText('42 of 48', { exact: true })).toBeVisible();
    }
  }

  const result = page.getByTestId('victory-modal');
  await expect(result.getByRole('heading', { name: 'You lost' })).toBeVisible();
  // A longer reason moves the title up to where the save notice opens.
  const notice = page.locator('.sandbox-save-success');
  await expect(notice).toHaveText('Game saved on this device');
  await expect(notice).toHaveCSS('clip-path', 'inset(50%)');
  const reason =
    'The computer scored 48 points. The first to 48 wins. Winning turn: 1 ring out × 6 stacks = 6 points.';
  await expect(result.getByText(reason)).toBeInViewport({ ratio: 1 });
  const scores = result.getByRole('table', { name: 'Final scores' });
  // Points follow the player name, before territory, regardless of row order.
  const rows = scores.locator('tbody tr');
  const points = 'th[scope="row"] + td';
  await expect(rows.filter({ hasNotText: '(winner)' }).locator(points)).toHaveText('45');
  await expect(rows.filter({ hasText: '(winner)' }).locator(points)).toHaveText('48');
  expect(choices).toBe(28);
  await capture('points-finish');

  const again = result.getByRole('button', { name: 'Play again' });
  await expect(again).toBeInViewport({ ratio: 1 });
  await result.getByRole('button', { name: 'Review game' }).tap();
  const review = page.getByRole('dialog', { name: 'Game review', exact: true });
  const step = review.getByTestId('review-step');
  await review.getByRole('button', { name: 'Jump to end' }).tap();
  await expect(step).toContainText(reason);
  await expect(step).toBeInViewport({ ratio: 1 });
  await capture('winning-turn-review');

  // The points are awarded at the turn boundary, not necessarily on the landing.
  await review.getByText('Points over time', { exact: true }).tap();
  await review.getByRole('button', { name: 'Step back' }).tap();
  await expect(step).not.toContainText('Winning turn');
  await expect(review.getByText('Colour 1: 45', { exact: true })).toBeVisible();
  await expect(review.getByText('Colour 2: 42', { exact: true })).toBeVisible();
  await review.getByRole('button', { name: 'Step forward' }).tap();
  await expect(review.getByText('Colour 2: 48', { exact: true })).toBeVisible();
  await expect(step).toContainText(reason);
  await review.getByRole('button', { name: 'Back to result' }).tap();
  await expect(result.getByText(reason)).toBeVisible();
  await again.tap();
  await expect(result).toBeHidden();
  await opening();
  await expect(guide).not.toContainText('Winning turn');
  await cell(parsePosition('d5', 'square8')).tap();
  await expect(guide).toContainText('Now move 1 or more spaces');
  await expect(you).toContainText('23 rings to place');
  await capture('second-game');
  await assertNoErrors(page);
  expect(errors).toEqual([]);
});
