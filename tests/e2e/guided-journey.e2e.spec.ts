import { expect, test } from '@playwright/test';
import { parsePosition } from '../../src/shared/engine/gameNotation';
import { assertNoErrors } from './helpers/test-utils';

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

test('a guest plays from home to a points loss and plays again', async ({ page }, info) => {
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
      await expect(panel).toContainText('0 of 48');
    }
  };

  await page.goto('/');
  await page.getByRole('link', { name: 'Start the guided game' }).tap();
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
      await expect(guide).toContainText('Your last turn: 1 ring out × 5 stacks = 5 points.');
      await expect(you).toContainText('5 of 48');
      await capture('first-guest-points');
    }
    if (round === 12) {
      await expect(you).toContainText('40 of 48');
      await expect(opponent).toContainText('42 of 48');
    }
  }

  const result = page.getByTestId('victory-modal');
  await expect(result.getByRole('heading', { name: 'You lost' })).toBeVisible();
  const reason =
    'The computer scored 48 points. The first to 48 wins. Winning turn: 1 ring out × 6 stacks = 6 points.';
  await expect(result.getByText(reason)).toBeInViewport({ ratio: 1 });
  const scores = result.getByRole('table', { name: 'Final scores' });
  await expect(scores.getByRole('cell', { name: '45', exact: true })).toBeVisible();
  const winner = scores.getByRole('row', { name: /winner/ });
  await expect(winner.getByRole('cell', { name: '48', exact: true })).toBeVisible();
  expect(choices).toBe(28);
  await capture('points-finish');

  await result.getByRole('button', { name: 'Play again' }).tap();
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
