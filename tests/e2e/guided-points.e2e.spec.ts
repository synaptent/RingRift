import { expect, test } from '@playwright/test';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

test('a guest can see how the computer passed 48 points and start over', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  // The marker landing from multiplierScoring.test.ts, with the computer to move.
  // Supply the move, not the score or result: the sandbox must finish the turn.
  const state = createTestGameState({
    currentPhase: 'movement',
    currentPlayer: 2,
    rulesOptions: rulesForNewGame('square8', 2),
    turnPoints: { points: [32, 47], ringsAtTurnStart: 0 },
    totalRingsInPlay: 48,
  });
  const from = { x: 0, y: 0 };
  const to = { x: 0, y: 3 };
  addStack(state.board, from, 2, 3);
  addStack(state.board, { x: 7, y: 7 }, 2);
  addStack(state.board, { x: 4, y: 7 }, 1, 2);
  addMarker(state.board, to, 2);
  state.players[0].ringsInHand = 22;
  state.players[1].ringsInHand = 20;
  const saved = {
    id: 'winning-turn',
    name: 'One point to go',
    createdAt: new Date().toISOString(),
    description: 'The computer can land on its own marker.',
    boardType: state.boardType,
    playerCount: 2,
    source: 'custom',
    category: 'movement',
    tags: [],
    state: serializeGameState(state),
  };
  await goToSandbox(page, '/sandbox?preset=learn-basics');
  await page.evaluate(
    ([key, value]) => localStorage.setItem(key, value),
    [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
  );
  await page.route('**/sandbox/ai/move', (route) =>
    route.fulfill({ json: { move: { type: 'move_stack', player: 2, from, to } } })
  );
  await openGameTools(page);
  await page.getByRole('button', { name: 'Load a position' }).tap();
  await page.getByRole('button', { name: /My Scenarios/ }).tap();
  const [request] = await Promise.all([
    page.waitForRequest('**/sandbox/ai/move'),
    page.getByRole('button', { name: 'Load', exact: true }).tap(),
  ]);
  expect(request.postDataJSON().state).toMatchObject({
    currentPlayer: 2,
    turnPoints: { points: [32, 47] },
  });
  const result = page.getByTestId('victory-modal');
  const explanation =
    'The computer scored 49 points. The first to 48 wins. Winning turn: 1 ring out × 2 stacks = 2 points.';
  await expect(result.getByRole('heading', { name: 'You lost' })).toBeVisible();
  await expect(result.getByText(explanation)).toBeInViewport({ ratio: 1 });
  await info.attach('points-loss-phone', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });
  // Opening the tools leaves Look back behind the dialog. At larger text sizes
  // its playback buttons used to widen the entire page, hiding the territory score.
  const scores = result.getByRole('table', { name: 'Final scores' });
  await expect(scores).toBeVisible();
  for (const [height, size] of [
    [430, 150],
    [480, 200],
  ] as const) {
    await page.setViewportSize({ width: 320, height });
    await page.evaluate((zoom) => {
      document.documentElement.style.fontSize = zoom + '%';
    }, size);
    await expect
      .poll(() =>
        scores.evaluate((table) => {
          const panel = table.parentElement;
          if (!panel) return null;
          return [
            document.documentElement.scrollWidth - document.documentElement.clientWidth,
            panel.scrollWidth - panel.clientWidth,
          ];
        })
      )
      .toEqual([0, 0]);
  }
  // The fixed actions used to cover even the first sentence. Check the end
  // of the score before tapping or scrolling the explanation into view.
  const expectScore = async () => {
    await expect(result.getByRole('button', { name: 'Play again' })).toBeInViewport({ ratio: 1 });
    await expect
      .poll(() =>
        result.getByText(explanation).evaluate((text) => {
          const node = text.firstChild;
          if (!(node instanceof Text)) return false;
          const range = document.createRange();
          range.setStart(node, 0);
          range.setEnd(node, 'The computer scored 49 points.'.length);
          const lines = Array.from(range.getClientRects());
          return (
            lines.length > 0 &&
            lines.every((rect) =>
              text.contains(
                document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2)
              )
            )
          );
        })
      )
      .toBe(true);
  };
  await expectScore();
  // Check before a tap scrolls either half of the dialog into view.
  await page.setViewportSize({ width: 640, height: 320 });
  await expectScore();
  await expect(result.getByRole('button', { name: 'Review game' })).toBeInViewport({ ratio: 1 });
  await page.setViewportSize({ width: 320, height: 480 });
  await result.getByRole('button', { name: 'See the board' }).tap();
  const guide = page.getByTestId('turn-guide');
  await expect(guide).toContainText(explanation);
  await guide.getByRole('button', { name: 'Play again' }).tap();
  await expect(guide).toContainText('Your turn: place a ring');
  await expect(guide).not.toContainText('Winning turn');
  await expect(page.getByTestId('player-panel-2')).toContainText('0 of 48');
  expect(errors).toEqual([]);
});
