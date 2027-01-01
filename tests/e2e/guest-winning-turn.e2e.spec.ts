import { expect, test } from '@playwright/test';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import type { GameState, Move, RulesOptions } from '../../src/shared/types/game';
import recordings from '../fixtures/optional-rules-games.json';
import { createTestPlayer } from '../utils/fixtures';
import { assertNoErrors, goToSandbox } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

// Replay the recorded decisions, not the fixture's scores or a new game from its seed.
async function recording() {
  const game = recordings.find((r) => r.board === 'square8' && r.players === 2 && r.seed === 4003);
  if (!game) throw new Error('Missing the two-player Square8 recording');
  const opening = createInitialGameState(
    'square8-4003',
    'square8',
    [1, 2].map((n) => createTestPlayer(n, { type: 'ai' })),
    { type: 'blitz', initialTime: 600, increment: 0 },
    false,
    1,
    game.rules as RulesOptions
  );
  opening.gameStatus = 'active';
  const engine = new CanonicalReplayEngine({
    strictReplay: true,
    gameId: opening.id,
    boardType: opening.boardType,
    numPlayers: 2,
    initialState: opening,
  });
  for (const { move } of game.steps) {
    const result = await engine.applyMove({
      ...move,
      id: String(move.moveNumber),
      timestamp: new Date(0),
      thinkTime: 0,
    } as Move);
    if (!result.success) throw new Error(`Move ${move.moveNumber}: ${result.error}`);
  }
  const final = engine.getState();
  expect(final.moveHistory).toHaveLength(141);
  expect(engine.getVictoryResult()).toMatchObject({ winner: 2, reason: 'ring_elimination' });
  return { opening, final };
}

// Playwright cannot pass Maps directly between the runner and the browser.
function transfer(state: GameState) {
  const { stacks, markers, collapsedSpaces, territories } = state.board;
  return {
    ...state,
    board: {
      ...state.board,
      stacks: [...stacks],
      markers: [...markers],
      collapsedSpaces: [...collapsedSpaces],
      territories: [...territories],
    },
  };
}

test('guest review explains the whole 24-point turn, not just its last payment', async ({
  page,
}, info) => {
  const { opening, final } = await recording();
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/replay/**', (route) => {
    errors.push('Guest review contacted the replay service');
    return route.abort();
  });
  await goToSandbox(page);
  const saved = await page.evaluate(
    async ([before, after]) => {
      const path = '/services/LocalGameStorage.ts';
      const { storeGameLocally }: typeof import('../../src/client/services/LocalGameStorage') =
        await import(path);
      const restore = (s: typeof before): GameState => ({
        ...s,
        board: {
          ...s.board,
          stacks: new Map(s.board.stacks),
          markers: new Map(s.board.markers),
          collapsedSpaces: new Map(s.board.collapsedSpaces),
          territories: new Map(s.board.territories),
        },
      });
      return storeGameLocally(restore(before), restore(after), after.moveHistory, {
        source: 'sandbox',
        boardType: before.boardType,
        numPlayers: before.players.length,
        playerTypes: before.players.map((p) => p.type),
        victoryReason: 'ring_elimination',
        winnerPlayerNumber: after.winner ?? null,
        localOnly: true,
        skipServerSync: true,
      });
    },
    [transfer(opening), transfer(final)]
  );
  expect(saved.success).toBe(true);
  await page.reload();
  await page.getByRole('button', { name: 'Saved on this device' }).tap();
  await page.getByRole('button', { name: /^Small square.*141 moves/ }).tap();
  const review = page.getByRole('dialog', { name: 'Game review' });
  const step = review.getByTestId('review-step');
  await review.getByRole('button', { name: 'Jump to end' }).tap();
  await expect(step).toContainText('gave up 2 rings');
  await expect(step).toContainText('Player 2 scored 54 points. The first to 48 wins.');
  const gain = 'Winning turn: 12 rings out × 2 stacks = 24 points.';
  await expect(step).toContainText(gain);
  await expect(step).toBeInViewport({ ratio: 1 });
  await info.attach('whole-winning-turn', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });
  await review.getByText('Points over time', { exact: true }).tap();
  await review.getByRole('button', { name: 'Step back' }).tap();
  await expect(step).not.toContainText('Winning turn');
  await expect(review.getByText('Colour 1: 29', { exact: true })).toBeVisible();
  await expect(review.getByText('Colour 2: 30', { exact: true })).toBeVisible();
  await review.getByRole('button', { name: 'Step forward' }).tap();
  await expect(step).toContainText(gain);
  await expect(review.getByText('Colour 2: 54', { exact: true })).toBeVisible();

  const jump = review.getByRole('button', { name: 'Step 141 · Colour 2 +24', exact: true });
  await review.getByRole('button', { name: 'Jump to start' }).tap();
  await jump.scrollIntoViewIfNeeded();
  await jump.focus();
  await page.keyboard.press('Enter');
  await expect(step).toContainText(gain);
  await expect(jump).toBeFocused();
  await expect(jump).toBeInViewport({ ratio: 1 });

  await review.getByRole('button', { name: 'Step back' }).tap();
  await expect(step).not.toContainText('Winning turn');
  await jump.tap();
  await expect(step).toContainText(gain);
  await expect(step).toBeInViewport({ ratio: 1 });
  const board = review.getByTestId('board-view');
  await expect(board).toBeInViewport({ ratio: 1 });
  // Intersection alone misses a sticky header covering the top rank.
  expect(
    await board.evaluate((el) => {
      const { left, top, width } = el.getBoundingClientRect();
      return el.contains(document.elementFromPoint(left + width / 2, top + 1));
    })
  ).toBe(true);
  await info.attach('score-jump-board', {
    body: await page.screenshot({ animations: 'disabled' }),
    contentType: 'image/png',
  });
  await review.getByRole('button', { name: 'Back to saves' }).tap();
  await expect(review).toBeHidden();
  await assertNoErrors(page);
  expect(errors).toEqual([]);
});
