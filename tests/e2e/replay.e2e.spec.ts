import { test, expect, type Locator, type Page, type Route } from '@playwright/test';
import { registerAndLogin, goToSandbox, openGameTools } from './helpers/test-utils';

type Board = 'square8' | 'hex8';

function position(board: Board, x: number, y: number) {
  return board === 'hex8' ? { x, y, z: -x - y } : { x: x + 3, y: y + 3 };
}

// The first three turns of replayTraceSeek, with P2 resigning before placing again.
// At move 8 P1 still owns the center. At move 12 only P1's marker remains there.
function recording(boardType: Board, id: string) {
  const at = (x: number, y: number) => position(boardType, x, y);
  const finish = [{ type: 'no_line_action' }, { type: 'no_territory_action' }];
  const time = '2026-01-01T00:00:00Z';
  const moves = [
    { type: 'place_ring', to: at(-2, 0), placementCount: 1 },
    { type: 'move_stack', from: at(-2, 0), to: at(0, 0) },
    ...finish,
    { type: 'place_ring', to: at(1, 2), placementCount: 1 },
    { type: 'move_stack', from: at(1, 2), to: at(2, 1) },
    ...finish,
    { type: 'skip_placement' },
    { type: 'move_stack', from: at(0, 0), to: at(0, -2) },
    ...finish,
  ].map((move, i) => {
    const player = i >= 4 && i < 8 ? 2 : 1;
    return {
      moveType: move.type,
      playerId: 'p' + player,
      playerName: 'P' + player,
      moveNumber: i + 1,
      timestamp: time,
      moveData: { ...move, player, moveNumber: i + 1 },
    };
  });
  const summary = {
    id,
    boardType,
    status: 'completed',
    maxPlayers: 2,
    playerCount: 2,
    moveCount: moves.length,
    createdAt: time,
  };
  const game = {
    ...summary,
    player1: { id: 'p1', username: 'P1' },
    player2: { id: 'p2', username: 'P2' },
    isRated: false,
    startedAt: time,
    endedAt: time,
    moves,
  };
  const history = {
    gameId: id,
    moves,
    totalMoves: moves.length,
    result: { reason: 'resignation', winner: 1 },
  };
  return { summary, game, history };
}

const square = recording('square8', 'a0000001-0000-4000-8000-000000000001');
const hex = recording('hex8', 'b0000002-0000-4000-8000-000000000002');
const recordings = [square, hex];
type Recording = ReturnType<typeof recording>;

async function openReplayPanel(page: Page, games = recordings) {
  // Install the account responses after sandbox setup. Keep the real API adapter,
  // replay reconstruction, controls and sandbox fork in the browser.
  await page.route('**/api/games/user/*', (route) =>
    route.fulfill({
      json: {
        success: true,
        data: {
          games: games.map(({ summary }) => summary),
          pagination: { limit: 100, offset: 0, total: games.length, hasMore: false },
        },
      },
    })
  );
  for (const { game, history } of games) {
    await page.route(`**/api/games/${game.id}`, (route) =>
      route.fulfill({ json: { success: true, data: { game } } })
    );
    await page.route(`**/api/games/${game.id}/history`, (route) =>
      route.fulfill({ json: { success: true, data: history } })
    );
  }

  await openGameTools(page);
  const panel = page.getByTestId('replay-panel');
  await expect(panel).toBeVisible();
  const listed = page.waitForResponse('**/api/games/user/*');
  await panel.getByRole('button', { name: /Game Replay/i }).click();
  expect((await listed).ok()).toBe(true);
  return panel;
}

function gameButton(panel: Locator, { summary }: Recording) {
  return panel.getByRole('button', { name: new RegExp(summary.id.slice(0, 8)) });
}

function cell(page: Page, board: Board, x: number, y: number) {
  const p = position(board, x, y);
  const z = board === 'hex8' ? `[data-z="${-x - y}"]` : '';
  return page.getByTestId('board-view').locator(`button[data-x="${p.x}"][data-y="${p.y}"]${z}`);
}

async function selectRecording(page: Page, entry: Recording) {
  const panel = await openReplayPanel(page);
  await gameButton(panel, entry).click();
  // The visual progress bar also has role slider.
  const slider = panel.locator('input[aria-label="Playback position"]');
  const fork = panel.getByRole('button', { name: 'Fork', exact: true });
  await expect(slider).toHaveValue('12');
  await expect(fork).toBeDisabled();
  await expect(cell(page, entry.summary.boardType, 0, 0)).toHaveAttribute(
    'aria-label',
    /Marker of player 1/
  );
  return { panel, slider, fork };
}

test.describe('Replay Panel E2E Tests', () => {
  test.setTimeout(90_000);

  test.beforeEach(async ({ page }) => {
    await registerAndLogin(page);
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
  });

  test('an empty account can expand and collapse the replay panel', async ({ page }) => {
    const panel = await openReplayPanel(page, []);
    const empty = panel.getByText(/No games found/i);
    await expect(empty).toBeVisible();
    await panel.getByRole('button', { name: /Game Replay/i }).click();
    await expect(empty).toBeHidden();
  });

  for (const entry of recordings) {
    const board = entry.summary.boardType;
    const other = entry === square ? hex : square;

    test(`${board} filter narrows the list and can be cleared`, async ({ page }) => {
      const panel = await openReplayPanel(page);
      const filter = panel.getByRole('combobox', { name: 'Filter by board type' });
      await expect(gameButton(panel, entry)).toBeVisible();
      await expect(gameButton(panel, other)).toBeVisible();
      await filter.selectOption(board);
      await expect(gameButton(panel, entry)).toBeVisible();
      await expect(gameButton(panel, other)).toHaveCount(0);
      await filter.selectOption('');
      await expect(gameButton(panel, other)).toBeVisible();
      await expect(gameButton(panel, entry)).toBeVisible();
    });

    test(`${board} playback starts at the end and steps in both directions`, async ({ page }) => {
      const { panel, slider } = await selectRecording(page, entry);
      const forward = panel.getByRole('button', { name: 'Step forward' });
      await expect(panel.getByRole('button', { name: 'Play', exact: true })).toBeEnabled();
      await expect(forward).toBeDisabled();
      await panel.getByRole('button', { name: 'Step backward' }).click();
      await expect(slider).toHaveValue('11');
      await expect(forward).toBeEnabled();
      await forward.click();
      await expect(slider).toHaveValue('12');
      await expect(forward).toBeDisabled();
    });

    for (const action of ['reselect', 'seek away and back'] as const) {
      test(`${board} pending fork at move 8 after ${action}`, async ({ page }) => {
        const { panel, slider, fork } = await selectRecording(page, entry);
        const eighth = panel.getByTitle(/^Move 8:/);
        await eighth.click();
        await expect(eighth).toHaveAttribute('aria-current', 'true');
        await expect(slider).toHaveValue('8');
        await expect(fork).toBeEnabled();
        const guide = page.getByTestId('turn-guide');
        const tools = page.getByTestId('sandbox-advanced-sidebar-panels');
        const live = tools.getByLabel('Move scrubber');
        await expect(guide).toContainText('Watching a replay');
        await expect(live).toHaveCount(0);
        const next = cell(page, board, 0, 2);

        // Hold only the decision-level probe, so a new seek can cancel it.
        const probes: Route[] = [];
        await page.route('**/sandbox/ai/ladder/health*', async (route) => {
          const params = new URL(route.request().url()).searchParams;
          if (!params.has('difficulty')) {
            await route.fulfill({ json: { tiers: [] } });
            return;
          }
          probes.push(route);
        });
        await fork.click();
        const cancel = page.getByRole('button', { name: 'Cancel check' });
        await expect(cancel).toBeEnabled();
        await expect.poll(() => probes.length).toBe(1);
        const params = new URL(probes[0].request().url()).searchParams;
        expect(params.get('boardType')).toBe(board);
        expect(params.get('numPlayers')).toBe('2');
        const difficulty = Number(params.get('difficulty'));
        expect(difficulty).toBeGreaterThan(0);

        if (action === 'seek away and back') {
          await panel.getByTitle(/^Move 9:/).click();
          await expect(slider).toHaveValue('9');
          await expect(next).toHaveAttribute('aria-label', /Empty cell/);
          await expect(cancel).toHaveCount(0);
        }
        await eighth.click();
        await expect(slider).toHaveValue('8');
        if (action === 'reselect') await expect(cancel).toBeEnabled();
        const tier = { board_type: board, num_players: 2, difficulty, availability: 'available' };
        await probes[0].fulfill({ json: { tiers: [tier] } });
        await expect(cancel).toHaveCount(0);

        if (action === 'seek away and back') {
          await expect(slider).toHaveValue('8');
          await expect(live).toHaveCount(0);
          await panel.getByRole('button', { name: 'Exit Replay' }).click();
          await expect(slider).toHaveCount(0);
          await expect(live).toHaveCount(0);
          await expect(cell(page, 'square8', 0, 0)).toHaveAttribute('aria-label', /Empty cell/);
        } else {
          await expect(slider).toHaveCount(0);
          await expect(live).toHaveValue('8');
          await expect(live).toHaveAttribute('max', '8');
          await expect(guide).not.toContainText('Watching a replay');
          await expect(guide).toHaveAttribute('data-phase', 'ring_placement');
          const center = cell(page, board, 0, 0);
          const opponent = cell(page, board, 2, 1);
          const ownStack = /Stack height 1, cap 1, player 1/;
          const otherStack = /Stack height 1, cap 1, player 2/;
          await expect(center).toHaveAttribute('aria-label', ownStack);
          await expect(opponent).toHaveAttribute('aria-label', otherStack);

          // Choose a different ninth action from the recording's skip.
          await expect(next).toHaveAttribute('aria-label', /Empty cell/);
          await next.click();
          await expect(next).toHaveAttribute('aria-label', ownStack);
          await expect(center).toHaveAttribute('aria-label', ownStack);
          await expect(opponent).toHaveAttribute('aria-label', otherStack);
          await expect(live).toHaveValue('9');
          await expect(live).toHaveAttribute('max', '9');
          await expect(slider).toHaveCount(0);
        }
        expect(probes).toHaveLength(1);
      });
    }
  }
});
