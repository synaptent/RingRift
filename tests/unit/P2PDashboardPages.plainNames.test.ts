/**
 * The two pages of the P2P program show the names they receive as plain text.
 * Every name in the made-up answers contains HTML and both kinds of quotes.
 */

import { readFileSync } from 'fs';
import path from 'path';

const ASSETS = path.join(__dirname, '../../ai-service/scripts/dashboard_assets');
const NAME = `<i class="made-up">n"x'y&amp;`;

const now = Math.floor(Date.now() / 1000);

const node = {
  node_id: NAME,
  role: NAME,
  version: NAME,
  host: NAME,
  port: NAME,
  reported_host: NAME,
  reported_port: NAME,
  status: 'online',
};

const job = {
  job_id: NAME,
  job_type: NAME,
  board_type: NAME,
  num_players: NAME,
  num_games: NAME,
};

const eloEntry = {
  rank: NAME,
  model_id: NAME,
  rating: 1600,
  win_rate: 50,
  wins: NAME,
  losses: NAME,
  draws: NAME,
  games_played: NAME,
  version: NAME,
};

const dashboardAnswers: Record<string, unknown> = {
  '/api/cluster/status': {
    ...node,
    leader_id: NAME,
    job_count: NAME,
    training_job_count: NAME,
    self: node,
    peers: [node, { ...node, status: NAME, version: 'other' }],
  },
  '/api/selfplay/stats': {
    total_selfplay_games: 1,
    by_board_type: { [NAME]: { total_games: NAME, nodes: [NAME] } },
    history: [],
  },
  '/sync/status': { pending_sync_requests: NAME },
  '/pipeline/status': { current_job: { job_id: NAME } },
  '/api/canonical/health': {
    summaries: [
      {
        path: NAME,
        summary: {
          db_stats: { games_total: NAME },
          canonical_history: { games_checked: NAME, non_canonical_games: NAME },
        },
      },
    ],
  },
  '/api/canonical/jobs': {
    jobs: [
      { ...job, status: 'running' },
      { ...job, status: NAME },
    ],
  },
  '/api/canonical/logs?local=1': { logs: [{ name: NAME }] },
  '/api/jobs?limit=50': {
    jobs: [
      { ...job, status: 'running' },
      { ...job, status: NAME },
    ],
  },
  '/git/status': {
    local_branch: NAME,
    local_commit: NAME,
    remote_commit: NAME,
    commits_behind: NAME,
  },
  '/api/elo/leaderboard': {
    success: true,
    configs: [NAME, 'square8_2p'],
    leaderboards: { [NAME]: [eloEntry], square8_2p: [eloEntry] },
  },
  '/api/training/status': {
    daemon: { pid: NAME, current_cycle: NAME, running: true },
    nnue: { state: NAME, models: [NAME], last_gate_result: NAME },
    cmaes: { state: NAME, profiles: [NAME], generations: NAME },
    promotion: {
      runtime_overrides: { [NAME]: { model_id: NAME } },
      recent_promotions: [{ type: NAME, model_id: NAME, config: NAME, timestamp: now }],
    },
  },
};

const work = {
  work_id: NAME,
  work_type: NAME,
  priority: NAME,
  config: { board_type: NAME, num_players: NAME },
  claimed_by: NAME,
  status: NAME,
  depends_on: [NAME],
};

const workQueueAnswers: Record<string, unknown> = {
  '/work/status': {
    is_leader: true,
    leader_id: NAME,
    pending: [work],
    running: [work],
    by_type: { [NAME]: NAME },
  },
  '/work/history?limit=20': { history: [work] },
};

type Page = { document: Document; posts: string[]; close: () => void };

/** Open a page in a frame, let its script run, and answer its requests with made-up data. */
async function openPage(file: string, answer: (url: string) => unknown): Promise<Page> {
  const posts: string[] = [];
  const stored = new Map<string, string>();
  const frame = document.body.appendChild(document.createElement('iframe'));
  const page = frame.contentWindow as Window & typeof globalThis;
  Object.defineProperty(page, 'localStorage', {
    value: {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => stored.set(key, value),
    },
  });
  page.confirm = () => true;
  page.fetch = (async (url: string, init?: RequestInit) => {
    if (init?.method === 'POST') posts.push(url);
    return { ok: true, status: 200, statusText: '', json: async () => answer(url) ?? {} };
  }) as unknown as typeof fetch;
  page.document.write(readFileSync(path.join(ASSETS, file), 'utf-8'));
  page.document.close();
  await new Promise((resolve) => setTimeout(resolve, 50));
  return { document: page.document, posts, close: () => frame.remove() };
}

const textOf = (page: Page, id: string) => page.document.getElementById(id)?.textContent ?? '';

describe('pages of the P2P program', () => {
  let page: Page;
  afterEach(() => page.close());

  it('dashboard.html shows every name as plain text', async () => {
    page = await openPage('dashboard.html', (url) => dashboardAnswers[url]);

    expect(page.document.querySelectorAll('.made-up')).toHaveLength(0);
    for (const id of [
      'subtitle',
      'overview',
      'nodesBody',
      'selfplayBody',
      'eloConfigSelect',
      'eloBody',
      'canonHealthBody',
      'canonJobsBody',
      'canonLogFileSelect',
      'jobsBody',
      'gitBox',
      'trainingDaemon',
      'trainingNnue',
      'trainingCmaes',
      'trainingPromotionsBody',
    ]) {
      expect([id, textOf(page, id)]).toEqual([id, expect.stringContaining('<i class="made-up">n')]);
    }
    expect(textOf(page, 'nodesBody')).toContain(NAME);
    expect(page.document.querySelector('#eloBody [title]')?.getAttribute('title')).toBe(NAME);
    // The page's own markup still works.
    expect(page.document.querySelector('#nodesBody td .pill.good')?.textContent).toBe('self');
    expect(textOf(page, 'nodesBody')).not.toContain('class="pill');
  });

  it('the buttons of dashboard.html still send the exact job name', async () => {
    page = await openPage('dashboard.html', (url) => dashboardAnswers[url]);

    page.document.querySelector<HTMLButtonElement>('#jobsBody button')?.click();
    page.document.querySelector<HTMLButtonElement>('#canonJobsBody button.danger')?.click();

    const name = encodeURIComponent(NAME);
    expect(page.posts).toEqual([`/api/jobs/${name}/cancel`, `/api/canonical/jobs/${name}/cancel`]);
  });

  it('dashboard.html shows error messages as plain text', async () => {
    const failed = { success: false, error: NAME };
    const needed = ['/api/cluster/status', '/api/selfplay/stats'];
    page = await openPage('dashboard.html', (url) =>
      needed.includes(url) ? dashboardAnswers[url] : failed
    );

    expect(page.document.querySelectorAll('.made-up')).toHaveLength(0);
    for (const id of ['eloBody', 'canonHealthBody', 'canonJobsBody', 'jobsBody']) {
      expect(textOf(page, id)).toBe(NAME);
    }
  });

  it('work_queue_dashboard.html shows every name as plain text', async () => {
    page = await openPage('work_queue_dashboard.html', (url) => workQueueAnswers[url]);

    expect(page.document.querySelectorAll('.made-up')).toHaveLength(0);
    for (const id of [
      'pendingList',
      'runningList',
      'nodeAssignments',
      'byTypeStats',
      'historyList',
    ]) {
      expect([id, textOf(page, id)]).toEqual([id, expect.stringContaining(NAME)]);
    }
    expect(page.document.querySelector('#pendingList [title]')?.getAttribute('title')).toBe(NAME);
    expect(page.document.querySelectorAll('#runningList th')).toHaveLength(7);
  });
});
