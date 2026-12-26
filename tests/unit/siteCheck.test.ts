import { check, look, type Env } from '../../monitoring/site-check/check';
import worker from '../../monitoring/site-check/worker';

const HOUR = 60 * 60_000;
// jsdom has no Response; these are the parts the check reads
const reply = (body: string, status = 200) =>
  ({
    ok: status < 300,
    status,
    text: async () => body,
    json: async () => JSON.parse(body),
  }) as Response;
const page = () => reply('<div id="root"></div>');
const ready = (status: string) => reply(JSON.stringify({ status }));

/** How each look goes; the last entry repeats. */
let looks: Array<'up' | 'partly' | 'down' | 'silent'>;
let lookCount: number;
const mails: Array<{ subject: string; to: string; text: string }> = [];
const stored = new Map<string, string>();
let mailWorks: boolean;
let time: number;

const env: Env = {
  SITE: 'https://site.test',
  ALERT_FROM: 'from@site.test',
  ALERT_TO: 'to@example.test',
  STATE: {
    get: async (key) => stored.get(key) ?? null,
    put: async (key, value) => void stored.set(key, value),
    delete: async (key) => void stored.delete(key),
  },
  MAIL: {
    send: async (mail) => {
      if (!mailWorks) throw new Error('mail');
      mails.push(mail);
    },
  },
};

const run = async (...next: typeof looks) => {
  looks = next;
  lookCount = 0;
  mails.length = 0;
  const done = check(env, () => time);
  // Observe the outcome at once, so a rejection isn't reported as unhandled
  const outcome = done.then(
    () => 'done',
    () => 'failed'
  );
  await jest.advanceTimersByTimeAsync(5 * 60_000);
  expect(await outcome).toBe(mailWorks ? 'done' : 'failed');
  return mails.map((m) => m.subject);
};

beforeEach(() => {
  jest.useFakeTimers();
  // Not in jsdom either
  AbortSignal.timeout = () => new AbortController().signal;
  stored.clear();
  mailWorks = true;
  time = 1_000 * HOUR;
  global.fetch = jest.fn(async (url: string) => {
    if (String(url).endsWith('/')) lookCount++;
    const now = looks[Math.min(lookCount, looks.length) - 1];
    if (now === 'silent') throw new TypeError('no route');
    if (now === 'down') return reply('', 502);
    return String(url).endsWith('/') ? page() : ready(now === 'up' ? 'healthy' : 'degraded');
  }) as never;
});

afterEach(() => jest.useRealTimers());

describe('site check', () => {
  it('says nothing and looks once while all is well', async () => {
    expect(await run('up')).toEqual([]);
    expect(lookCount).toBe(1);
  });

  it.each(['down', 'silent'] as const)('reports a site that is %s once', async (how) => {
    expect(await run(how)).toEqual(['RingRift does not answer']);
    expect(lookCount).toBe(3);
    expect(mails[0].to).toBe('to@example.test');
    expect(await run(how)).toEqual([]);
  });

  it('says nothing about a short break', async () => {
    expect(await run('down', 'up')).toEqual([]);
    expect(await run('down', 'down', 'up')).toEqual([]);
    expect(stored.size).toBe(0);
  });

  it('reports the end of the trouble once, and not for a single good answer', async () => {
    await run('down');
    expect(await run('up', 'down')).toEqual([]);
    expect(await run('up')).toEqual(['RingRift works again']);
    expect(await run('up')).toEqual([]);
  });

  it('tells a missing part from a missing site', async () => {
    expect(await run('partly')).toEqual(['RingRift works only partly']);
    expect(await run('down')).toEqual(['RingRift does not answer']);
  });

  it('reports trouble that looks different each time', async () => {
    expect(await run('partly', 'silent', 'partly')).toEqual(['RingRift works only partly']);
    expect(await run('down', 'partly')).toEqual([]);
  });

  it('reminds once a day', async () => {
    await run('down');
    time += 23 * HOUR;
    expect(await run('down')).toEqual([]);
    time += 2 * HOUR;
    expect(await run('down')).toEqual(['RingRift does not answer']);
    expect(await run('down')).toEqual([]);
  });

  it('tries again when the message could not be sent', async () => {
    mailWorks = false;
    await run('down');
    mailWorks = true;
    expect(await run('down')).toEqual(['RingRift does not answer']);
  });

  it('takes an empty page or an unready server for a missing site', async () => {
    jest.mocked(fetch).mockResolvedValueOnce(reply('<html></html>'));
    expect((await look(env.SITE)).state).toBe('down');
    jest
      .mocked(fetch)
      .mockResolvedValueOnce(page())
      .mockResolvedValueOnce(reply('{"status":"unhealthy"}', 503));
    expect((await look(env.SITE)).state).toBe('down');
  });

  it('sends a test message once a month without looking at the site', async () => {
    mails.length = 0;
    await worker.scheduled({ cron: '0 15 1 * *' }, env);
    expect(mails.map((m) => m.subject)).toEqual(['RingRift site check: monthly test']);
    expect(fetch).not.toHaveBeenCalled();
  });
});
