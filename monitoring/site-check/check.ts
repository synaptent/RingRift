/**
 * One check of the public site: an email when it stops answering, another when it
 * answers again. See README.md.
 */
export interface Env {
  /** Address of the site, without a slash at the end. */
  SITE: string;
  /** Sender, an address of the site's own domain. */
  ALERT_FROM: string;
  /** Receiver. A Worker secret, never in the repository. */
  ALERT_TO: string;
  /** Remembers what was last reported. */
  STATE: {
    get(key: string): Promise<string | null>;
    put(key: string, value: string): Promise<void>;
    delete(key: string): Promise<void>;
  };
  MAIL: {
    send(mail: { to: string; from: string; subject: string; text: string }): Promise<unknown>;
  };
}

type State = 'up' | 'partly' | 'down';
interface Look {
  state: State;
  reason: string;
}
interface Report {
  state: State;
  since: number;
  mailed: number;
}

const LOOKS = 3;
const BETWEEN_LOOKS_MS = 60_000;
const TIMEOUT_MS = 15_000;
const REMIND_MS = 24 * 60 * 60_000;

const get = (url: string) =>
  fetch(url, {
    cache: 'no-store',
    headers: { 'user-agent': 'site-check' },
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });

/** One look at the start page and at the server's own report about its parts. */
export async function look(site: string): Promise<Look> {
  try {
    const page = await get(`${site}/`);
    const html = await page.text();
    if (!page.ok) return { state: 'down', reason: `The start page answers with ${page.status}.` };
    if (!html.includes('id="root"')) return { state: 'down', reason: 'The start page is empty.' };

    const ready = await get(`${site}/ready`);
    if (!ready.ok) {
      await ready.body?.cancel();
      return { state: 'down', reason: `The server says it isn't ready (${ready.status}).` };
    }
    const { status } = (await ready.json()) as { status?: string };
    if (status === 'healthy') return { state: 'up', reason: '' };
    return {
      state: 'partly',
      reason: 'The site answers, but a part of it does not, most likely the computer players.',
    };
  } catch (error) {
    return { state: 'down', reason: `No answer (${(error as Error).name}).` };
  }
}

const SUBJECT: Record<State, string> = {
  up: 'RingRift works again',
  partly: 'RingRift works only partly',
  down: 'RingRift does not answer',
};

const pause = () => new Promise((resolve) => setTimeout(resolve, BETWEEN_LOOKS_MS));

export async function check(env: Env, now = Date.now): Promise<void> {
  const saved = await env.STATE.get('report');
  const last = saved ? (JSON.parse(saved) as Report) : undefined;
  let seen = await look(env.SITE);

  const changed = seen.state !== (last?.state ?? 'up');
  if (changed) {
    // A short break, such as an update, isn't worth a message: all looks must agree
    // on whether there is trouble. The last one says how bad it is.
    const good = seen.state === 'up';
    for (let i = 1; i < LOOKS; i++) {
      await pause();
      seen = await look(env.SITE);
      if ((seen.state === 'up') !== good) return;
    }
    if (seen.state === last?.state) return;
  } else if (!last || now() - last.mailed < REMIND_MS) {
    return;
  }

  const time = now();
  const since = last?.since ?? time;
  const text = [
    seen.reason || 'The site and its parts answer normally.',
    last && `Trouble first reported: ${new Date(since).toUTCString()}.`,
    `${env.SITE}, ${new Date(time).toUTCString()}`,
  ];
  // Mail first: if it fails, nothing is stored and the next run tries again.
  await env.MAIL.send({
    to: env.ALERT_TO,
    from: env.ALERT_FROM,
    subject: SUBJECT[seen.state],
    text: text.filter(Boolean).join('\n'),
  });
  if (seen.state === 'up') await env.STATE.delete('report');
  else {
    const report: Report = { state: seen.state, since, mailed: time };
    await env.STATE.put('report', JSON.stringify(report));
  }
}
