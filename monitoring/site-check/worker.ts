/** Cloudflare calls this on the schedule in wrangler.toml. A Worker's main file may only
 * export handlers, so everything else is in check.ts. */
import { check, type Env } from './check';

const MONTHLY_TEST = '0 15 1 * *';

export default {
  async scheduled(event: { cron: string }, env: Env): Promise<void> {
    if (event.cron !== MONTHLY_TEST) return check(env);
    await env.MAIL.send({
      to: env.ALERT_TO,
      from: env.ALERT_FROM,
      subject: 'RingRift site check: monthly test',
      text: 'The site check is running and its messages arrive. Nothing to do.',
    });
  },
};
