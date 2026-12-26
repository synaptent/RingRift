# Site check

A small program that looks at the public site from outside the server and sends an email when
it stops answering. It is a Cloudflare Worker called `site-check`, so it keeps running when the
server is down. Merging a change here does nothing by itself, only `npx wrangler deploy` does.

- Every five minutes it opens the start page and `/ready`.
- A change counts only if three looks, one minute apart, agree. A short break, such as an
  update, sends nothing.
- One email when the site stops answering or a part of it is missing, a reminder after 24
  hours, one email when all is well again. On the first of each month a test email.
- The receiver's address is a Worker secret and never belongs in this repository.

## Setting it up again

Only with the owner's agreement. `wrangler.toml` holds the id of the storage in use.

1. Turn on Email Routing for the domain in Cloudflare and confirm the receiver as a
   destination address.
2. In this folder: `npx wrangler login`, then `npx wrangler kv namespace create STATE`, and put
   the printed id in `wrangler.toml`.
3. `npx wrangler deploy`, then `npx wrangler secret put ALERT_TO`.

Switching off: `npx wrangler delete`.

## Trying it locally

`npx wrangler dev --test-scheduled --var SITE:http://localhost:3000 --var ALERT_TO:me@example.test`,
then open `http://localhost:8787/__scheduled?cron=*/5+*+*+*+*`. Emails are written to a file
and not sent.
