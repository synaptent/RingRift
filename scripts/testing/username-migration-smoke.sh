#!/usr/bin/env bash
# Usernames that differ only in capital letters, against a real database: the
# migration with names that already clash, then sign-up and renaming. Needs the
# PostgreSQL binaries on PATH and always uses a new, private cluster.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/testing/private-postgres.sh
target=prisma/migrations/20261226191500_username_ignoring_case/migration.sql
for sql in prisma/migrations/*/migration.sql; do
  [[ "$sql" != "$target" ]] || break
  db -f "$sql" >/dev/null
done
db <<'SQL'
INSERT INTO users (id,username,email,"passwordHash","createdAt","updatedAt") VALUES
('younger','alice','1@example.test','x','2026-02-01',now()),
('older','Alice','2@example.test','x','2026-01-01',now()),
('single','bob','3@example.test','x','2026-01-01',now()),
('reserved','admin','4@example.test','x','2026-01-01',now()),
('underscore','a_b','5@example.test','x','2026-01-01',now());
SQL
db -f "$target"
[[ "$(db -c "SELECT string_agg(username, ',' ORDER BY id) FROM users")" == 'Alice,admin,bob,a_b,alice' ]]
[[ "$(db -c "SELECT indexdef FROM pg_indexes WHERE indexname='users_username_ignoring_case_key'")" == *"'younger'"* ]]
echo "Names that already clash stay, only the younger account is left out of the index"
export RATE_LIMIT_AUTH_REGISTER_POINTS=1000
node -r ts-node/register/transpile-only <<'JS'
const assert = require('node:assert/strict');
const request = require('supertest');
const express = require('express');
const { connectDatabase, disconnectDatabase } = require('./src/server/database/connection');
const auth = require('./src/server/routes/auth').default;
const users = require('./src/server/routes/user').default;
const { errorHandler } = require('./src/server/middleware/errorHandler');
async function check() {
  const db = await connectDatabase();
  const [{ path }] = await db.$queryRaw`SELECT current_setting('unix_socket_directories') AS path`;
  assert.equal(path, process.env.PGHOST);
  const app = express();
  app.use(express.json(), auth);
  app.use('/as/:id', (req, _res, next) => { req.user = { id: req.params.id }; next(); }, users);
  app.use(errorHandler);
  let n = 0;
  const signUp = (username) =>
    request(app).post('/register').send({
      email: `new${n++}@example.test`, username, password: 'Made-up-1', confirmPassword: 'Made-up-1',
    }).then((res) => res.status);
  const rename = (id, username) =>
    request(app).put(`/as/${id}/profile`).send({ username }).then((res) => res.status);
  for (const [name, status] of [['ALICE', 409], ['Bob', 409], ['A_B', 409], ['axb', 201], ['Admin', 400], ['a-d_min', 400]])
    assert.equal(await signUp(name), status, name);
  for (const [id, name, status] of [
    ['younger', 'alice', 200], ['older', 'Alice', 200], ['reserved', 'admin', 200], ['reserved', 'Admin', 400],
    ['single', 'aLiCe', 409], ['single', 'Moderator', 400], ['single', 'BOB', 200],
  ]) assert.equal(await rename(id, name), status, `${id} to ${name}`);
  console.log('Sign-up and renaming refuse clashing and reserved names, names people have stay');
  const together = await Promise.all(['Carol', 'carol', 'CAROL', 'caRol'].map(signUp));
  assert.deepEqual(together.sort(), [201, 409, 409, 409]);
  await assert.rejects(db.user.update({ where: { id: 'single' }, data: { username: 'CAROL' } }), { code: 'P2002' });
  console.log('Of four sign-ups at the same moment one gets the name, and the database itself refuses the rest');
}
check().finally(disconnectDatabase).then(() => process.exit(0), (err) => { console.error(err); process.exit(1); });
JS
