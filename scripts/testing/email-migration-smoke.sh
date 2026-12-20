#!/usr/bin/env bash
# Run on a developer machine with PostgreSQL binaries on PATH. Always use
# a new, private socket and cluster, even if the caller has a production URL.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/testing/private-postgres.sh
target=prisma/migrations/20261220122659_lowercase_emails/migration.sql
for sql in prisma/migrations/*/migration.sql; do
  [[ "$sql" != "$target" ]] || break
  db -f "$sql" >/dev/null
done
# Seed the password before migration so login checks the original credential.
export MIGRATION_TEST_PASSWORD="$(openssl rand -hex 24)Q!"
hash="$(node -p 'require("bcryptjs").hashSync(process.env.MIGRATION_TEST_PASSWORD,4)')"
db -v seedhash="$hash" <<'SQL'
INSERT INTO users (id,username,email,"passwordHash","updatedAt") VALUES
('one','alice',' Alice@Example.test ',:'seedhash',now()),
('two','bob','alice@example.test','other',now()),
('three','eve','EVE@example.test','preserved',now());
SQL
if db -f "$target" >"$root/clash" 2>&1; then
  echo "Collision unexpectedly accepted" >&2
  exit 1
fi
grep -q "Cannot lowercase emails: 1" "$root/clash"
[[ "$(db -c "SELECT string_agg(email, ',' ORDER BY id) FROM users")" == ' Alice@Example.test ,EVE@example.test,alice@example.test' ]]
echo "Collision refused before any account changed"
db -c "DELETE FROM users WHERE id='two'"
db -f "$target"
db -f "$target"
[[ "$(db -c "SELECT count(*) FROM users WHERE (id='one' AND email='alice@example.test' AND \"passwordHash\"='$hash') OR (id='three' AND email='eve@example.test' AND \"passwordHash\"='preserved')")" == 2 ]]
echo "Original IDs and hashes preserved. Repeat migration is a no-op"
node -r ts-node/register/transpile-only <<'JS'
const assert = require('node:assert/strict');
const request = require('supertest');
const express = require('express');
const { connectDatabase, disconnectDatabase } = require('./src/server/database/connection');
const auth = require('./src/server/routes/auth').default;
const { errorHandler } = require('./src/server/middleware/errorHandler');
async function check() {
  const db = await connectDatabase();
  const password = process.env.MIGRATION_TEST_PASSWORD;
  const [{ path }] = await db.$queryRaw`SELECT current_setting('unix_socket_directories') AS path`;
  assert.equal(path, process.env.PGHOST);
  const app = express();
  app.use(express.json(), auth, errorHandler);
  for (const email of ['alice@example.test', ' Alice@EXAMPLE.test ']) {
    const res = await request(app).post('/login').send({ email, password }).expect(200);
    assert.equal(res.body.data.user.id, 'one');
    assert.equal(res.body.data.user.email, 'alice@example.test');
    assert.ok(!('passwordHash' in res.body.data.user));
  }
  await request(app).post('/login').send({ email: 'alice@example.test', password: 'Wrong-Password1' }).expect(401);
  console.log('Migrated account passed both login formats and rejected the wrong password');
}
check().finally(disconnectDatabase).then(() => process.exit(0), err => { console.error(err); process.exit(1); });
JS
