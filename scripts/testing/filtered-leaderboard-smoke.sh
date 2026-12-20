#!/usr/bin/env bash
# Exercise actual PostgreSQL enums, NULLs, joins, counts and pagination.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/testing/private-postgres.sh
for sql in prisma/migrations/*/migration.sql; do db -f "$sql" >/dev/null; done
db <<'SQL'
INSERT INTO users (id,username,email,"passwordHash",rating,"isActive","updatedAt")
SELECT id,id,id || '@example.test','unused',rating,active,now()
FROM (VALUES ('a',1700,true),('b',1700,true),('c',1600,true),
             ('d',1500,true),('off',1900,false),('other',1800,true)) AS u(id,rating,active);
INSERT INTO games (id,"boardType","maxPlayers","timeControl","isRated",status,
                   "player1Id","player2Id","player3Id","player4Id","winnerId","endedAt","updatedAt")
VALUES ('g1','hex8',4,'{}',true,'completed','b','a','c','d','d',now(),now()),
       ('g2','hex8',2,'{}',true,'finished','off','b',NULL,NULL,'off',now(),now()),
       ('g3','hex8',2,'{}',true,'finished','a','c',NULL,NULL,NULL,NULL,now()),
       ('g4','hex8',2,'{}',true,'finished','b','c',NULL,NULL,'c',now()-interval '9 days',now()),
       ('g5','hex8',2,'{}',false,'completed','a','other',NULL,NULL,'other',now(),now()),
       ('g6','hex8',2,'{}',true,'active','other','b',NULL,NULL,NULL,NULL,now()),
       ('g7','square8',2,'{}',true,'finished','a','other',NULL,NULL,'other',now(),now());
SQL
node -r ts-node/register/transpile-only <<'JS'
const assert = require('node:assert/strict');
const { connectDatabase, disconnectDatabase } = require('./src/server/database/connection');
const { filteredLeaderboard } = require('./src/server/services/filteredLeaderboard');
async function test() {
  const db = await connectDatabase();
  const [{ path }] = await db.$queryRaw`SELECT current_setting('unix_socket_directories') AS path`;
  assert.equal(path, process.env.PGHOST);
  const page = {boardType:'hex8', limit:50, offset:0};
  const result = await filteredLeaderboard(db, page);
  assert.equal(result.total, 4);
  assert.deepEqual(result.users.map(p => [p.id, p.gamesPlayed, p.gamesWon, p.winRate, p.rank]), [
    ['a',2,0,0,1], ['b',3,0,0,2], ['c',3,1,33.33,3], ['d',1,1,100,4]
  ]);
  const second = await filteredLeaderboard(db, {...page, limit:1, offset:1});
  assert.deepEqual(second, {users:[result.users[1]], total:4});
  const week = new Date(Date.now()-7*86400000);
  const recent = await filteredLeaderboard(db, page, week);
  assert.deepEqual(recent.users.map(p => [p.id, p.gamesPlayed]), [['a',1],['b',2],['c',1],['d',1]]);
  assert.equal((await filteredLeaderboard(db, {...page,boardType:'all'}, week)).total,5);
  assert.deepEqual(await filteredLeaderboard(db, {...page,offset:4}), {total:4,users:[]});
  assert.deepEqual(await filteredLeaderboard(db, {...page,boardType:'square19'}), {total:0,users:[]});
  console.log('Filtered leaderboard passed on a private migrated PostgreSQL database');
}
test().finally(disconnectDatabase).then(() => process.exit(0), err => { console.error(err); process.exit(1); });
JS
