/**
 * Preview self-play databases with an empty games table. This command used to
 * delete on import or with any arguments, including --dry-run. Deletion now
 * requires --delete alone. Stop writers and back up matching files first.
 *
 * TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/cleanup-empty-selfplay-dbs.ts [--dry-run | --delete]
 */
import { runCleanup } from './selfplayDbCleanup';

if (require.main === module) {
  runCleanup('empty', (db) =>
    db.prepare('SELECT 1 FROM games LIMIT 1').get() ? undefined : 'games table exists with 0 rows'
  );
}
