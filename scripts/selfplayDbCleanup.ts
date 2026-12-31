/** Common CLI for offline self-play database cleanup. */
import Database from 'better-sqlite3';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { pathToFileURL } from 'node:url';

function* databases(dir: string, depth = 7): Generator<string> {
  if (!depth || !fs.existsSync(dir)) return;
  let entries: fs.Dirent[];
  try {
    if (fs.realpathSync(dir) !== dir) {
      console.warn('Skipping linked directory', dir);
      return;
    }
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch (error) {
    console.warn('Skipping unreadable directory', dir, error);
    return;
  }
  for (const entry of entries) {
    const file = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* databases(file, depth - 1);
    else if (entry.isFile() && entry.name.endsWith('.db')) yield file;
  }
}

function offlineFile(file: string) {
  const stat = fs.lstatSync(file, { bigint: true });
  // Never ignore a pending transaction or remove a writer's sidecars.
  if (
    !stat.isFile() ||
    stat.nlink !== 1n ||
    ['-wal', '-shm', '-journal'].some((suffix) =>
      fs.lstatSync(file + suffix, { throwIfNoEntry: false })
    )
  ) {
    throw new Error('Linked file or SQLite sidecar present');
  }
  return stat;
}

type Inspect = (db: Database.Database) => string | undefined;

function inspectFile(file: string, inspect: Inspect): string | undefined {
  // A plain readonly connection can create -wal and -shm even on a closed DB.
  const uri = pathToFileURL(file);
  uri.search = 'mode=ro&immutable=1';
  const db = new Database(uri.href, { readonly: true });
  try {
    const games = db
      .prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='games' COLLATE NOCASE")
      .get();
    if (!games) throw new Error('Missing games table');
    return inspect(db);
  } finally {
    db.close();
  }
}

export function runCleanup(kind: 'bad' | 'empty', inspect: Inspect): void {
  const tool = `cleanup-${kind}-selfplay-dbs`;
  const args = process.argv.slice(2);
  const usage = `Usage: ${tool}.ts [--dry-run | --delete]\nPreview by default. Use --delete only on offline, backed-up databases. Removes entire matching files.`;
  if (
    args.length > 1 ||
    (args.length && !['--dry-run', '--delete', '--help', '-h'].includes(args[0]))
  ) {
    console.error(usage);
    process.exitCode = 2;
    return;
  }
  if (args[0] === '--help' || args[0] === '-h') {
    process.stdout.write(usage + '\n');
    return;
  }

  const remove = args[0] === '--delete';
  // better-sqlite3 reads this when its native binding opens the first connection.
  process.env.SQLITE_USE_URI = '1';
  let matches = 0;
  let removed = 0;
  for (const root of ['data/games', 'ai-service/logs/cmaes', 'ai-service/data/games']) {
    for (const file of databases(path.resolve(root))) {
      try {
        const before = offlineFile(file);
        const reason = inspectFile(file, inspect);
        if (!reason) continue;
        matches++;
        process.stdout.write(`[${tool}] ${file} (${reason})\n`);
        if (!remove) continue;
        const now = offlineFile(file);
        if (
          before.dev !== now.dev ||
          before.ino !== now.ino ||
          before.ctimeNs !== now.ctimeNs ||
          before.size !== now.size
        ) {
          throw new Error('Database changed during inspection');
        }
        fs.unlinkSync(file);
        removed++;
      } catch (error) {
        console.warn(
          `[${tool}] Skipping ${file}`,
          error instanceof Error ? error.message : String(error)
        );
      }
    }
  }
  const result = remove ? `Removed ${removed}.` : 'Dry run only. Use --delete to remove them.';
  process.stdout.write(`[${tool}] ${matches} matching database(s). ${result}\n`);
  if (remove && removed !== matches) process.exitCode = 1;
}
