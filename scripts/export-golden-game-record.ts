#!/usr/bin/env ts-node
/**
 * Export a single GameReplayDB game as a TypeScript GameRecord JSON fixture.
 *
 * Use the same completed, replay-verified AI games as the batch curator.
 * Choose a new .json or .jsonl output path. Existing files are never replaced.
 *
 * Usage (from repo root):
 *
 *   TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-golden-game-record.ts \
 *     --db <path-to-canonical-db> \
 *     --game-id 121f8003-b363-4be1-92f2-3fbb247c0772 \
 *     --output tests/fixtures/golden-games/golden_square8_2p_121f8.json
 */

import fs from 'fs';
import path from 'path';

import { gameRecordToJsonlLine } from '../src/shared/types/gameRecord';
import { SelfPlayGameService } from '../src/server/services/SelfPlayGameService';
import { verifiedSelfPlayRecord } from '../src/server/services/verifiedSelfPlayRecord';

interface CliArgs {
  dbPath: string;
  gameId: string;
  outputPath: string;
}

function printUsage(): void {
  // eslint-disable-next-line no-console
  console.log(
    [
      'Usage:',
      '  TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-golden-game-record.ts \\',
      '    --db <path/to/GameReplayDB.db> \\',
      '    --game-id <game_id> \\',
      '    --output tests/fixtures/golden-games/<name>.json',
      'Choose a new file. Existing fixtures and databases are never replaced.',
      '',
      'Example:',
      '  TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-golden-game-record.ts \\',
      '    --db <path-to-canonical-db> \\',
      '    --game-id 121f8003-b363-4be1-92f2-3fbb247c0772 \\',
      '    --output tests/fixtures/golden-games/golden_square8_2p_121f8.json',
    ].join('\n')
  );
}

function parseArgs(argv: string[]): CliArgs | null {
  let dbPath: string | undefined;
  let gameId: string | undefined;
  let outputPath: string | undefined;

  for (let i = 0; i < argv.length; i += 1) {
    const raw = argv[i];
    if (!raw.startsWith('--')) continue;

    const separator = raw.indexOf('=');
    const flag = separator < 0 ? raw : raw.slice(0, separator);
    const inlineValue = separator < 0 ? undefined : raw.slice(separator + 1);
    const next = argv[i + 1];
    const value = inlineValue ?? (next && !next.startsWith('--') ? next : undefined);

    switch (flag) {
      case '--db':
        if (!value) {
          console.error('Missing value for --db');
          return null;
        }
        dbPath = value;
        if (!inlineValue && next === value) i += 1;
        break;
      case '--game-id':
        if (!value) {
          console.error('Missing value for --game-id');
          return null;
        }
        gameId = value;
        if (!inlineValue && next === value) i += 1;
        break;
      case '--output':
        if (!value) {
          console.error('Missing value for --output');
          return null;
        }
        outputPath = value;
        if (!inlineValue && next === value) i += 1;
        break;
      default:
        console.warn(`Ignoring unknown flag: ${flag}`);
        if (!inlineValue && next && !next.startsWith('--')) {
          i += 1;
        }
    }
  }

  if (!dbPath || !gameId || !outputPath) {
    return null;
  }

  return { dbPath, gameId, outputPath };
}

export function exportGoldenGameRecord(argv: string[]): void {
  const args = parseArgs(argv);
  if (!args) {
    printUsage();
    throw new Error('Provide --db, --game-id and --output');
  }
  const dbPath = path.resolve(args.dbPath);
  const outputPath = path.resolve(args.outputPath);
  const service = new SelfPlayGameService();
  try {
    const detail = service.getGame(dbPath, args.gameId);
    if (!detail) throw new Error(`Game ${args.gameId} not found in DB ${dbPath}`);
    if (detail.completed === false || !detail.completedAt) {
      throw new Error('A golden game must be completed');
    }
    const final = service.getStateAtMove(dbPath, detail.gameId, detail.totalMoves, detail);
    const record = verifiedSelfPlayRecord(detail, final);
    record.metadata.tags.push(
      'golden_candidate',
      `db:${path.basename(dbPath)}`,
      `game_id:${detail.gameId}`
    );

    const contents = outputPath.endsWith('.jsonl')
      ? gameRecordToJsonlLine(record) + '\n'
      : JSON.stringify(record, null, 2);
    fs.mkdirSync(path.dirname(outputPath), { recursive: true });
    fs.writeFileSync(outputPath, contents, { encoding: 'utf-8', flag: 'wx' });
    // eslint-disable-next-line no-console
    console.log(
      `[export-golden-game-record] Wrote GameRecord fixture for game ${detail.gameId} from ${dbPath} -> ${outputPath}`
    );
  } finally {
    service.closeAll();
  }
}

if (require.main === module) {
  try {
    exportGoldenGameRecord(process.argv.slice(2));
  } catch (error) {
    console.error('[export-golden-game-record]', error instanceof Error ? error.message : error);
    process.exitCode = 1;
  }
}
