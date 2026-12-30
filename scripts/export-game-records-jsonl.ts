#!/usr/bin/env ts-node
/**
 * Export completed Game records from Postgres as JSONL GameRecord lines.
 * Choose a new output path. Existing files are never replaced.
 *
 * This is the TS/Node companion to the Python-side training exporters:
 * it lets you pull canonical GameRecord JSONL directly from the online
 * games database for use in analysis or training pipelines.
 *
 * Usage:
 *   TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-game-records-jsonl.ts \\
 *     --output data/game_records.jsonl
 *
 *   # Filter by board type
 *   TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-game-records-jsonl.ts \\
 *     --output data/square8_records.jsonl --board-type square8
 */

import fs from 'fs';
import path from 'path';
import { pipeline } from 'node:stream/promises';

import { BoardType } from '@prisma/client';

import {
  gameRecordRepository,
  type GameRecordFilter,
} from '../src/server/services/GameRecordRepository';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';

export interface CliArgs {
  output?: string;
  boardType?: BoardType;
  limit?: number;
  ratedOnly?: boolean;
  since?: Date;
  until?: Date;
}

function printUsage(): void {
  process.stdout.write(
    [
      `Usage: export-game-records-jsonl.ts [--output <new path>] [--board-type ${Object.values(BoardType).join('|')}]`,
      '                                      [--limit <n>] [--rated-only] [--since <iso>] [--until <iso>]',
      '',
      'Examples:',
      '  # Basic export with default output location',
      '  TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-game-records-jsonl.ts',
      '',
      '  # Filter by board type and rated games only',
      '  TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/export-game-records-jsonl.ts \\',
      '    --output data/square8_rated.jsonl --board-type square8 --rated-only --limit 100',
    ].join('\n') + '\n'
  );
}

export function parseArgs(argv: string[]): CliArgs | null {
  const args: CliArgs = { ratedOnly: false };
  for (let i = 2; i < argv.length; i++) {
    const raw = argv[i];
    const separator = raw.indexOf('=');
    const flag = separator < 0 ? raw : raw.slice(0, separator);
    let value = separator < 0 ? undefined : raw.slice(separator + 1);
    const next = argv[i + 1];
    if (value === undefined && next !== undefined && !next.startsWith('--')) {
      value = next;
      i++;
    }

    if (flag === '--rated-only') {
      if (value === undefined || value === 'true' || value === '1') args.ratedOnly = true;
      else if (value === 'false' || value === '0') args.ratedOnly = false;
      else {
        console.error('Expected true, false, 1 or 0 for --rated-only');
        return null;
      }
      continue;
    }
    if (!value) {
      console.error(`Missing value for ${flag}`);
      return null;
    }

    switch (flag) {
      case '--output':
        args.output = value;
        break;
      case '--board-type':
        if (!Object.hasOwn(BoardType, value)) {
          console.error(`Invalid --board-type value: ${value}`);
          return null;
        }
        args.boardType = BoardType[value as keyof typeof BoardType];
        break;
      case '--limit': {
        const limit = Number(value);
        if (!/^\d+$/.test(value) || !Number.isSafeInteger(limit) || limit < 1) {
          console.error(`Invalid --limit value: ${value}`);
          return null;
        }
        args.limit = limit;
        break;
      }
      case '--since':
      case '--until': {
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) {
          console.error(`Invalid ${flag} datetime: ${value}`);
          return null;
        }
        if (flag === '--since') args.since = date;
        else args.until = date;
        break;
      }
      default:
        console.error(`Unknown argument: ${flag}`);
        return null;
    }
  }
  if (args.since && args.until && args.since > args.until) {
    console.error('--since must not be later than --until');
    return null;
  }
  return args;
}

function buildDefaultOutputPath(): string {
  const iso = new Date().toISOString();
  const timestamp = iso.replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  const relative = path.join('results', 'game-records', `game_records_${timestamp}.jsonl`);
  return path.join(process.cwd(), relative);
}

export function resolveOutputPath(output: string | undefined): string {
  const resolved = output ?? buildDefaultOutputPath();
  return path.isAbsolute(resolved) ? resolved : path.join(process.cwd(), resolved);
}

export function buildFilterFromCliArgs(args: CliArgs): GameRecordFilter {
  const filter: GameRecordFilter = {};
  if (args.boardType) {
    filter.boardType = args.boardType;
  }
  if (args.ratedOnly) {
    filter.isRated = true;
  }
  if (typeof args.limit === 'number') {
    filter.limit = args.limit;
  }
  if (args.since) {
    filter.fromDate = args.since;
  }
  if (args.until) {
    filter.toDate = args.until;
  }
  return filter;
}

export async function runExport(filter: GameRecordFilter, outputPath: string): Promise<number> {
  const outputDir = path.dirname(outputPath);
  fs.mkdirSync(outputDir, { recursive: true });

  if (fs.lstatSync(outputPath, { throwIfNoEntry: false })) {
    throw new Error(`Choose a new output path. Already exists: ${outputPath}`);
  }

  let count = 0;
  async function* lines() {
    for await (const line of gameRecordRepository.exportAsJsonl(filter)) {
      yield line + '\n';
      count++;
    }
  }

  // A late replay validation error must not leave a partial training file.
  // Publish the completed file without replacing a concurrent writer.
  const scratch = fs.mkdtempSync(path.join(outputDir, '.game-records-'));
  const staged = path.join(scratch, 'records.jsonl');
  try {
    await pipeline(lines(), fs.createWriteStream(staged, { flags: 'wx' }));
    fs.linkSync(staged, outputPath);
    return count;
  } finally {
    fs.rmSync(scratch, { recursive: true, force: true });
  }
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv);
  if (!args) {
    printUsage();
    process.exitCode = 1;
    return;
  }

  const outputPath = resolveOutputPath(args.output);
  const filter = buildFilterFromCliArgs(args);

  process.stdout.write(
    `[export-game-records-jsonl] Exporting game records to ${outputPath}` +
      `${filter.boardType ? ` (boardType=${filter.boardType})` : ''}` +
      `${filter.isRated ? ' [rated-only]' : ''}` +
      `${filter.limit ? ` [limit=${filter.limit}]` : ''}` +
      `${filter.fromDate ? ` [since=${filter.fromDate.toISOString()}]` : ''}` +
      `${filter.toDate ? ` [until=${filter.toDate.toISOString()}]` : ''}...\n`
  );

  try {
    await connectDatabase();
  } catch (err) {
    console.error('[export-game-records-jsonl] Failed to connect to database:', err);
    process.exitCode = 1;
    return;
  }

  try {
    const count = await runExport(filter, outputPath);
    process.stdout.write(
      `[export-game-records-jsonl] Done. Wrote ${count} record(s) to ${outputPath}.\n`
    );
  } finally {
    await disconnectDatabase().catch(() => undefined);
  }
}

if (require.main === module) {
  main().catch((err) => {
    console.error('[export-game-records-jsonl] Fatal error:', err);
    process.exitCode = 1;
  });
}
