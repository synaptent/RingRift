#!/usr/bin/env ts-node
/**
 * Curate Golden Game Fixtures
 *
 * Extracts completed games from selfplay databases, replays them through the
 * FSM-enabled TypeScript engine, and exports them as GameRecord JSON files
 * for use in golden replay tests. Inspect up to 100 games with a winner per DB.
 * A rejected game does not consume a slot. Both modes report failures with
 * exit code 1 even when other candidates succeed.
 *
 * Usage:
 *   TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/curate-golden-fixtures.ts
 *
 * Options:
 *   --db <path>           Path to a specific selfplay database
 *   --limit <n>           Maximum verified games per category (default: 3)
 *   --output <dir>        Output directory (default: tests/fixtures/golden-games)
 *   --dry-run             List games that would be curated without writing files
 *   --categories <list>   Comma-separated list of categories to curate
 */

import * as fs from 'fs';
import * as path from 'path';
import { parseArgs } from 'node:util';
import { SelfPlayGameService } from '../src/server/services/SelfPlayGameService';
import type { SelfPlayGameDetail } from '../src/server/services/SelfPlayGameService';
import type { GameRecord } from '../src/shared/types/gameRecord';
import { verifiedSelfPlayRecord } from '../src/server/services/verifiedSelfPlayRecord';

const CATEGORIES = [
  'basic_placement',
  'movement',
  'captures',
  'chain_captures',
  'line_formation',
  'territory',
  'elimination',
  'full_game',
] as const;
type GoldenCategory = (typeof CATEGORIES)[number];

interface CliArgs {
  dbPath: string | undefined;
  limit: number;
  outputDir: string;
  dryRun: boolean;
  categories: readonly GoldenCategory[];
}

function readOptions(argv: string[]): CliArgs {
  const { values } = parseArgs({
    args: argv,
    options: {
      db: { type: 'string' },
      output: { type: 'string', default: 'tests/fixtures/golden-games' },
      'dry-run': { type: 'boolean', default: false },
      categories: { type: 'string' },
      limit: { type: 'string', default: '3' },
    },
  });
  const limit = Number(values.limit);
  if (!/^\d+$/.test(values.limit) || !Number.isSafeInteger(limit) || limit < 1)
    throw new Error('--limit requires a positive integer');
  if (values.db === '' || !values.output) throw new Error('Empty database or output path');
  const categories = values.categories?.split(',').map((name) => name.trim()) ?? CATEGORIES;
  if (!categories.every((name): name is GoldenCategory => CATEGORIES.some((c) => c === name)))
    throw new Error('Unknown golden fixture category');
  return {
    dbPath: values.db,
    limit,
    outputDir: values.output,
    dryRun: values['dry-run'],
    categories,
  };
}

/**
 * Categorize a game based on its move patterns
 */
function categorizeGame(detail: SelfPlayGameDetail): GoldenCategory[] {
  const categories: GoldenCategory[] = [];
  const moveTypes = detail.moves.map((m) => m.moveType);

  // Check for specific move patterns
  const hasPlacement = moveTypes.some((t) => t === 'place_ring');
  const hasMovement = moveTypes.some((t) => t === 'move_stack');
  const hasCapture = moveTypes.some(
    (t) => t === 'overtaking_capture' || t === 'continue_capture_segment'
  );
  const hasChainCapture = moveTypes.some((t) => t === 'continue_capture_segment');
  const hasLine = moveTypes.some((t) => t === 'process_line' || t === 'choose_line_option');
  const hasTerritory = moveTypes.some(
    (t) => t === 'choose_territory_option' || t === 'eliminate_rings_from_stack'
  );

  // Basic placement: games with only placement and simple movement
  if (hasPlacement && !hasCapture && !hasLine && !hasTerritory && detail.moves.length <= 20) {
    categories.push('basic_placement');
  }

  // Movement: games with movement but no complex mechanics
  if (hasMovement && !hasCapture && !hasLine && !hasTerritory) {
    categories.push('movement');
  }

  // Captures: games with captures
  if (hasCapture && !hasChainCapture) {
    categories.push('captures');
  }

  // Chain captures: games with chain captures
  if (hasChainCapture) {
    categories.push('chain_captures');
  }

  // Line formation: games with line processing
  if (hasLine) {
    categories.push('line_formation');
  }

  // Territory: games with territory processing
  if (hasTerritory) {
    categories.push('territory');
  }

  // Elimination: games that ended with a player having no rings
  const eliminationMoves = moveTypes.filter(
    (t) => t === 'eliminate_rings_from_stack' || t === 'forced_elimination'
  );
  if (eliminationMoves.length > 0) {
    categories.push('elimination');
  }

  // Full game: completed games with winner
  if (detail.winner !== null && detail.completedAt !== null) {
    categories.push('full_game');
  }

  return categories;
}

function saveFixture(
  record: GameRecord,
  category: GoldenCategory,
  args: CliArgs,
  filenames: Set<string>
): void {
  const filename = `${category}_${record.boardType}_${record.numPlayers}p_${record.id.slice(0, 8)}.json`;
  const outputPath = path.resolve(args.outputDir, filename);
  // The legacy filename uses only the first eight characters of an ID.
  // Check collisions within this batch even when preview creates no files.
  if (filenames.has(filename)) throw new Error(`Duplicate output name ${filename}`);
  const content = JSON.stringify(record, null, 2);
  if (fs.existsSync(outputPath)) {
    if (fs.readFileSync(outputPath, 'utf8').trim() !== content) {
      throw new Error(`Refused to overwrite a different record at ${filename}`);
    }
  } else if (!args.dryRun) {
    fs.mkdirSync(args.outputDir, { recursive: true });
    fs.writeFileSync(outputPath, content, { flag: 'wx' });
  }
  filenames.add(filename);
  console.debug(`[curate] ${args.dryRun ? 'Would curate' : 'Verified'} ${filename} (${record.id})`);
}

function curate(args: CliArgs, service: SelfPlayGameService): number {
  const dbPaths = args.dbPath
    ? [path.resolve(args.dbPath)]
    : service.listDatabases(process.cwd()).map((db) => db.path);
  const counts = new Map<GoldenCategory, number>();
  for (const category of args.categories) counts.set(category, 0);
  const selected = new Set<string>();
  const filenames = new Set<string>();
  const full = () => [...counts.values()].every((count) => count >= args.limit);
  let failed = 0;

  for (const dbPath of dbPaths) {
    if (full()) break;
    console.debug(`[curate] Searching ${path.basename(dbPath)}...`);
    try {
      const games = service.listGames(dbPath, { hasWinner: true, limit: 100 });
      for (const { gameId } of games) {
        if (full()) break;
        if (selected.has(gameId)) continue;
        try {
          const detail = service.getGame(dbPath, gameId);
          if (!detail) throw new Error('Missing recording');
          const categories = categorizeGame(detail);
          const matches = [...counts].filter(
            ([category, count]) => categories.includes(category) && count < args.limit
          );
          const [first] = matches;
          if (!first) continue;
          const [fileCategory] = first;
          if (detail.completed === false) throw new Error('Unfinished game');
          const state = service.getStateAtMove(dbPath, gameId, detail.totalMoves, detail);
          const record = verifiedSelfPlayRecord(detail, state);
          record.metadata.tags.push('golden', 'fsm-canonical');

          // One file covers all matching categories. Use the first requested
          // one in its name, and spend the slots only after successful replay
          // and output checks. A bad row must not hide the next candidate.
          saveFixture(record, fileCategory, args, filenames);
          selected.add(gameId);
          for (const [category, count] of matches) counts.set(category, count + 1);
        } catch (error) {
          failed++;
          console.error(`[curate] Rejected ${gameId}`, error);
        }
      }
    } catch (error) {
      failed++;
      console.error(`[curate] Error searching ${dbPath}:`, error);
    }
  }

  for (const [category, count] of counts) console.debug(`  ${category}: ${count} game(s)`);
  console.debug(
    `[curate] ${args.dryRun ? 'Dry run' : 'Curation complete'}: ${selected.size} games, ${failed} failed`
  );
  return failed > 0 || (!args.dryRun && !selected.size) ? 1 : 0;
}

export function curateGoldenFixtures(argv: string[]): number {
  const args = readOptions(argv);
  const service = new SelfPlayGameService();
  try {
    return curate(args, service);
  } finally {
    service.closeAll();
  }
}

if (require.main === module) {
  try {
    process.exitCode = curateGoldenFixtures(process.argv.slice(2));
  } catch (error) {
    console.error('[curate] Fatal error:', error);
    process.exitCode = 1;
  }
}
