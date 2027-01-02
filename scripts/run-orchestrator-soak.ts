#!/usr/bin/env ts-node
/* eslint-disable no-console */
/**
 * Orchestrator soak & invariant harness.
 *
 * Runs many random self-play games against the shared TS orchestrator via the
 * backend GameEngine and checks basic safety/correctness invariants. One game
 * is played by `utils/soakGame.ts`. Produces a machine-readable JSON
 * summary suitable for local inspection or CI/monitoring ingestion.
 *
 * Extended features:
 * - Vector-seeded games via --vectorBundle CLI option
 * - Vector family tracking for targeted scenario coverage
 * - Enhanced error diagnostics with vector context
 * - Verbose mode for phase transition logging
 */

import fs from 'fs';
import path from 'path';

import type { BoardType } from '../src/shared/types/game';
import { SeededRNG } from '../src/shared/utils/rng';
import type { SerializedGameState } from '../src/shared/engine/contracts/serialization';
import { VectorAwareSoakProgressReporter } from './utils/progressReporter';
import {
  createBackendHost,
  createBackendHostFromVectorState,
  disposeBackendHost,
  playSoakGame,
  vectorLoadFailure,
  type GameRunResult,
  type HostMode,
  type InvariantViolation,
  type PlayOptions,
  type SoakGame,
} from './utils/soakGame';

type HarnessMode = 'backend';

type SoakProfileId = 'ci-short' | 'local-deep' | 'extended-vectors-short';

// ═══════════════════════════════════════════════════════════════════════════
// Vector Bundle Types
// ═══════════════════════════════════════════════════════════════════════════

interface VectorBundleInfo {
  version: string;
  generated: string;
  count: number;
  categories: string[];
  vectors: ContractVector[];
}

interface ContractVector {
  id: string;
  version: string;
  category: string;
  description: string;
  tags: string[];
  source: string;
  createdAt: string;
  input: {
    state: SerializedGameState;
    move: unknown;
  };
  expectedOutput: {
    status: string;
    assertions: Record<string, unknown>;
  };
}

interface VectorFamilyStats {
  family: string;
  bundlePath: string;
  vectorCount: number;
  gamesRun: number;
  gamesCompleted: number;
  invariantViolations: number;
  maxTurnsReached: number;
  violationsById: Record<string, number>;
}

interface SoakProfile {
  id: SoakProfileId;
  description: string;
  boardTypes: BoardType[];
  gamesPerBoard: number;
  maxTurns: number;
  /**
   * Root RNG seed used to derive per-game seeds. Given the same profile +
   * randomSeed, the soak run is fully deterministic.
   */
  randomSeed: number;
}

interface SoakConfig {
  /**
   * Optional named profile controlling default board types, gamesPerBoard,
   * maxTurns, and randomSeed. CLI flags can still override these values.
   *
   * Supported profile ids:
   * - "ci-short"   – CI-safe multi-board short soak.
   * - "local-deep" – deeper multi-board soak for local or scheduled runs.
   * - "extended-vectors-short" – vector-seeded soak for extended contract vectors.
   */
  profile?: SoakProfileId;
  boardTypes: BoardType[];
  gamesPerBoard: number;
  maxTurns: number;
  randomSeed: number;
  mode: HarnessMode;
  outputPath: string;
  /**
   * When true, the harness will exit with a non-zero status code if any
   * invariant violations are detected. This is useful when wiring the
   * script into automated test runners or CI gates.
   */
  failOnViolation: boolean;
  /**
   * When true, the harness forces RINGRIFT_TRACE_DEBUG=1 for the duration
   * of the run so that strict S-invariant and elimination bookkeeping logs
   * from GameEngine/TurnEngineAdapter are emitted without requiring callers
   * to remember the environment flag.
   */
  enableTraceDebug: boolean;
  /**
   * When true, enables verbose logging of phase transitions and assertion
   * checks during soak runs. Useful for debugging parity issues.
   */
  verbose: boolean;
  /**
   * List of vector bundle paths to load for vector-seeded games.
   * When non-empty, games are seeded from vector initial states.
   */
  vectorBundles: string[];
  /**
   * Number of games to run per vector (default: 1).
   * When > 1, runs multiple games from the same initial state with different RNG seeds.
   */
  gamesPerVector: number;
}

const SOAK_PROFILES: Record<SoakProfileId, SoakProfile> = {
  'ci-short': {
    id: 'ci-short',
    description:
      'CI short profile: multi-board (square8, square19, hexagonal) with modest gamesPerBoard and bounded maxTurns.',
    boardTypes: ['square8', 'square19', 'hexagonal'],
    gamesPerBoard: 5,
    maxTurns: 300,
    randomSeed: 123456789,
  },
  'local-deep': {
    id: 'local-deep',
    description:
      'Local deep profile: multi-board coverage with more games per board and higher maxTurns, intended for manual or scheduled runs.',
    boardTypes: ['square8', 'square19', 'hexagonal'],
    gamesPerBoard: 20,
    maxTurns: 400,
    randomSeed: 987654321,
  },
  'extended-vectors-short': {
    id: 'extended-vectors-short',
    description:
      'Extended vectors profile: runs games seeded from all v2 extended contract vector bundles.',
    boardTypes: [], // Not used for vector-seeded games
    gamesPerBoard: 0, // Not used for vector-seeded games
    maxTurns: 200,
    randomSeed: 555666777,
  },
};

interface BucketStats {
  boardType: BoardType;
  hostMode: HostMode;
  gameCount: number;
  completedCount: number;
  maxTurnsCount: number;
  invariantViolationCount: number;
  turnCounts: number[];
  /**
   * Per-violation-id counts within this (boardType, hostMode) bucket. This
   * provides invariant-level visibility without changing the existing
   * aggregated fields.
   */
  invariantViolationsById: Record<string, number>;
}

interface ParsedArgs {
  [key: string]: string | string[] | boolean | undefined;
}

function parseArgs(argv: string[]): SoakConfig {
  const args: ParsedArgs = {};
  const vectorBundles: string[] = [];

  for (let i = 2; i < argv.length; i += 1) {
    const raw = argv[i];
    if (!raw.startsWith('--')) {
      continue;
    }
    const eqIndex = raw.indexOf('=');
    let key: string;
    let value: string | boolean | undefined;
    if (eqIndex !== -1) {
      key = raw.slice(2, eqIndex);
      value = raw.slice(eqIndex + 1);
    } else {
      key = raw.slice(2);
      const next = argv[i + 1];
      if (next && !next.startsWith('--')) {
        value = next;
        i += 1;
      } else {
        value = true;
      }
    }

    // Handle multiple --vectorBundle flags
    if (key === 'vectorBundle' && typeof value === 'string') {
      vectorBundles.push(value);
    } else {
      args[key] = value;
    }
  }

  const profileArg = args.profile as string | undefined;
  let profileId: SoakProfileId | undefined;
  if (profileArg) {
    if (profileArg in SOAK_PROFILES) {
      profileId = profileArg as SoakProfileId;
    } else {
      console.warn(
        `Unknown orchestrator soak profile "${profileArg}". Falling back to explicit CLI arguments.`
      );
    }
  }
  const profile = profileId ? SOAK_PROFILES[profileId] : undefined;

  const boardTypesArg =
    (args.boardTypes as string | undefined) ??
    (profile ? profile.boardTypes.join(',') : 'square8,square19,hexagonal');
  const boardTypes = boardTypesArg
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0) as BoardType[];

  const gamesPerBoardRaw =
    args.gamesPerBoard !== undefined
      ? Number(args.gamesPerBoard)
      : profile
        ? profile.gamesPerBoard
        : 50;
  const maxTurnsRaw =
    args.maxTurns !== undefined ? Number(args.maxTurns) : profile ? profile.maxTurns : 500;
  const randomSeedRaw =
    args.randomSeed !== undefined
      ? Number(args.randomSeed)
      : profile
        ? profile.randomSeed
        : Date.now() & 0x7fffffff;

  const mode: HarnessMode = 'backend';
  const outputPath =
    (args.outputPath as string | undefined) ?? 'results/orchestrator_soak_summary.json';

  const failOnViolation =
    args.failOnViolation === true ||
    args.failOnViolation === 'true' ||
    args.failOnInvariantViolation === true ||
    args.failOnInvariantViolation === 'true';

  const enableTraceDebug =
    args.debug === true ||
    args.debug === 'true' ||
    args.traceDebug === true ||
    args.traceDebug === 'true';

  const verbose = args.verbose === true || args.verbose === 'true' || enableTraceDebug;

  const gamesPerVectorRaw = args.gamesPerVector !== undefined ? Number(args.gamesPerVector) : 1;

  const gamesPerBoard =
    Number.isFinite(gamesPerBoardRaw) && gamesPerBoardRaw > 0 ? gamesPerBoardRaw : 50;
  const maxTurns = Number.isFinite(maxTurnsRaw) && maxTurnsRaw > 0 ? maxTurnsRaw : 500;
  const randomSeed = Number.isFinite(randomSeedRaw) ? randomSeedRaw : Date.now() & 0x7fffffff;
  const gamesPerVector =
    Number.isFinite(gamesPerVectorRaw) && gamesPerVectorRaw > 0 ? gamesPerVectorRaw : 1;

  const config: SoakConfig = {
    boardTypes,
    gamesPerBoard,
    maxTurns,
    randomSeed,
    mode,
    outputPath,
    failOnViolation,
    enableTraceDebug,
    verbose,
    vectorBundles,
    gamesPerVector,
  };

  if (profileId) {
    config.profile = profileId;
  }

  return config;
}

// ═══════════════════════════════════════════════════════════════════════════
// Vector Bundle Loading
// ═══════════════════════════════════════════════════════════════════════════

function loadVectorBundle(bundlePath: string): VectorBundleInfo {
  const absolutePath = path.resolve(bundlePath);
  if (!fs.existsSync(absolutePath)) {
    throw new Error(`Vector bundle not found: ${absolutePath}`);
  }
  const content = fs.readFileSync(absolutePath, 'utf8');
  return JSON.parse(content) as VectorBundleInfo;
}

function extractFamilyFromPath(bundlePath: string): string {
  const basename = path.basename(bundlePath, '.vectors.json');
  return basename;
}

function computeLengthStats(turnCounts: number[]): {
  min: number;
  max: number;
  median: number;
  p95: number;
} {
  if (turnCounts.length === 0) {
    return { min: 0, max: 0, median: 0, p95: 0 };
  }
  const sorted = [...turnCounts].sort((a, b) => a - b);
  const min = sorted[0];
  const max = sorted[sorted.length - 1];
  const median = sorted[Math.floor(sorted.length / 2)];
  const p95Index = Math.floor(0.95 * (sorted.length - 1));
  const p95 = sorted[p95Index];
  return { min, max, median, p95 };
}

/** Collects the results of all games. */
class SoakTally {
  private static readonly MAX_VIOLATION_TRACES = 50;

  readonly buckets = new Map<string, BucketStats>();
  readonly families = new Map<string, VectorFamilyStats>();
  readonly violations: InvariantViolation[] = [];
  readonly violationsById: Record<string, number> = {};
  readonly victoryDistribution: Record<string, number> = {
    elimination: 0,
    territory: 0,
    timeout: 0,
    unknown: 0,
    incomplete: 0,
  };

  family(family: string, bundlePath: string, vectorCount: number): VectorFamilyStats {
    let stats = this.families.get(family);
    if (!stats) {
      stats = {
        family,
        bundlePath,
        vectorCount,
        gamesRun: 0,
        gamesCompleted: 0,
        invariantViolations: 0,
        maxTurnsReached: 0,
        violationsById: {},
      };
      this.families.set(family, stats);
    }
    return stats;
  }

  record(result: GameRunResult, family?: VectorFamilyStats): void {
    const violations = result.invariantViolations;
    countById(this.violationsById, violations);
    this.violations.push(
      ...violations.slice(0, SoakTally.MAX_VIOLATION_TRACES - this.violations.length)
    );

    if (result.victoryType) {
      this.victoryDistribution[result.victoryType] += 1;
    } else if (!result.completed) {
      this.victoryDistribution.incomplete += 1;
    }

    const bucket = this.bucketOf(result);
    bucket.gameCount += 1;
    bucket.turnCounts.push(result.turns);
    bucket.completedCount += result.completed ? 1 : 0;
    bucket.maxTurnsCount += result.hitMaxTurns ? 1 : 0;
    bucket.invariantViolationCount += violations.length;
    countById(bucket.invariantViolationsById, violations);

    if (family) {
      family.gamesRun += 1;
      family.gamesCompleted += result.completed ? 1 : 0;
      family.maxTurnsReached += result.hitMaxTurns ? 1 : 0;
      family.invariantViolations += violations.length;
      countById(family.violationsById, violations);
    }
  }

  private bucketOf({ boardType, hostMode }: GameRunResult): BucketStats {
    const key = `${boardType}:${hostMode}`;
    let bucket = this.buckets.get(key);
    if (!bucket) {
      bucket = {
        boardType,
        hostMode,
        gameCount: 0,
        completedCount: 0,
        maxTurnsCount: 0,
        invariantViolationCount: 0,
        turnCounts: [],
        invariantViolationsById: {},
      };
      this.buckets.set(key, bucket);
    }
    return bucket;
  }
}

function countById(counts: Record<string, number>, violations: InvariantViolation[]): void {
  for (const { id } of violations) {
    counts[id] = (counts[id] ?? 0) + 1;
  }
}

/** What all games of one soak run share. */
interface SoakRun {
  config: SoakConfig;
  rng: SeededRNG;
  progress: VectorAwareSoakProgressReporter;
  tally: SoakTally;
  play: PlayOptions;
}

async function playBoardGame(game: SoakGame, options: PlayOptions): Promise<GameRunResult> {
  const engine = createBackendHost(game.gameId, game.boardType, game.seed);
  const result = await playSoakGame(engine, game, options);
  disposeBackendHost(engine);
  return result;
}

async function playVectorGame(
  game: SoakGame,
  start: SerializedGameState,
  options: PlayOptions
): Promise<GameRunResult> {
  let engine: ReturnType<typeof createBackendHostFromVectorState>;
  try {
    engine = createBackendHostFromVectorState(game.gameId, start, game.seed);
  } catch (err) {
    return vectorLoadFailure(game, err);
  }
  options.log(
    `Starting vector-seeded game: ${game.vector?.id} (${game.vector?.family}), seed=${game.seed}`
  );
  const result = await playSoakGame(engine, game, options);
  disposeBackendHost(engine);
  return result;
}

/** Plays one game with progress output and records its result. */
async function runGame(
  { progress, tally }: SoakRun,
  activity: string,
  play: () => Promise<GameRunResult>,
  family?: VectorFamilyStats
): Promise<void> {
  const startTime = Date.now();
  progress.setActivity(activity);
  progress.check();

  const result = await play();
  tally.record(result, family);

  progress.recordGame({
    moves: result.turns,
    durationMs: Date.now() - startTime,
    ...(family && { vectorFamily: family.family }),
  });
}

/** Random games from the empty board, on every chosen board. */
async function runBoardGames(run: SoakRun): Promise<void> {
  const { config, rng } = run;
  for (const boardType of config.boardTypes) {
    for (let gameIndex = 0; gameIndex < config.gamesPerBoard; gameIndex += 1) {
      const seed = rng.nextInt(1, 0x7fffffff);
      const gameId = `soak-${boardType}-${config.mode}-${gameIndex}`;
      await runGame(
        run,
        `Running ${boardType} game ${gameIndex + 1}/${config.gamesPerBoard} (seed=${seed})`,
        () => playBoardGame({ gameId, boardType, gameIndex, seed }, run.play)
      );
    }
  }
}

/** Random games from the position of every contract vector in the chosen bundles. */
async function runVectorGames(run: SoakRun): Promise<void> {
  const { config, rng, tally, progress } = run;
  console.log(`Running in VECTOR-SEEDED mode with ${config.vectorBundles.length} bundle(s)`);
  console.log('');

  for (const bundlePath of config.vectorBundles) {
    let vectors: ContractVector[];
    try {
      ({ vectors } = loadVectorBundle(bundlePath));
    } catch (err) {
      console.error(`Failed to load vector bundle ${bundlePath}: ${err}`);
      continue;
    }

    const family = extractFamilyFromPath(bundlePath);
    console.log(`Processing family: ${family} (${vectors.length} vectors)`);
    const familyStats = tally.family(family, bundlePath, vectors.length);
    progress.setCurrentFamily(family);

    for (const vector of vectors) {
      const start = vector.input.state;
      for (let gameIndex = 0; gameIndex < config.gamesPerVector; gameIndex += 1) {
        const seed = rng.nextInt(1, 0x7fffffff);
        const game: SoakGame = {
          gameId: `soak-vector-${vector.id}-${gameIndex}`,
          boardType: start.board.type as BoardType,
          gameIndex,
          seed,
          vector: { id: vector.id, family },
        };
        await runGame(
          run,
          `[${family}] Vector ${vector.id} game ${gameIndex + 1}/${config.gamesPerVector} (seed=${seed})`,
          () => playVectorGame(game, start, run.play),
          familyStats
        );
      }
    }
  }
}

function countPlannedGames(config: SoakConfig): number {
  if (config.vectorBundles.length === 0) {
    return config.boardTypes.length * config.gamesPerBoard;
  }
  let vectors = 0;
  for (const bundlePath of config.vectorBundles) {
    try {
      vectors += loadVectorBundle(bundlePath).vectors.length;
    } catch (err) {
      console.error(`Warning: Failed to load vector bundle ${bundlePath}: ${err}`);
    }
  }
  return vectors * config.gamesPerVector;
}

function buildSummary(config: SoakConfig, tally: SoakTally) {
  const buckets = Array.from(tally.buckets.values()).map((bucket) => ({
    boardType: bucket.boardType,
    hostMode: bucket.hostMode,
    totalGames: bucket.gameCount,
    completedGames: bucket.completedCount,
    maxTurnsGames: bucket.maxTurnsCount,
    invariantViolations: bucket.invariantViolationCount,
    invariantViolationsById: bucket.invariantViolationsById,
    gameLength: computeLengthStats(bucket.turnCounts),
  }));
  const total = (count: (bucket: (typeof buckets)[number]) => number) =>
    buckets.reduce((sum, bucket) => sum + count(bucket), 0);

  return {
    timestamp: new Date().toISOString(),
    config: {
      ...config,
      isVectorMode: config.vectorBundles.length > 0,
    },
    overall: {
      totalGames: total((b) => b.totalGames),
      completedGames: total((b) => b.completedGames),
      maxTurnsGames: total((b) => b.maxTurnsGames),
      invariantViolations: total((b) => b.invariantViolations),
      invariantViolationsById: tally.violationsById,
      victoryDistribution: tally.victoryDistribution,
    },
    buckets,
    vectorFamilyStats: Array.from(tally.families.values()),
    violations: tally.violations,
  };
}

/** Writes the violations to their own file and prints the first five. */
function reportViolations(violations: InvariantViolation[], summaryPath: string): void {
  const diagnosticsPath = summaryPath.replace('.json', '_violation_diagnostics.json');
  const diagnostics = violations.map((v) => ({
    violationId: v.id,
    message: v.message,
    vectorId: v.vectorId,
    vectorFamily: v.vectorFamily,
    gameId: v.gameId,
    turnIndex: v.turnIndex,
    seed: v.seed,
    phase: v.currentPhase,
    player: v.currentPlayer,
    gameStatus: v.gameStatus,
    sInvariant: v.sInvariant,
    sBeforeTurn: v.sBeforeTurn,
    stateSnapshot: v.stateSnapshot,
    movesTail: v.movesTail,
  }));
  fs.writeFileSync(diagnosticsPath, JSON.stringify(diagnostics, null, 2), 'utf8');
  console.log(`Violation diagnostics written to: ${diagnosticsPath}`);

  console.log('');
  console.log('Invariant violations detected during orchestrator soak:');
  const preview = violations.slice(0, 5);
  for (const v of preview) {
    console.log(
      `- [${v.id}] board=${v.boardType} host=${v.hostMode} game=${v.gameId} ` +
        `turn=${v.turnIndex} S=${v.sInvariant} status=${v.gameStatus} :: ${v.message}`
    );
  }
  if (violations.length > preview.length) {
    console.log(
      `  (+ ${violations.length - preview.length} additional violation(s) in summary JSON)`
    );
  }
}

function printTotals({ overall, vectorFamilyStats }: ReturnType<typeof buildSummary>): void {
  console.log('');
  console.log('Soak run complete.');
  console.log(
    `Total games=${overall.totalGames}, completed=${overall.completedGames}, maxTurns=${overall.maxTurnsGames}, invariantViolations=${overall.invariantViolations}`
  );

  if (vectorFamilyStats.length > 0) {
    console.log('');
    console.log('Vector Family Summary:');
    for (const stats of vectorFamilyStats) {
      console.log(
        `  ${stats.family}: vectors=${stats.vectorCount}, games=${stats.gamesRun}, completed=${stats.gamesCompleted}, violations=${stats.invariantViolations}, maxTurns=${stats.maxTurnsReached}`
      );
    }
  }

  console.log('');
  console.log('Victory Distribution:');
  for (const [type, count] of Object.entries(overall.victoryDistribution)) {
    if (count > 0) {
      console.log(`  ${type}: ${count}`);
    }
  }
}

async function run(): Promise<void> {
  const config = parseArgs(process.argv);

  if (config.enableTraceDebug && !process.env.RINGRIFT_TRACE_DEBUG) {
    console.log('Enabling RINGRIFT_TRACE_DEBUG=1 for orchestrator soak run (--debug).');
    process.env.RINGRIFT_TRACE_DEBUG = '1';
  }

  console.log('Orchestrator soak harness starting with config:');
  console.log(JSON.stringify(config, null, 2));
  console.log('');

  const tally = new SoakTally();
  const progress = new VectorAwareSoakProgressReporter({
    totalGames: countPlannedGames(config),
    reportIntervalSec: 10,
    contextLabel: `orchestrator_soak_${config.profile ?? 'custom'}`,
  });
  const soakRun: SoakRun = {
    config,
    rng: new SeededRNG(config.randomSeed),
    progress,
    tally,
    play: {
      maxTurns: config.maxTurns,
      onTurn: () => progress.check(),
      log: (message) => {
        if (config.verbose) console.log(`[VERBOSE] ${message}`);
      },
    },
  };

  if (config.vectorBundles.length > 0) {
    await runVectorGames(soakRun);
  } else {
    await runBoardGames(soakRun);
  }
  progress.finish();

  const summary = buildSummary(config, tally);
  const outputPath = path.resolve(config.outputPath);
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  if (tally.violations.length > 0) {
    reportViolations(tally.violations, config.outputPath);
  }
  fs.writeFileSync(outputPath, JSON.stringify(summary, null, 2), 'utf8');

  printTotals(summary);
  console.log('');
  console.log(`Summary written to: ${outputPath}`);

  if (config.failOnViolation && summary.overall.invariantViolations > 0) {
    console.log('Failing with non-zero exit code due to invariant violations.');
    process.exitCode = 1;
  }
}

run().catch((err) => {
  console.error('Fatal error in orchestrator soak harness:', err);
  process.exitCode = 1;
});
