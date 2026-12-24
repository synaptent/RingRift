// The AWS SES client's shared packages publish separate browser builds. Jest's
// jsdom environment would pick those for server-only code, and they are either
// untranspiled ESM or lack the Node functions. Map every such subpath to the
// Node build, which is what the real server loads.
const sesClientPath = require.resolve('@aws-sdk/client-ses');
const awsNodeBuilds = Object.fromEntries(
  ['@aws-sdk/core', '@smithy/core'].flatMap((pkg) => {
    const resolve = (id) => require.resolve(id, { paths: [sesClientPath] });
    const { exports: subpaths } = require(resolve(`${pkg}/package.json`));
    return Object.keys(subpaths)
      .filter((subpath) => subpaths[subpath].browser)
      .map((subpath) => [`^${pkg}${subpath.slice(1)}$`, resolve(`${pkg}${subpath.slice(1)}`)]);
  })
);

/** @type {import('jest').Config} */

// =============================================================================
// TEST PROFILE SEPARATION (P0-TEST-001)
// =============================================================================
// Heavy Jest test suites that cause CI failures (OOM, RangeError: Invalid string
// length, Jest worker crashes) are separated into a "diagnostics" profile.
//
// CORE PROFILE (`npm run test:core`):
//   - Fast, reliable tests for PR gates
//   - Excludes heavy combinatorial/enumeration suites
//   - Should complete in under 5 minutes without OOM
//
// DIAGNOSTICS PROFILE (`npm run test:diagnostics`):
//   - Heavy suites that exhaustively enumerate state spaces
//   - Run nightly or manually, not on every PR
//
// HEAVY SUITES (excluded from core, included in diagnostics):
//   - ClientSandboxEngine.territoryDecisionPhases.MoveDriven.test.ts
//       Enumerates/simulates large decision-phase state spaces for territory coverage.
//       Can trigger heap pressure and longer runtimes.
//
//   - MovementCaptureParity.RuleEngine_vs_Sandbox.test.ts
//       Parity sweep across backend vs sandbox movement/capture enumeration.
//       Slow on larger boards; keep as on-demand diagnostics.
//
//   - GameSession.setup.branchCoverage.test.ts
//       Imports full server GameSession module tree (~3.7GB heap for compilation).
//       Causes OOM when scheduled in the same worker as other heavy suites.
//
// REFACTORED (now CI-safe, included in core):
//   - captureSequenceEnumeration.test.ts
//       Was: Exhaustively enumerates capture sequences across 150 random boards.
//       Now: Uses 10 deterministic test cases + 4 bounded random tests (max 2 targets).
//       Refactored to use bounded complexity with strict limits (MAX_CHAIN_DEPTH=4,
//       MAX_SEQUENCES_PER_CASE=50). Total runtime: ~1.4 seconds.
//
// To run core tests (CI default):  npm run test:core
// To run heavy diagnostics:        npm run test:diagnostics
// To run everything (local dev):   npm run test
//
// =============================================================================
// DIAGNOSING STUCK JEST WORKERS
// =============================================================================
// Common causes of Jest worker processes hanging indefinitely:
//
// 1. UNRESOLVED PROMISES / OPEN HANDLES
//    - setTimeout/setInterval not cleared in afterEach/afterAll
//    - WebSocket/HTTP connections not closed
//    - Database connections left open
//    - Event listeners not removed
//    Diagnose: npm run test:debug-hangs (uses --detectOpenHandles)
//
// 2. INFINITE LOOPS IN TEST SETUP/TEARDOWN
//    - beforeAll/afterAll that never resolve
//    - Circular imports causing module resolution hangs
//    - Mock implementations with infinite recursion
//
// 3. MEMORY PRESSURE / OOM
//    - Large state space enumeration tests
//    - Memory leaks in test fixtures
//    - Too many parallel workers on constrained systems
//    Mitigate: --workerIdleMemoryLimit=512MB kills bloated workers
//
// 4. EXTERNAL SERVICE DEPENDENCIES
//    - Tests waiting for unreachable services
//    - Missing mock for network calls
//    - DNS resolution hangs
//
// SAFEGUARDS IN PLACE:
//   - testTimeout: 30s per test (30min for coverage runs)
//   - --forceExit: Kill Jest when tests complete even if handles remain
//   - --workerIdleMemoryLimit=512MB: Kill workers exceeding memory
//   - timeout 30m wrapper: System-level kill for entire test run
//
// =============================================================================

 // Heavy diagnostic suite patterns (excluded from test:core, run by test:diagnostics)
const HEAVY_DIAGNOSTIC_SUITES = [
  'ClientSandboxEngine\\.territoryDecisionPhases\\.MoveDriven\\.test\\.ts$',
  'MovementCaptureParity\\.RuleEngine_vs_Sandbox\\.test\\.ts$',
  'GameSession\\.setup\\.branchCoverage\\.test\\.ts$',
];

// Parity/diagnostic test patterns (excluded from default runs, run via test:diagnostic)
// These are heavy TS↔Python parity comparisons and seed-specific debugging tests.
// Run nightly or on-demand, not on every PR.
const PARITY_DIAGNOSTIC_PATTERNS = [
  '<rootDir>/tests/parity/',
];

  // Detect when Jest is invoked with coverage so we can safely exclude
 // heavy diagnostic suites that are known to be unstable under instrumentation.
 const isCoverageRun = process.argv.includes('--coverage');
 
 const COVERAGE_MAX_WORKERS = 2;
 const COVERAGE_TEST_TIMEOUT_MS = 30 * 60 * 1000; // 30 minutes per-test timeout for coverage runs
 
 // Base ignore patterns that always apply (regardless of coverage).
// Includes parity/diagnostic tests which should only run nightly or on-demand.
const BASE_TEST_PATH_IGNORE_PATTERNS = [
  '/node_modules/',
  '/dist/',
  '/build/',
  '<rootDir>/tests/e2e/',
  '<rootDir>/tests/unit/archive/',
  '<rootDir>/archive/',  // Root-level archive directory for deprecated tests
  ...PARITY_DIAGNOSTIC_PATTERNS,  // Parity tests excluded from default runs
  ...HEAVY_DIAGNOSTIC_SUITES,     // Heavy suites excluded from all default runs (OOM risk)
];

// When collecting coverage, also ignore the heavy diagnostics suites to avoid
// extremely long runtimes and Node heap OOMs.
const COVERAGE_TEST_PATH_IGNORE_PATTERNS = isCoverageRun
  ? [...BASE_TEST_PATH_IGNORE_PATTERNS, ...HEAVY_DIAGNOSTIC_SUITES]
  : BASE_TEST_PATH_IGNORE_PATTERNS;

module.exports = {
  // Use ts-jest preset for TypeScript support
  preset: 'ts-jest',
  
  // Use custom jsdom environment with import.meta support
  testEnvironment: '<rootDir>/tests/jest-environment-jsdom.js',
  
  // Roots for test discovery
  roots: ['<rootDir>/src', '<rootDir>/tests'],
  
  // Test match patterns
  testMatch: [
    '**/__tests__/**/*.+(ts|tsx|js)',
    '**/?(*.)+(spec|test).+(ts|tsx|js)'
  ],
  
  // Module paths
  modulePaths: ['<rootDir>/src'],
  
  // Transform files with ts-jest and handle import.meta
  transform: {
    // Use ts-jest for both TypeScript and local JS helper modules (e.g. k6
    // summary harness code under tests/load/). This allows Jest to import
    // ESM-style .js files while keeping the main project config centralized.
    '^.+\\.(ts|tsx|js)$': ['ts-jest', {
      tsconfig: '<rootDir>/tsconfig.jest.json',
      diagnostics: {
        ignoreCodes: ['TS1343'], // Ignore "import.meta" errors during transformation
      },
      babelConfig: {
        plugins: ['babel-plugin-transform-import-meta'],
      },
    }],
  },

  // Transform ESM-only packages in node_modules
  // The uuid package ships as ESM only, which causes Jest (CommonJS by default)
  // to fail with "SyntaxError: Unexpected token 'export'". By including uuid
  // in the transform pattern, ts-jest transpiles it to CommonJS.
  transformIgnorePatterns: [
    '/node_modules/(?!(uuid)/)',
  ],
  
  // Coverage configuration
  collectCoverage: false, // Enable with --coverage flag
  coverageDirectory: 'coverage',
  collectCoverageFrom: [
    'src/**/*.{ts,tsx}',
    '!src/**/*.d.ts',
    '!src/**/index.ts',
    '!src/client/index.tsx',
    '!src/server/index.ts',
    '!src/**/__tests__/**',
    '!src/**/*.test.{ts,tsx}',
    '!src/**/*.spec.{ts,tsx}',
  ],
  
  // Coverage thresholds (80% target)
  // Global thresholds remain at 80%, and we also enforce the same target on
  // core rules modules so regressions in the engine/sandbox surface clearly.
  coverageThreshold: {
    global: {
      branches: 80,
      functions: 80,
      lines: 80,
      statements: 80,
    },
    '<rootDir>/src/server/game/BoardManager.ts': {
      branches: 80,
      functions: 80,
      lines: 80,
      statements: 80,
    },
    '<rootDir>/src/server/game/RuleEngine.ts': {
      branches: 80,
      functions: 80,
      lines: 80,
      statements: 80,
    },
    '<rootDir>/src/server/game/GameEngine.ts': {
      branches: 80,
      functions: 80,
      lines: 80,
      statements: 80,
    },
    '<rootDir>/src/client/sandbox/ClientSandboxEngine.ts': {
      branches: 80,
      functions: 80,
      lines: 80,
      statements: 80,
    },
    // Client UI modules with explicit thresholds to prevent silent regressions.
    '<rootDir>/src/client/components/BoardView.tsx': {
      branches: 60,
      functions: 60,
      lines: 60,
      statements: 60,
    },
    '<rootDir>/src/client/components/GameHUD.tsx': {
      branches: 70,
      functions: 75,
      lines: 70,
      statements: 70,
    },
    '<rootDir>/src/client/components/ChoiceDialog.tsx': {
      branches: 80,
      functions: 92,
      lines: 85,
      statements: 85,
    },
  },
  
  // Coverage reporters
  coverageReporters: [
    'text',
    'text-summary',
    'html',
    'lcov',
    'json',
  ],
  
  // Setup files - runs BEFORE test framework is installed
  setupFiles: ['<rootDir>/tests/setup-jsdom.ts'],
  
  // Setup files - runs AFTER test framework is installed
  setupFilesAfterEnv: ['<rootDir>/tests/setup.ts'],
  
  
  // Module name mapper for path aliases
  moduleNameMapper: {
    ...awsNodeBuilds,
    '^@/(.*)$': '<rootDir>/src/$1',
    '^@shared/(.*)$': '<rootDir>/src/shared/$1',
    '^@server/(.*)$': '<rootDir>/src/server/$1',
    '^@client/(.*)$': '<rootDir>/src/client/$1',
    // Map the remote k6 summary helper URL used in tests/load/summary.js to a
    // local Jest-friendly mock so that Jest can import the k6 harness helpers
    // without attempting a real network/module resolution.
    '^https://jslib\\.k6\\.io/k6-summary/0\\.0\\.1/index\\.js$':
      '<rootDir>/tests/__mocks__/k6-summary.js',
    // Mock CSS and asset imports for React component tests
    '\\.(css|less|scss|sass)$': 'identity-obj-proxy',
    '\\.(jpg|jpeg|png|gif|webp|svg)$': '<rootDir>/tests/__mocks__/fileMock.js',
  },
  
    // Ignore patterns
    // NOTE: E2E Playwright specs live under tests/e2e and are executed via
    // `npm run test:e2e` / Playwright directly, not via Jest. We exclude them
    // here so that "npm test" only runs Jest-based unit/contract/integration
    // suites (see tests/TEST_LAYERS.md for layering).
    testPathIgnorePatterns: COVERAGE_TEST_PATH_IGNORE_PATTERNS,
    
      // ===========================================================================
      // GLOBAL TEST TIMEOUT (CI Safety Net)
      // ===========================================================================
      // Default timeout for all tests. Individual tests may override with
      // jest.setTimeout() when needed. This acts as a safety net to prevent
      // tests from hanging indefinitely in CI environments.
      //
      // In non-coverage runs, 30 seconds is generous enough for complex game
      // simulations while still catching infinite loops and hung promises within
      // a reasonable time.
      //
      // Coverage runs get a much higher cap (30 minutes) to account for
      // instrumentation overhead while still enforcing a finite upper bound on
      // hung tests.
      // ===========================================================================
      testTimeout: isCoverageRun ? COVERAGE_TEST_TIMEOUT_MS : 30000,
      maxWorkers: isCoverageRun ? COVERAGE_MAX_WORKERS : '50%',
  
  // Verbose output
  // Default to non-verbose so large suites (especially AI simulations)
  // don't spam the console. You can override this per-run with
  // `jest --verbose` or `npm run test:verbose` when you actually
  // want per-test output.
  verbose: false,
  
  // Clear mocks between tests
  clearMocks: true,
  
  // Restore mocks between tests
  restoreMocks: true,
  
  // Reset mocks between tests
  // NOTE: We keep resetMocks disabled so that manual jest.fn-based stub
  // implementations (e.g. the in-memory Prisma/bcrypt auth harness) remain
  // attached across tests. We still clear/restore mocks between tests via
  // clearMocks/restoreMocks and tests/setup.ts.
  resetMocks: false,
};
