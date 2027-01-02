#!/usr/bin/env ts-node
/**
 * CI/config vs docs SSoT check (initial version)
 *
 * Verifies that the core CI jobs present in .github/workflows/ci.yml are
 * also mentioned in the supply-chain/security documentation, and that
 * the key operational configs exist. Also verifies that the Jest commands in
 * package.json don't ask for test files that no longer exist.
 *
 * This is a conservative drift guard: adding/removing CI jobs or core
 * monitoring/compose files without updating docs will start failing this
 * check.
 */

import * as fs from 'fs';
import * as path from 'path';

import type { CheckResult } from './ssot-check';

function readFileSafe(filePath: string): string {
  if (!fs.existsSync(filePath)) {
    throw new Error(`File not found: ${filePath}`);
  }
  return fs.readFileSync(filePath, 'utf8');
}

function expectFile(relativePath: string, projectRoot: string, problems: string[]): void {
  const fullPath = path.join(projectRoot, relativePath);
  if (!fs.existsSync(fullPath)) {
    problems.push(`Expected file not found: ${relativePath}`);
  }
}

/** Writes out every combination: `a(b|c)|d` becomes `ab`, `ac` and `d`. */
function expandAlternatives(pattern: string): string[] {
  const group = /\(([^()]*)\)/.exec(pattern);
  if (!group) return pattern.split('|');
  const before = pattern.slice(0, group.index);
  const after = pattern.slice(group.index + group[0].length);
  return group[1].split('|').flatMap((option) => expandAlternatives(before + option + after));
}

/**
 * Jest stays green when one part of a --testPathPattern matches nothing, as
 * long as another part still does, so a typo or a deleted file can silently
 * drop a whole group of tests.
 *
 * This compares file names only. It does not notice a file that matches here
 * but that Jest leaves out because of its testPathIgnorePatterns.
 */
function checkTestSelection(projectRoot: string, problems: string[]): void {
  const testFiles = ['src', 'tests'].flatMap((dir) =>
    fs
      .readdirSync(path.join(projectRoot, dir), { recursive: true, encoding: 'utf8' })
      .filter((file) => /\.(test|spec)\.[jt]sx?$/.test(file))
      .map((file) => `/${dir}/${file.split(path.sep).join('/')}`)
  );
  const { scripts } = JSON.parse(readFileSafe(path.join(projectRoot, 'package.json'))) as {
    scripts: Record<string, string>;
  };
  const advice = 'Correct it, or remove it if those tests were deleted on purpose.';
  let patternCount = 0;

  for (const [name, command] of Object.entries(scripts)) {
    const options = command.match(/--testPathPatterns?(?![A-Za-z])/g) ?? [];
    const patterns = [
      ...command.matchAll(
        /--testPathPatterns?[= ](?:'([^']+)'|"([^"\\$]+)"|([^\s'"\\$]+))(?=\s|$)/g
      ),
    ].map((match) => match[1] ?? match[2] ?? match[3]);
    patternCount += patterns.length;

    // Escaped brackets, (?...) groups and repeated groups can't be split safely.
    if (
      patterns.length !== options.length ||
      patterns.some((pattern) => /\\[()]|\(\?|\)[?*+{]/.test(pattern))
    ) {
      problems.push(
        `package.json script "${name}": this check can't read its --testPathPattern. ` +
          `Put it in single quotes with plain (a|b) groups, or extend checkTestSelection.`
      );
      continue;
    }

    for (const part of new Set(patterns.flatMap(expandAlternatives))) {
      const regex = new RegExp(part, 'i');
      if (!testFiles.some((file) => regex.test(file))) {
        problems.push(
          `package.json script "${name}": the part "${part}" of its --testPathPattern matches no test file. ${advice}`
        );
      }
    }

    for (const [, file] of command.matchAll(
      /\s((?:src|tests)\/\S+\.(?:test|spec)\.[jt]sx?)(?=\s|$)/g
    )) {
      if (!testFiles.includes(`/${file}`)) {
        problems.push(
          `package.json script "${name}": the test file "${file}" does not exist. ${advice}`
        );
      }
    }
  }

  if (patternCount === 0) {
    problems.push(
      'package.json has no --testPathPattern that this check can read. ' +
        'If the commands now select their tests in another way, update checkTestSelection.'
    );
  }
}

export async function runCiAndConfigSsotCheck(): Promise<CheckResult> {
  try {
    const projectRoot = path.resolve(__dirname, '..', '..');

    const ciPath = path.join(projectRoot, '.github/workflows/ci.yml');
    const nightlyCiPath = path.join(projectRoot, '.github/workflows/orchestrator-soak-nightly.yml');
    // Supply-chain / CI security doc lives under docs/security/.
    const docPath = path.join(projectRoot, 'docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md');
    const orchestratorPlanPath = path.join(
      projectRoot,
      'docs/architecture/ORCHESTRATOR_ROLLOUT_PLAN.md'
    );
    const orchestratorRunbookPath = path.join(
      projectRoot,
      'docs/runbooks/ORCHESTRATOR_ROLLOUT_RUNBOOK.md'
    );

    const problems: string[] = [];

    // Existence checks for core operational configs
    expectFile('docker-compose.yml', projectRoot, problems);
    expectFile('docker-compose.staging.yml', projectRoot, problems);
    expectFile('Dockerfile', projectRoot, problems);
    expectFile('monitoring/prometheus/alerts.yml', projectRoot, problems);
    expectFile('monitoring/prometheus/prometheus.yml', projectRoot, problems);
    expectFile('monitoring/alertmanager/alertmanager.yml', projectRoot, problems);
    expectFile('.github/workflows/orchestrator-soak-nightly.yml', projectRoot, problems);
    expectFile('.github/workflows/ai-healthcheck-nightly.yml', projectRoot, problems);

    // CI workflow + doc existence
    if (!fs.existsSync(ciPath)) {
      problems.push('CI workflow .github/workflows/ci.yml is missing');
    }
    if (!fs.existsSync(docPath)) {
      problems.push('docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md is missing');
    }

    if (problems.length === 0) {
      const ciContent = readFileSafe(ciPath);
      const docContent = readFileSafe(docPath);
      const nightlyCiContent = readFileSafe(nightlyCiPath);
      const orchestratorPlanContent = readFileSafe(orchestratorPlanPath);
      const orchestratorRunbookContent = readFileSafe(orchestratorRunbookPath);

      // Core CI job names as they appear under `name:` in ci.yml and as
      // human-readable labels in the supply-chain doc.
      const ciJobNames = [
        'Lint and Type Check',
        'Run Tests',
        'TS Rules Engine (rules-level)',
        'TS Orchestrator Parity (adapter-ON)',
        'TS Parity (trace-level & host parity)',
        'TS Integration (routes, WebSocket, AI integration)',
        'Orchestrator Invariant Soak (smoke)',
        'SSoT Drift Guards',
        'Orchestrator Invariant Soak (short)',
        'Orchestrator Parity (TS orchestrator + Python contracts)',
        'Build Application',
        'Security Scan',
        'Docker Build Test',
        'AI Service Docker Build & Torch Import Smoke',
        'Python Rules Parity (fixture-based)',
        'Python Core Tests (non-parity)',
        'Python AI Self-Play Healthcheck',
        'Python Dependency Audit',
        'Playwright E2E Tests',
      ];

      for (const jobName of ciJobNames) {
        if (!ciContent.includes(`name: ${jobName}`)) {
          problems.push(`CI workflow is missing expected job name: "${jobName}"`);
        }
        if (!docContent.includes(jobName)) {
          problems.push(
            `docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md does not mention CI job "${jobName}" (update doc or expected list)`
          );
        }
      }

      // Nightly orchestrator soak lives in a separate workflow file but is
      // still part of the CI/SLO story. Ensure its job name and docs entry
      // stay in sync.
      const nightlyJobName = 'Orchestrator Invariant Soak (nightly)';
      if (!nightlyCiContent.includes(`name: ${nightlyJobName}`)) {
        problems.push(
          `Nightly workflow .github/workflows/orchestrator-soak-nightly.yml is missing expected job name: "${nightlyJobName}"`
        );
      }
      if (!docContent.includes(nightlyJobName)) {
        problems.push(
          `docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md does not mention nightly CI job "${nightlyJobName}" (update doc or expected list)`
        );
      }

      // Nightly AI self-play healthcheck lives in its own workflow file and
      // should also be documented alongside the orchestrator nightly soak.
      const aiHealthcheckCiPath = path.join(
        projectRoot,
        '.github/workflows/ai-healthcheck-nightly.yml'
      );
      const aiHealthcheckCiContent = readFileSafe(aiHealthcheckCiPath);
      const aiNightlyJobName = 'AI Self-Play Healthcheck (Nightly)';
      if (!aiHealthcheckCiContent.includes(`name: ${aiNightlyJobName}`)) {
        problems.push(
          `Nightly workflow .github/workflows/ai-healthcheck-nightly.yml is missing expected job name: "${aiNightlyJobName}"`
        );
      }
      if (!docContent.includes(aiNightlyJobName)) {
        problems.push(
          `docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md does not mention nightly CI job "${aiNightlyJobName}" (update doc or expected list)`
        );
      }

      // Orchestrator-specific gate commands should be documented both in the
      // supply-chain doc and in orchestrator rollout docs (plan and/or runbook).
      const orchestratorCommands = [
        'npm run test:orchestrator-parity:ts',
        'npm run soak:orchestrator:smoke',
        'npm run soak:orchestrator:short',
        'npm run soak:orchestrator:nightly',
      ];

      for (const cmd of orchestratorCommands) {
        if (!docContent.includes(cmd)) {
          problems.push(
            `docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md does not mention orchestrator gate command "${cmd}"`
          );
        }

        const mentionedInPlan = orchestratorPlanContent.includes(cmd);
        const mentionedInRunbook = orchestratorRunbookContent.includes(cmd);
        if (!mentionedInPlan && !mentionedInRunbook) {
          problems.push(
            `Neither docs/architecture/ORCHESTRATOR_ROLLOUT_PLAN.md nor docs/runbooks/ORCHESTRATOR_ROLLOUT_RUNBOOK.md mention orchestrator gate command "${cmd}"`
          );
        }
      }
    }

    checkTestSelection(projectRoot, problems);

    if (problems.length === 0) {
      return {
        name: 'ci-config-ssot',
        passed: true,
        details: 'CI workflow jobs and core operational configs are present and documented.',
      };
    }

    return {
      name: 'ci-config-ssot',
      passed: false,
      details: problems.join('\n'),
    };
  } catch (error) {
    const err = error as Error;
    return {
      name: 'ci-config-ssot',
      passed: false,
      details: err.message ?? String(err),
    };
  }
}
