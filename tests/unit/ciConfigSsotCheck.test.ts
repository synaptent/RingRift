import * as fs from 'fs';
import * as path from 'path';
import { runCiAndConfigSsotCheck } from '../../scripts/ssot/ci-config-ssot-check';

jest.mock('fs', () => ({
  ...jest.requireActual('fs'),
  readFileSync: jest.fn(),
}));

const packageJson = path.resolve(__dirname, '../../package.json');
const { readFileSync } = jest.requireActual<typeof fs>('fs');

function check(command: string) {
  const scripts = { 'test:example': command };
  jest
    .mocked(fs.readFileSync)
    .mockImplementation((file, options) =>
      file === packageJson ? JSON.stringify({ scripts }) : readFileSync(file, options)
    );
  return runCiAndConfigSsotCheck();
}

describe('test files that the commands in package.json ask for', () => {
  it('accepts a command when every part and every file exists', async () => {
    const result = await check(
      "jest --testPathPattern='(\\.shared\\.test\\.ts$|tests/scenarios/Orchestrator\\.(Sandbox)\\.multiPhase)' && " +
        'jest tests/contracts/contractVectorRunner.test.ts'
    );
    expect(result.details).not.toContain('test:example');
    expect(result.passed).toBe(true);
  });

  it.each([
    [
      'a part with one backslash too many',
      "jest --testPathPattern='(\\\\.shared\\.test\\.ts$|RulesMatrix\\.)'",
      'the part "\\\\.shared\\.test\\.ts$" of its --testPathPattern matches no test file',
    ],
    [
      'a dead name inside inner brackets',
      "jest --testPathPattern='(Orchestrator\\.(Deleted|Sandbox)\\.multiPhase|RulesMatrix\\.)'",
      'the part "Orchestrator\\.Deleted\\.multiPhase" of its --testPathPattern matches no test file',
    ],
    [
      'a deleted file given by its name',
      'jest --runInBand tests/unit/deleted.test.ts tests/contracts/contractVectorRunner.test.ts ' +
        '--testPathPattern=tests/unit',
      'the test file "tests/unit/deleted.test.ts" does not exist',
    ],
  ])('reports %s, and nothing else', async (_case, command, problem) => {
    const result = await check(command);
    expect(result.passed).toBe(false);
    expect(result.details).toBe(
      `package.json script "test:example": ${problem}. ` +
        'Correct it, or remove it if those tests were deleted on purpose.'
    );
  });

  it.each([
    ['there is no pattern at all', 'jest', 'has no --testPathPattern'],
    ['the quotes are not closed', "jest --testPathPattern='tests/unit", "can't read"],
    ['a group is optional', "jest --testPathPattern='tests/(unit)?'", "can't read"],
  ])('fails instead of passing silently when %s', async (_case, command, problem) => {
    const result = await check(command);
    expect(result.passed).toBe(false);
    expect(result.details).toContain(problem);
  });
});
