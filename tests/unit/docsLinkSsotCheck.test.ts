import * as fs from 'fs';
import * as path from 'path';
import { runDocsLinkSsotCheck } from '../../scripts/ssot/docs-link-ssot-check';

jest.mock('fs', () => ({
  ...jest.requireActual('fs'),
  existsSync: jest.fn(),
  readFileSync: jest.fn(),
}));

const base = 'https://github.com/synaptent/RingRift/blob/main/';
const missing = 'docs/runbooks/MISSING.md';

function check(...annotations: string[]) {
  const root = path.resolve(__dirname, '../..');
  const alerts = path.join(root, 'monitoring/prometheus/alerts.yml');
  const contents = [
    'groups:',
    '  - name: test',
    '    rules:',
    '      - alert: Test',
    '        annotations:',
    ...annotations.map((line) => '          ' + line),
  ].join('\r\n');
  jest.mocked(fs.existsSync).mockImplementation((file) => file !== path.join(root, missing));
  jest.mocked(fs.readFileSync).mockImplementation((file) => (file === alerts ? contents : ''));
  return runDocsLinkSsotCheck();
}

describe('Prometheus runbook links', () => {
  it.each(["'", '"', ''])('reports missing files with delimiter "%s"', async (quote) => {
    const result = await check(`runbook_url: ${quote}${base}${missing}#recover${quote} # response`);
    expect(result.passed).toBe(false);
    expect(result.details).toContain(`#recover`);
    expect(result.details).toContain(`→ ${missing} (missing runbook file)`);
  });
  it.each(["'", '"', ''])(
    'verifies the file without the fragment with delimiter "%s"',
    async (quote) => {
      const file = 'docs/operations/STAGING_ENVIRONMENT.md';
      const result = await check(
        `runbook_url: ${quote}${base}${file}?plain=1#load-testing${quote}`
      );
      expect(result.passed).toBe(true);
      expect(fs.existsSync).toHaveBeenCalledWith(path.resolve(__dirname, '../..', file));
    }
  );
  it('ignores disabled alerts, lookalike keys and quoted references in prose', async () => {
    const result = await check(
      `# runbook_url: "${base}${missing}"`,
      `old_runbook_url: "${base}${missing}"`,
      `description: 'see runbook_url: "${base}${missing}"'`
    );
    expect(result.passed).toBe(true);
  });
  it('keeps monitoring links outside blob/main out of the local check', async () => {
    const result = await check(`runbook_url: "https://example.org/docs/${missing}"`);
    expect(result.passed).toBe(true);
  });
  it('retains the existing double-quoted check', async () => {
    const result = await check(`runbook_url: "${base}${missing}"`);
    expect(result.passed).toBe(false);
  });
});
