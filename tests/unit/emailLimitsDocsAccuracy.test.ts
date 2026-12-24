import * as fs from 'fs';
import * as path from 'path';

describe('email send limit configuration documentation accuracy (Resend + AWS SES)', () => {
  const repoRoot = path.resolve(__dirname, '../..');
  const envTsPath = path.join(repoRoot, 'src/server/config/env.ts');
  const envDocsPath = path.join(repoRoot, 'docs/operations/ENVIRONMENT_VARIABLES.md');

  it('documents EMAIL_DAILY_LIMIT, EMAIL_MONTHLY_LIMIT, and EMAIL_RECIPIENT_DAILY_LIMIT as applying to configured providers (Resend and AWS SES), not Resend alone', () => {
    const envTs = fs.readFileSync(envTsPath, 'utf-8');
    const envDocs = fs.readFileSync(envDocsPath, 'utf-8');

    expect(envTs).not.toContain('Most emails sent through Resend per UTC day');
    expect(envTs).not.toContain('Most emails sent through Resend per UTC month');
    expect(envTs).not.toContain('Most emails sent through Resend to one address per UTC day');
    expect(envTs).toMatch(/Resend and AWS SES/);

    expect(envDocs).not.toContain('Most emails sent through Resend per UTC day.');
    expect(envDocs).not.toContain('Most emails sent through Resend per UTC month,');
    expect(envDocs).not.toContain('Most emails sent through Resend to one address per UTC day.');
    expect(envDocs).toMatch(/Resend and AWS SES/);
  });
});
