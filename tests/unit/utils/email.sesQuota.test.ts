/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import { SESClient } from '@aws-sdk/client-ses';
import { config } from '../../../src/server/config';
import { sendEmail } from '../../../src/server/utils/email';
import { __testResetEmailLimits } from '../../../src/server/utils/emailLimits';
import { logger } from '../../../src/server/utils/logger';

jest.mock('../../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));
jest.mock('../../../src/server/cache/redis', () => ({ getRedisClient: () => null }));
jest.mock('../../../src/server/config', () => ({
  config: {
    isTest: true,
    isProduction: false,
    server: { publicClientUrl: 'http://localhost:3000' },
    email: {
      provider: 'ses',
      from: 'noreply@example.test',
      ses: { region: 'us-east-1', accessKeyId: 'test', secretAccessKey: 'test' },
      limits: { daily: 10, monthly: 100, perRecipientDaily: 1 },
    },
  },
}));

describe('email SES quota enforcement and recipient normalization', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    __testResetEmailLimits();
    Object.assign(config.email, {
      provider: 'ses',
      ses: { region: 'us-east-1', accessKeyId: 'test', secretAccessKey: 'test' },
      limits: { daily: 10, monthly: 100, perRecipientDaily: 1 },
    });
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('enforces reserveEmailSend limits before sending via SES without logging recipient PII', async () => {
    const sendSpy = jest
      .spyOn(SESClient.prototype, 'send')
      .mockImplementation(jest.fn().mockResolvedValue({ MessageId: 'ses-1' }));

    const msg = {
      to: '  quota-user@example.test  ',
      subject: 'Verify your RingRift account',
      text: 'Verification body',
      kind: 'verification' as const,
    };

    expect(await sendEmail(msg)).toBe(true);
    expect(sendSpy).toHaveBeenCalledTimes(1);
    const firstInput = sendSpy.mock.calls[0][0].input as {
      Destination: { ToAddresses: string[] };
    };
    expect(firstInput.Destination.ToAddresses).toEqual(['quota-user@example.test']);

    // Second verification email to the same recipient exceeds perRecipientDaily=1.
    expect(await sendEmail(msg)).toBe(false);
    expect(sendSpy).toHaveBeenCalledTimes(1);
    expect(logger.error).toHaveBeenCalledWith('Email not sent: sending limit reached', {
      limit: 'perRecipientDaily',
    });
    expect(JSON.stringify((logger.error as jest.Mock).mock.calls)).not.toContain(
      'quota-user@example.test'
    );
  });
});
