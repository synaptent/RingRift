/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import {
  sendEmail,
  sendVerificationEmail,
  sendPasswordResetEmail,
} from '../../../src/server/utils/email';
import { logger } from '../../../src/server/utils/logger';
import { config } from '../../../src/server/config';
import { SESClient } from '@aws-sdk/client-ses';

jest.mock('../../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn() },
}));
jest.mock('../../../src/server/config', () => ({
  config: {
    isTest: true,
    isProduction: false,
    server: { publicClientUrl: 'http://localhost:3000' },
    email: { provider: 'mock', from: 'noreply@example.test' },
  },
}));
const email = 'reader@example.test';
const token = 'secret-token+?&';
const plain = { to: email, subject: 'Private subject', text: 'Private text' };

beforeEach(() => {
  jest.clearAllMocks();
  Object.assign(config, { isProduction: false });
  Object.assign(config.email, { provider: 'mock', ses: undefined });
});
afterEach(() => {
  jest.restoreAllMocks();
  const logs = JSON.stringify([
    (logger.info as jest.Mock).mock.calls,
    (logger.error as jest.Mock).mock.calls,
  ]);
  for (const privateValue of [email, 'secret-token', plain.text, plain.subject, 'Private HTML'])
    expect(logs).not.toContain(privateValue);
});

it.each([undefined, 'Private HTML', 'Private HTML'.repeat(30)])(
  'simulates delivery without logging bodies %#',
  async (html) => {
    expect(await sendEmail({ ...plain, ...(html && { html }) })).toBe(true);
    expect(logger.info).toHaveBeenCalledWith('Simulated email delivery', { hasHtml: !!html });
  }
);
it.each(['mock', 'smtp', 'ses', 'unknown'])(
  'reports unavailable production delivery for %s',
  async (provider) => {
    Object.assign(config, { isProduction: true });
    Object.assign(config.email, { provider });
    expect(await sendPasswordResetEmail(email, token)).toBe(false);
    expect(logger.error).toHaveBeenCalled();
  }
);
it.each([
  [sendVerificationEmail, 'verify-email', 'Verify your RingRift account'],
  [sendPasswordResetEmail, 'reset-password', 'Reset your RingRift password'],
] as const)('builds and encodes links only in the SES message %#', async (send, route, subject) => {
  Object.assign(config.email, {
    provider: 'ses',
    ses: { region: 'us-east-1', accessKeyId: 'test', secretAccessKey: 'test' },
  });
  const transport = jest
    .spyOn(SESClient.prototype, 'send')
    .mockImplementation(jest.fn().mockResolvedValue({ MessageId: '1' }));
  expect(await send(email, token)).toBe(true);
  const request = transport.mock.calls[0][0].input as {
    Destination: { ToAddresses: string[] };
    Message: {
      Subject: { Data: string };
      Body: { Html: { Data: string }; Text: { Data: string } };
    };
  };
  expect(request.Destination.ToAddresses).toEqual([email]);
  expect(request.Message.Subject.Data).toBe(subject);
  const url = 'http://localhost:3000/' + route + '?token=' + encodeURIComponent(token);
  expect(request.Message.Body.Html.Data).toContain(url);
  expect(request.Message.Body.Text.Data).toContain(url);
});
it('contains transport failures without exposing error text', async () => {
  Object.assign(config.email, {
    provider: 'ses',
    ses: { region: 'us-east-1', accessKeyId: 'test', secretAccessKey: 'test' },
  });
  jest
    .spyOn(SESClient.prototype, 'send')
    .mockImplementation(jest.fn().mockRejectedValue(new Error(email + token)));
  expect(await sendEmail(plain)).toBe(false);
});
