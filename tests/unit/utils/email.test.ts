/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import {
  sendEmail,
  sendVerificationEmail,
  sendPasswordResetEmail,
} from '../../../src/server/utils/email';
import { logger } from '../../../src/server/utils/logger';
import { config } from '../../../src/server/config';
import { __testResetEmailLimits } from '../../../src/server/utils/emailLimits';
import { SESClient } from '@aws-sdk/client-ses';

jest.mock('../../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));
jest.mock('../../../src/server/cache/redis', () => ({ getRedisClient: () => null }));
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
const apiKey = 're_test_key';
const plain = {
  to: email,
  subject: 'Private subject',
  text: 'Private text',
  kind: 'verification' as const,
};

beforeEach(() => {
  jest.clearAllMocks();
  Object.assign(config, { isProduction: false });
  Object.assign(config.email, { provider: 'mock', ses: undefined, resend: undefined });
  __testResetEmailLimits();
});
afterEach(() => {
  jest.restoreAllMocks();
  const logs = JSON.stringify([
    (logger.info as jest.Mock).mock.calls,
    (logger.error as jest.Mock).mock.calls,
  ]);
  for (const privateValue of [
    email,
    apiKey,
    'secret-token',
    plain.text,
    plain.subject,
    'Private HTML',
  ])
    expect(logs).not.toContain(privateValue);
});

it.each([undefined, 'Private HTML', 'Private HTML'.repeat(30)])(
  'simulates delivery without logging bodies %#',
  async (html) => {
    expect(await sendEmail({ ...plain, ...(html && { html }) })).toBe(true);
    expect(logger.info).toHaveBeenCalledWith('Simulated email delivery', { hasHtml: !!html });
  }
);
it.each(['mock', 'smtp', 'ses', 'resend', 'unknown'])(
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

describe('Resend', () => {
  const realFetch = global.fetch;
  const realTimeout = AbortSignal.timeout;
  const fetchMock = jest.fn();
  const signal = new AbortController().signal;
  const reply = (status: number, body: unknown) => ({
    ok: status < 300,
    status,
    json: async () => body,
  });
  beforeEach(() => {
    fetchMock.mockReset().mockResolvedValue(reply(200, { id: '1' }));
    global.fetch = fetchMock as unknown as typeof fetch;
    // jsdom's AbortSignal has no timeout()
    AbortSignal.timeout = jest.fn(() => signal);
    Object.assign(config, { isProduction: true });
    Object.assign(config.email, {
      provider: 'resend',
      resend: { apiKey },
      limits: { daily: 6, monthly: 100, perRecipientDaily: 2 },
    });
  });
  afterEach(() => {
    global.fetch = realFetch;
    AbortSignal.timeout = realTimeout;
  });

  it.each([
    [sendVerificationEmail, 'verify-email', 'Verify your RingRift account'],
    [sendPasswordResetEmail, 'reset-password', 'Reset your RingRift password'],
  ] as const)('sends one request with the encoded link %#', async (send, route, subject) => {
    expect(await send(email, token)).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('https://api.resend.com/emails');
    expect(init.method).toBe('POST');
    expect(init.headers).toMatchObject({
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
      'User-Agent': 'ringrift-server',
    });
    expect(init.signal).toBe(signal);
    expect(AbortSignal.timeout).toHaveBeenCalledWith(10_000);
    const body = JSON.parse(init.body);
    expect(body).toMatchObject({ from: 'noreply@example.test', to: [email], subject });
    const link = 'http://localhost:3000/' + route + '?token=' + encodeURIComponent(token);
    expect(body.html).toContain(link);
    expect(body.text).toContain(link);
  });

  it('sends nothing without a key', async () => {
    Object.assign(config.email, { resend: undefined });
    expect(await sendEmail(plain)).toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('logs only the status and error name of a refusal', async () => {
    fetchMock.mockResolvedValue(reply(429, { name: 'daily_quota_exceeded', message: email }));
    expect(await sendEmail(plain)).toBe(false);
    expect(logger.error).toHaveBeenCalledWith('Failed to send email via Resend', {
      status: 429,
      errorName: 'daily_quota_exceeded',
    });
  });

  it('does not log an error name that is not a plain code', async () => {
    fetchMock.mockResolvedValue(reply(403, { name: `blocked ${email}` }));
    expect(await sendEmail(plain)).toBe(false);
  });

  it('contains network failures and unreadable replies', async () => {
    fetchMock.mockRejectedValueOnce(new Error(email + token + apiKey));
    expect(await sendEmail(plain)).toBe(false);
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 503,
      json: async () => {
        throw new SyntaxError('not JSON');
      },
    });
    expect(await sendEmail(plain)).toBe(false);
  });

  it('stops at the per-address limit without using up the shared one', async () => {
    const results = [];
    for (let i = 0; i < 5; i++) results.push(await sendEmail(plain));
    expect(results).toEqual([true, true, false, false, false]);
    // Confirmation emails may use 4 of the 6
    expect(await sendEmail({ ...plain, to: 'b@example.test' })).toBe(true);
    expect(await sendEmail({ ...plain, to: 'c@example.test' })).toBe(true);
    expect(await sendEmail({ ...plain, to: 'd@example.test' })).toBe(false);
    expect(await sendPasswordResetEmail('d@example.test', token)).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(5);
  });
});
