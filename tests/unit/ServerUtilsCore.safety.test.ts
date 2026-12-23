/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import { maskSensitiveData, maskHeaders, logger } from '../../src/server/utils/logger';
import {
  logRulesMismatch,
  recordRulesParityMismatch,
} from '../../src/server/utils/rulesParityMetrics';
import { getMetricsService } from '../../src/server/services/MetricsService';

describe('server utils core safety regressions (PR #304)', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  describe('logger.ts', () => {
    it('preserves Date instances and nested Error objects in maskSensitiveData instead of wiping them to {}', () => {
      const ts = new Date('2026-12-22T05:00:00.000Z');
      const err = new Error('failed for /api/games/invite/SECRET99');
      const masked = maskSensitiveData({ createdAt: ts, cause: err }) as Record<string, unknown>;

      expect(masked.createdAt).toBe('2026-12-22T05:00:00.000Z');
      expect(masked.cause).toMatchObject({
        name: 'Error',
        message: expect.not.stringContaining('SECRET99'),
      });
      expect((masked.cause as { message: string }).message).toContain('failed for');
    });

    it('detects circular references in maskSensitiveData cleanly as [Circular]', () => {
      const node: Record<string, unknown> = { label: 'root' };
      node.self = node;

      const masked = maskSensitiveData(node) as Record<string, unknown>;
      expect(masked.label).toBe('root');
      expect(masked.self).toBe('[Circular]');
    });

    it('redacts invite tokens inside Referer headers and handles nullish headers in maskHeaders', () => {
      const masked = maskHeaders({
        authorization: 'Bearer abc',
        referer: 'https://ringrift.ai/join/SECRET42',
      });
      expect(masked.authorization).toBe('[REDACTED]');
      expect(masked.referer).not.toContain('SECRET42');
      expect(maskHeaders(undefined as unknown as Record<string, string>)).toEqual({});
    });
  });

  describe('email.ts', () => {
    afterEach(() => {
      jest.resetModules();
      jest.unmock('../../src/server/config');
      jest.unmock('../../src/server/utils/logger');
    });

    it('strips trailing slashes from publicClientUrl in verification and password-reset links', async () => {
      const mockSend = jest.fn().mockResolvedValue({ MessageId: 'msg-1' });
      let emailMod!: typeof import('../../src/server/utils/email');
      jest.isolateModules(() => {
        jest.doMock('@aws-sdk/client-ses', () => ({
          SESClient: jest.fn().mockImplementation(() => ({ send: mockSend })),
          SendEmailCommand: jest.fn().mockImplementation((input: unknown) => ({ input })),
        }));
        jest.doMock('../../src/server/config', () => ({
          config: {
            isTest: true,
            isProduction: false,
            server: { publicClientUrl: 'https://ringrift.ai///' },
            email: {
              provider: 'ses',
              from: 'noreply@ringrift.ai',
              ses: { region: 'us-east-1', accessKeyId: 'k', secretAccessKey: 's' },
            },
          },
        }));
        jest.doMock('../../src/server/utils/logger', () => ({
          logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
        }));
        emailMod = require('../../src/server/utils/email');
      });

      await expect(emailMod.sendVerificationEmail('user@example.com', 'tok123')).resolves.toBe(
        true
      );
      await expect(emailMod.sendPasswordResetEmail('user@example.com', 'tok456')).resolves.toBe(
        true
      );

      const verifyText = (
        mockSend.mock.calls[0][0].input as { Message: { Body: { Text: { Data: string } } } }
      ).Message.Body.Text.Data;
      const resetText = (
        mockSend.mock.calls[1][0].input as { Message: { Body: { Text: { Data: string } } } }
      ).Message.Body.Text.Data;

      expect(verifyText).toContain('https://ringrift.ai/verify-email?token=tok123');
      expect(verifyText).not.toContain('//verify-email');
      expect(resetText).toContain('https://ringrift.ai/reset-password?token=tok456');
      expect(resetText).not.toContain('//reset-password');
    });

    it('rejects empty tokens, empty recipients, and CRLF header injection in email helpers', async () => {
      const mockInfo = jest.fn();
      const mockError = jest.fn();
      let emailMod!: typeof import('../../src/server/utils/email');
      jest.isolateModules(() => {
        jest.doMock('../../src/server/config', () => ({
          config: {
            isTest: true,
            isProduction: false,
            server: { publicClientUrl: 'https://ringrift.ai' },
            email: { provider: 'mock', from: 'noreply@ringrift.ai' },
          },
        }));
        jest.doMock('../../src/server/utils/logger', () => ({
          logger: { info: mockInfo, error: mockError, warn: jest.fn() },
        }));
        emailMod = require('../../src/server/utils/email');
      });

      expect(await emailMod.sendVerificationEmail('user@example.com', '   ')).toBe(false);
      expect(await emailMod.sendPasswordResetEmail('user@example.com', '')).toBe(false);
      expect(await emailMod.sendEmail({ to: '   ', subject: 'Hello', text: 'Body' })).toBe(false);
      expect(
        await emailMod.sendEmail({
          to: 'a@b.com\r\nBcc: evil@x.com',
          subject: 'Hello',
          text: 'Body',
        })
      ).toBe(false);
      expect(
        await emailMod.sendEmail({
          to: 'a@b.com',
          subject: 'Hi\r\nBcc: evil@x.com',
          text: 'Body',
        })
      ).toBe(false);
      expect(mockInfo).not.toHaveBeenCalled();
    });
  });

  describe('rulesParityMetrics.ts', () => {
    it('does not let details overwrite canonical mismatch kind in logRulesMismatch', () => {
      const warnSpy = jest.spyOn(logger, 'warn').mockImplementation(() => logger);

      logRulesMismatch('hash', { kind: 'spoofed', gameId: 'g-1' });

      expect(warnSpy).toHaveBeenCalledWith('rules_parity_mismatch', {
        gameId: 'g-1',
        kind: 'hash',
      });
    });

    it('normalizes empty/whitespace suite label to unknown in recordRulesParityMismatch', () => {
      const metrics = getMetricsService();
      const recSpy = jest
        .spyOn(metrics, 'recordRulesParityMismatch')
        .mockImplementation(() => undefined);

      recordRulesParityMismatch({ mismatchType: 'hash', suite: '   ' });

      expect(recSpy).toHaveBeenCalledWith('hash', 'unknown');
    });
  });
});
