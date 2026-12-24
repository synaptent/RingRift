/**
 * Tests for the secrets validation module.
 *
 * These tests verify that:
 * 1. Placeholder secrets are detected correctly
 * 2. Minimum length requirements are enforced in production
 * 3. Required secrets fail validation when missing
 * 4. Custom validators work correctly
 * 5. Development mode has appropriate fallbacks
 */

import fs from 'fs';
import path from 'path';
import {
  PLACEHOLDER_SECRETS,
  SAMPLE_SERVICE_PASSWORDS,
  isPlaceholderSecret,
  validateSecret,
  validateAllSecrets,
  SECRET_DEFINITIONS,
  type SecretDefinition,
} from '../../src/server/utils/secretsValidation';

describe('secretsValidation', () => {
  describe('PLACEHOLDER_SECRETS', () => {
    it('contains known placeholder values from .env.example', () => {
      expect(PLACEHOLDER_SECRETS.has('your-super-secret-jwt-key-change-this-in-production')).toBe(
        true
      );
      expect(
        PLACEHOLDER_SECRETS.has('your-super-secret-refresh-key-change-this-in-production')
      ).toBe(true);
      expect(PLACEHOLDER_SECRETS.has('change-this-secret')).toBe(true);
      expect(PLACEHOLDER_SECRETS.has('changeme')).toBe(true);
    });

    it('contains dev fallback secrets', () => {
      expect(PLACEHOLDER_SECRETS.has('dev-access-token-secret')).toBe(true);
      expect(PLACEHOLDER_SECRETS.has('dev-refresh-token-secret')).toBe(true);
    });
  });

  describe('isPlaceholderSecret', () => {
    it('returns false for null/undefined', () => {
      expect(isPlaceholderSecret(null)).toBe(false);
      expect(isPlaceholderSecret(undefined)).toBe(false);
    });

    it('returns false for empty string', () => {
      expect(isPlaceholderSecret('')).toBe(false);
      expect(isPlaceholderSecret('   ')).toBe(false);
    });

    it('returns true for known placeholders (case-insensitive)', () => {
      expect(isPlaceholderSecret('changeme')).toBe(true);
      expect(isPlaceholderSecret('CHANGEME')).toBe(true);
      expect(isPlaceholderSecret('Changeme')).toBe(true);
      expect(isPlaceholderSecret('secret')).toBe(true);
      expect(isPlaceholderSecret('SECRET')).toBe(true);
    });

    it('returns false for legitimate secrets', () => {
      expect(isPlaceholderSecret('a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6')).toBe(false);
      expect(isPlaceholderSecret('xK9mP2vL8nQ4wR6tY0uI3oA5sD7fG1hJ')).toBe(false);
    });

    it('handles whitespace correctly', () => {
      expect(isPlaceholderSecret('  changeme  ')).toBe(true);
      expect(isPlaceholderSecret('\tpassword\n')).toBe(true);
    });
  });

  describe('validateSecret', () => {
    const jwtSecretDef: SecretDefinition = {
      name: 'JWT_SECRET',
      description: 'Test secret',
      requiredInProduction: true,
      requiredInDevelopment: false,
      minLength: 32,
      checkPlaceholder: true,
    };

    describe('in production mode', () => {
      const isProduction = true;

      it('fails for missing required secret', () => {
        const result = validateSecret(jwtSecretDef, undefined, isProduction);
        expect(result.valid).toBe(false);
        expect(result.error).toContain('JWT_SECRET is required');
      });

      it('fails for empty required secret', () => {
        const result = validateSecret(jwtSecretDef, '', isProduction);
        expect(result.valid).toBe(false);
        expect(result.error).toContain('required');
      });

      it('fails for placeholder values', () => {
        const result = validateSecret(jwtSecretDef, 'changeme', isProduction);
        expect(result.valid).toBe(false);
        expect(result.error).toContain('placeholder');
      });

      it('fails for values under minimum length', () => {
        const result = validateSecret(jwtSecretDef, 'short-secret-only-20ch', isProduction);
        expect(result.valid).toBe(false);
        expect(result.error).toContain('at least 32 characters');
      });

      it('passes for valid secrets', () => {
        const result = validateSecret(
          jwtSecretDef,
          'a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8',
          isProduction
        );
        expect(result.valid).toBe(true);
        expect(result.error).toBeUndefined();
      });
    });

    describe('in development mode', () => {
      const isProduction = false;

      it('passes for missing non-required secret', () => {
        const result = validateSecret(jwtSecretDef, undefined, isProduction);
        expect(result.valid).toBe(true);
      });

      it('warns about placeholder values', () => {
        const result = validateSecret(jwtSecretDef, 'changeme', isProduction);
        expect(result.valid).toBe(true);
        expect(result.warning).toContain('placeholder');
      });

      it('does not enforce minimum length', () => {
        const result = validateSecret(jwtSecretDef, 'short', isProduction);
        expect(result.valid).toBe(true);
      });
    });

    describe('custom validators', () => {
      const urlSecretDef: SecretDefinition = {
        name: 'SERVICE_URL',
        description: 'Service URL',
        requiredInProduction: true,
        requiredInDevelopment: false,
        checkPlaceholder: false,
        customValidator: (value: string) => {
          try {
            new URL(value);
            return { valid: true };
          } catch {
            return { valid: false, error: 'Invalid URL format' };
          }
        },
      };

      it('runs custom validator on non-empty values', () => {
        const result = validateSecret(urlSecretDef, 'not-a-url', true);
        expect(result.valid).toBe(false);
        expect(result.error).toContain('Invalid URL format');
      });

      it('passes valid URLs', () => {
        const result = validateSecret(urlSecretDef, 'http://localhost:8001', true);
        expect(result.valid).toBe(true);
      });
    });
  });

  describe('validateAllSecrets', () => {
    describe('in production mode', () => {
      it('fails when required secrets are missing', () => {
        const env = {};
        const result = validateAllSecrets(env, true);

        expect(result.valid).toBe(false);
        expect(result.errors.length).toBeGreaterThan(0);
        expect(result.errors.some((e) => e.includes('JWT_SECRET'))).toBe(true);
        expect(result.errors.some((e) => e.includes('DATABASE_URL'))).toBe(true);
      });

      it('fails for placeholder JWT secrets', () => {
        const env = {
          JWT_SECRET: 'your-super-secret-jwt-key-change-this-in-production',
          JWT_REFRESH_SECRET: 'your-super-secret-refresh-key-change-this-in-production',
          DATABASE_URL: 'postgresql://user:own-db-password@localhost:5432/db',
          REDIS_URL: 'redis://localhost:6379',
          AI_SERVICE_URL: 'http://localhost:8001',
        };
        const result = validateAllSecrets(env, true);

        expect(result.valid).toBe(false);
        expect(result.errors.some((e) => e.includes('placeholder'))).toBe(true);
      });

      it('fails for short JWT secrets', () => {
        const env = {
          JWT_SECRET: 'tooshort123',
          JWT_REFRESH_SECRET: 'tooshort456',
          DATABASE_URL: 'postgresql://user:own-db-password@localhost:5432/db',
          REDIS_URL: 'redis://localhost:6379',
          AI_SERVICE_URL: 'http://localhost:8001',
        };
        const result = validateAllSecrets(env, true);

        expect(result.valid).toBe(false);
        expect(result.errors.some((e) => e.includes('at least 32 characters'))).toBe(true);
      });

      it('passes with all valid secrets', () => {
        const env = {
          JWT_SECRET: 'a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0',
          JWT_REFRESH_SECRET: 'z9y8x7w6v5u4t3s2r1q0p9o8n7m6l5k4j3i2h1g0',
          DATABASE_URL: 'postgresql://user:own-db-password@localhost:5432/db',
          REDIS_URL: 'redis://localhost:6379',
          AI_SERVICE_URL: 'http://localhost:8001',
        };
        const result = validateAllSecrets(env, true);

        expect(result.valid).toBe(true);
        expect(result.errors).toHaveLength(0);
      });
    });

    describe('sample database and Redis passwords', () => {
      const own = {
        JWT_SECRET: 'a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0',
        JWT_REFRESH_SECRET: 'z9y8x7w6v5u4t3s2r1q0p9o8n7m6l5k4j3i2h1g0',
        DATABASE_URL: 'postgresql://ringrift:own-db-password@postgres:5432/ringrift',
        REDIS_URL: 'redis://:own-redis-password@redis:6379',
        REDIS_PASSWORD: 'own-redis-password',
        AI_SERVICE_URL: 'http://ai-service:8001',
      };
      const read = (file: string) => fs.readFileSync(path.join(__dirname, '../..', file), 'utf8');
      const refused = (env: Record<string, string>) => validateAllSecrets(env, true).errors;

      it.each([...SAMPLE_SERVICE_PASSWORDS])('are refused in production only: %s', (sample) => {
        for (const password of [sample, encodeURIComponent(sample)]) {
          const samples = {
            DATABASE_URL: `postgresql://ringrift:${password}@postgres:5432/ringrift?schema=public`,
            REDIS_URL: `rediss://default:${password}@redis:6379/0`,
          };
          for (const [name, value] of Object.entries(samples)) {
            expect(refused({ ...own, [name]: value })).toEqual([
              `${name} must not contain a sample password in production`,
            ]);
          }
          expect(validateAllSecrets({ ...own, ...samples }, false).errors).toEqual([]);
        }
        expect(refused({ ...own, REDIS_PASSWORD: sample })).toEqual([
          'REDIS_PASSWORD must not use a placeholder value in production',
        ]);
        expect(validateAllSecrets({ ...own, REDIS_PASSWORD: sample }, false).errors).toEqual([]);
      });

      it.each(['.env.example', '.env.production.example', '.env.staging.example'])(
        'cover every password in %s',
        (file) => {
          const text = read(file);
          const urls = [...text.matchAll(/^(DATABASE_URL|REDIS_URL)=(\S+:\S+@\S+)/gm)].map(
            ([, name, value]) => ({ [name]: value })
          );
          const passwords = [...text.matchAll(/^(?:DB|POSTGRES|REDIS)_PASSWORD=(\S+)/gm)].map(
            ([, value]) => ({ DATABASE_URL: `postgresql://ringrift:${value}@postgres/ringrift` })
          );
          expect(urls.length * passwords.length).toBeGreaterThan(0);
          for (const setting of [...urls, ...passwords]) {
            expect(refused({ ...own, ...setting })).toHaveLength(1);
          }
        }
      );

      it('do not stop the staging stack, which runs in production mode', () => {
        const compose = read('docker-compose.staging.yml');
        expect(compose).toContain('NODE_ENV=production');
        const [, url, password] = compose.match(
          /DATABASE_URL=\$\{DATABASE_URL:-(\S*)\$\{DB_PASSWORD:-(\w+)\}/
        )!;
        const [, redis] = compose.match(/REDIS_URL=\$\{REDIS_URL:-([^}]+)\}/)!;
        const { REDIS_PASSWORD: _, ...staging } = own;
        staging.DATABASE_URL = `${url}${password}@postgres:5432/ringrift`;
        staging.REDIS_URL = redis;
        expect(refused(staging)).toEqual([]);
      });

      it('accept a password that only resembles a sample, and none at all', () => {
        expect(refused({ ...own, AI_SERVICE_URL: 'http://ai:test@ai-service:8001' })).toEqual([]);
        for (const auth of [':password1@', ':my-password@', ':a%zz@', ':@', '']) {
          expect(refused({ ...own, REDIS_URL: `redis://${auth}redis:6379` })).toEqual([]);
        }
      });
    });

    describe('in development mode', () => {
      it('passes with missing secrets', () => {
        const env = {};
        const result = validateAllSecrets(env, false);

        expect(result.valid).toBe(true);
        expect(result.errors).toHaveLength(0);
      });

      it('generates warnings for placeholder values', () => {
        const env = {
          JWT_SECRET: 'changeme',
        };
        const result = validateAllSecrets(env, false);

        expect(result.valid).toBe(true);
        expect(result.warnings.length).toBeGreaterThan(0);
        expect(result.warnings.some((w) => w.includes('placeholder'))).toBe(true);
      });
    });
  });

  describe('SECRET_DEFINITIONS', () => {
    it('includes all critical production secrets', () => {
      const requiredSecrets = [
        'JWT_SECRET',
        'JWT_REFRESH_SECRET',
        'DATABASE_URL',
        'AI_SERVICE_URL',
      ];

      for (const name of requiredSecrets) {
        const def = SECRET_DEFINITIONS.find((d) => d.name === name);
        expect(def).toBeDefined();
        expect(def?.requiredInProduction).toBe(true);
      }
    });

    it('has JWT secrets with minimum length requirements', () => {
      const jwtSecret = SECRET_DEFINITIONS.find((d) => d.name === 'JWT_SECRET');
      const jwtRefresh = SECRET_DEFINITIONS.find((d) => d.name === 'JWT_REFRESH_SECRET');

      expect(jwtSecret?.minLength).toBeGreaterThanOrEqual(32);
      expect(jwtRefresh?.minLength).toBeGreaterThanOrEqual(32);
    });

    it('has placeholder checking enabled for JWT secrets', () => {
      const jwtSecret = SECRET_DEFINITIONS.find((d) => d.name === 'JWT_SECRET');
      const jwtRefresh = SECRET_DEFINITIONS.find((d) => d.name === 'JWT_REFRESH_SECRET');

      expect(jwtSecret?.checkPlaceholder).toBe(true);
      expect(jwtRefresh?.checkPlaceholder).toBe(true);
    });

    it('has URL validators for connection strings', () => {
      const dbUrl = SECRET_DEFINITIONS.find((d) => d.name === 'DATABASE_URL');
      expect(dbUrl?.customValidator).toBeDefined();

      // Test the validator
      if (dbUrl?.customValidator) {
        expect(dbUrl.customValidator('postgresql://localhost/db').valid).toBe(true);
        expect(dbUrl.customValidator('not-a-url').valid).toBe(false);
      }
    });
  });
});
