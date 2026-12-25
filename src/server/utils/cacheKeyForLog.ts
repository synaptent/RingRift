import { redactEmail } from './logger';

const PRIVATE_AFTER = new Set(['session', 'invite']);

/**
 * A cache key as it is written to the log. Email addresses are shortened as in
 * other log lines, session ids and invite codes to their first characters. The
 * rest of the key stays, so that the entry can still be found.
 *
 * For log text only. Never read or write the cache with the result.
 */
export function cacheKeyForLog(key: string): string {
  const parts = key.split(':');
  return parts
    .map((part, index) => {
      if (part.includes('@')) return redactEmail(part) ?? '[REDACTED_EMAIL]';
      if (index > 0 && PRIVATE_AFTER.has(parts[index - 1])) {
        return part.length <= 8 ? '[REDACTED]' : `${part.slice(0, 4)}...[REDACTED]`;
      }
      return part;
    })
    .join(':');
}
