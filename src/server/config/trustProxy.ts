/** Express "trust proxy" setting: who may tell us the client's address. */

/** Loopback and private networks: nginx or a tunnel client next to the app. */
const PRIVATE_PROXIES = ['loopback', 'linklocal', 'uniquelocal'];

/**
 * Parse TRUST_PROXY.
 *
 * - unset, empty or `true`: trust proxies on loopback and private networks
 * - `false`: trust nobody, use the socket address
 * - a whole number: how many proxies sit in front of the app
 * - otherwise a comma-separated list of addresses, CIDR ranges or Express names
 *
 * Express's own `true` is never returned. It takes the first X-Forwarded-For
 * entry, which the client can write, so a forged header would dodge every
 * per-address rate limit and login lockout.
 */
export function parseTrustProxy(value: string | undefined): false | number | string[] {
  const setting = value?.trim() ?? '';
  if (setting === '' || setting.toLowerCase() === 'true') return [...PRIVATE_PROXIES];
  if (setting.toLowerCase() === 'false') return false;
  if (/^\d+$/.test(setting)) {
    const hops = Number(setting);
    if (!Number.isSafeInteger(hops)) {
      throw new RangeError('Invalid TRUST_PROXY hop count');
    }
    return hops;
  }
  const entries = setting
    .split(',')
    .map((entry) => entry.trim())
    .filter(Boolean);
  if (entries.length === 0) {
    throw new Error('Invalid TRUST_PROXY setting: empty proxy list');
  }
  return entries;
}
