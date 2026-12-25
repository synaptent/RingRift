import express from 'express';
import request from 'supertest';
import { parseTrustProxy } from '../../../src/server/config/trustProxy';

async function clientIp(setting: string | undefined, forwardedFor: string): Promise<string> {
  const app = express();
  app.set('trust proxy', parseTrustProxy(setting));
  app.get('/ip', (req, res) => {
    res.send(req.ip);
  });
  const res = await request(app).get('/ip').set('X-Forwarded-For', forwardedFor);
  return res.text.replace('::ffff:', '');
}

describe('parseTrustProxy', () => {
  it.each([undefined, '', 'true', 'TRUE'])(
    'with %p, uses the address added by the nearest proxy and ignores forged entries',
    async (setting) => {
      expect(await clientIp(setting, '198.51.100.9, 203.0.113.7')).toBe('203.0.113.7');
      expect(await clientIp(setting, '198.51.100.9, 203.0.113.7, 10.0.0.5')).toBe('203.0.113.7');
    }
  );

  it('uses the socket address when nothing is trusted', async () => {
    expect(await clientIp('false', '203.0.113.7')).toBe('127.0.0.1');
  });

  it('counts proxies when given a number', async () => {
    expect(await clientIp('2', '198.51.100.9, 203.0.113.7, 192.0.2.1')).toBe('203.0.113.7');
  });

  it('accepts a list of addresses and ranges', async () => {
    expect(await clientIp('loopback, 192.0.2.0/24', '203.0.113.7, 192.0.2.1')).toBe('203.0.113.7');
  });

  it('rejects a misspelt setting instead of trusting it', () => {
    const app = express();
    expect(() => app.set('trust proxy', parseTrustProxy('yes'))).toThrow();
  });
});
