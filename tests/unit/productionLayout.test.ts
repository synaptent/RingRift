import { nonPagePaths } from '../../src/shared/utils/spaNavigation';
/** Package tests work on a clean checkout, before dist exists. */
import express from 'express';
import request from 'supertest';
import { tmpdir } from 'node:os';
import { serveClientAssets, serveClientRoute } from '../../src/server/middleware/serveClientRoute';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';

const root = resolve(__dirname, '../..');
const read = (file: string) => readFileSync(resolve(root, file), 'utf8');
const pkg = JSON.parse(read('package.json'));
const { outDir, rootDir } = JSON.parse(read('tsconfig.server.json')).compilerOptions;
const docker = read('Dockerfile');
const [builder, runtime] = docker.split(/^FROM .* AS runtime$/m);
const entry = join(outDir, relative(rootDir, 'src/server/index.js')).replaceAll('\\', '/');

it('starts the server emitted by the TypeScript build from npm and the image', () => {
  expect(pkg.main).toBe(entry);
  expect(pkg.scripts.start).toBe('node ' + entry);
  const command = runtime.match(/^CMD (\[.*\])$/m)?.[1];
  expect(command && JSON.parse(command)).toEqual(['node', entry]);
});

it('copies the client credential scan into the build stage before invoking it', () => {
  const gate = pkg.scripts['verify:bundle-secrets'].split(' ').at(-1);
  expect(pkg.scripts['build:client']).toContain('verify:bundle-secrets');
  const build = builder.indexOf('RUN npm run build');
  expect(build).toBeGreaterThan(0);
  expect(builder.slice(0, build)).toContain('COPY ' + gate + ' ./' + gate);
  expect(read(gate)).toContain('dist/client');
});

it('packages the Prisma configuration used by both compose migration commands', () => {
  for (const env of ['production', 'staging']) {
    expect(read('docker-compose.' + env + '.yml')).toContain(
      'prisma migrate deploy && node ' + entry
    );
  }
  expect(runtime).toMatch(/^COPY .*\/app\/prisma\.config\.ts \.\/prisma\.config\.ts$/m);
});

it.each([
  '/health',
  '/readyz',
  '/api?x',
  '/socket.io/',
  '/metrics',
  '/assets/old.js',
  '/scenarios/vectors/missing.json',
  '/puzzles/stale.json',
  '/puzzles/stale.json?version=2',
  '/puzzles/bank/missing',
  '/sw.js',
  '/stats.html?x',
  '/.env',
  '/js/.hidden',
])('keeps %s out of the HTML fallback', (path) => {
  expect(nonPagePaths.some((rule) => rule.test(path))).toBe(true);
});
it.each([
  '/',
  '/lobby',
  '/game/abc',
  '/player/a.b',
  '/sandbox?file=test.json',
  '/puzzles',
  '/puzzles/',
  '/puzzles/hex8_2p_9aad35fe-868_56',
  '/puzzles/unknown/?from=example.json',
  '/help/lines',
])('retains %s as an app route', (path) => {
  expect(nonPagePaths.some((rule) => rule.test(path))).toBe(false);
});

it('serves only HTML navigations from a build under a hidden checkout directory', async () => {
  const dir = mkdtempSync(join(tmpdir(), '.rr-web-'));
  try {
    const client = join(dir, 'client');
    mkdirSync(client);
    mkdirSync(join(client, 'puzzles'));
    mkdirSync(join(client, 'assets'));
    writeFileSync(join(client, 'puzzles', 'sample.json'), '[]');
    writeFileSync(join(client, 'index.html'), '<title>RingRift</title>');
    writeFileSync(join(client, '.secret'), 'test sentinel');
    const app = express();
    app.use(serveClientAssets(client));
    app.get('/{*path}', serveClientRoute(client));
    for (const link of [
      '/login',
      '/lobby',
      '/sandbox',
      '/game/abc',
      '/puzzles',
      '/puzzles?id=trial',
      '/puzzles/hex8_2p_9aad35fe-868_56',
    ]) {
      await request(app)
        .get(link)
        .set('Accept', 'text/html')
        .expect(200, '<title>RingRift</title>');
    }
    for (const link of [
      '/.secret',
      '/api/missing',
      '/assets/stale.js',
      '/assets',
      '/puzzles/missing.json',
    ]) {
      await request(app).get(link).set('Accept', 'text/html').expect(404);
    }
    await request(app).get('/puzzles/sample.json').expect(200, []);
    await request(app).get('/lobby').set('Accept', 'application/json').expect(404);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
