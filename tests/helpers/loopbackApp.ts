import { once } from 'node:events';
import { createServer, type RequestListener, type Server } from 'node:http';

/**
 * Supertest connects to 127.0.0.1 but normally starts a wildcard listener
 * for each request. Bind that exact address before sending any requests.
 * A quota test must also exercise the same listener throughout its run.
 */
export function useLoopbackApp(factory: () => RequestListener): () => Server {
  let server: Server | undefined;
  beforeEach(async () => {
    server = createServer(factory());
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
  });
  afterEach(async () => {
    if (server?.listening) {
      const closed = once(server, 'close');
      server.close();
      await closed;
    }
    server = undefined;
  });
  return () => {
    if (!server?.listening) throw new Error('Test server is not listening');
    return server;
  };
}
