import { once } from 'node:events';
import { createServer } from 'node:http';
import { AIServiceClient } from '../../src/server/services/AIServiceClient';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';

it('aborts the underlying HTTP request and allows another move immediately', async () => {
  let requests = 0;
  let closed!: () => void;
  const disconnected = new Promise<void>((resolve) => {
    closed = resolve;
  });
  const controller = new AbortController();
  const reason = new Error('turn replaced');
  const server = createServer((req, res) => {
    req.resume();
    // The shared Jest environment uses XMLHttpRequest with CORS preflight.
    res.setHeader('Access-Control-Allow-Origin', '*');
    if (req.method === 'OPTIONS') {
      res.setHeader('Access-Control-Allow-Methods', 'POST');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-Request-Id');
      res.writeHead(204);
      res.end();
      return;
    }
    if (++requests === 1) {
      res.once('close', closed);
      controller.abort(reason);
      return;
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ move: null, difficulty: 2, ai_type: 'heuristic' }));
  });
  const state = new CanonicalReplayEngine({
    gameId: 'cancel-loopback',
    boardType: 'hex8',
    numPlayers: 2,
    strictReplay: true,
  }).getState();
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const safeguard = setTimeout(() => server.closeAllConnections(), 3000);
  try {
    const address = server.address();
    if (!address || typeof address === 'string') throw new Error('no loopback address');
    const client = new AIServiceClient('http://127.0.0.1:' + address.port);
    AIServiceClient.resetMoveTrafficSnapshotForTest();
    await expect(
      client.getAIMove(state, 1, 10, undefined, undefined, { signal: controller.signal })
    ).rejects.toBe(reason);
    await disconnected;
    expect(AIServiceClient.getInFlightRequestsForTest()).toBe(0);
    await expect(client.getAIMove(state, 1, 2)).resolves.toMatchObject({ ai_type: 'heuristic' });
    expect(requests).toBe(2);
    expect(client.getCircuitBreakerStatus()).toMatchObject({ isOpen: false, failureCount: 0 });
    expect(AIServiceClient.getMoveTrafficSnapshotForTest()).toMatchObject({
      totalRequests: 2,
      canceledRequests: 1,
      erroredResponses: 0,
      successfulResponses: 1,
    });
  } finally {
    clearTimeout(safeguard);
    server.closeAllConnections();
    server.close();
    await once(server, 'close');
  }
});
