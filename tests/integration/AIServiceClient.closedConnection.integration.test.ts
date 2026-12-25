/**
 * @jest-environment-options {"customExportConditions":["node","node-addons"]}
 *
 * The AI service can close an idle connection just as the next move request is
 * sent on it. The request is then lost and must be sent once more.
 */
import { once } from 'node:events';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import { AIServiceClient } from '../../src/server/services/AIServiceClient';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';

const state = new CanonicalReplayEngine({
  gameId: 'closed-connection',
  boardType: 'hex8',
  numPlayers: 2,
  strictReplay: true,
}).getState();

type Reply = (res: ServerResponse, socket: Socket) => void;
const move: Reply = (res) =>
  res
    .writeHead(200, { 'Content-Type': 'application/json' })
    .end(JSON.stringify({ move: null, difficulty: 2, ai_type: 'heuristic' }));
const hangUp: Reply = (_res, socket) => socket.destroy();

/** A service that gives these replies in turn. It notes the connection and body of each request. */
async function withService(
  replies: Reply[],
  test: (client: AIServiceClient, requests: { socket: Socket; body: string }[]) => Promise<void>
) {
  const requests: { socket: Socket; body: string }[] = [];
  const server = createServer(async (req: IncomingMessage, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    requests.push({ socket: req.socket, body });
    replies[requests.length - 1](res, req.socket);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const { port } = server.address() as AddressInfo;
    const client = new AIServiceClient(`http://127.0.0.1:${port}`);
    // The shared Jest environment has XMLHttpRequest. The server does not.
    (client as any).client.defaults.adapter = 'http';
    await test(client, requests);
  } finally {
    server.closeAllConnections();
    server.close();
    await once(server, 'close');
  }
}

describe('a connection that the AI service closes', () => {
  beforeEach(() => AIServiceClient.resetMoveTrafficSnapshotForTest());

  it('gets the same request once more, on a new connection, for one answer', async () => {
    await withService([move, hangUp, move], async (client, requests) => {
      await client.getAIMove(state, 1, 2);
      await expect(client.getAIMove(state, 1, 2)).resolves.toMatchObject({ ai_type: 'heuristic' });

      const [first, lost, again] = requests;
      expect(requests).toHaveLength(3);
      expect(lost.socket).toBe(first.socket);
      expect(again.socket).not.toBe(first.socket);
      expect(again.body).toBe(lost.body);
      expect(client.getCircuitBreakerStatus()).toMatchObject({ failureCount: 0 });
      expect(AIServiceClient.getMoveTrafficSnapshotForTest()).toMatchObject({
        totalRequests: 2,
        successfulResponses: 2,
        erroredResponses: 0,
      });
    });
  });

  it('gets no third request', async () => {
    await withService([move, hangUp, hangUp, move], async (client, requests) => {
      await client.getAIMove(state, 1, 2);
      await expect(client.getAIMove(state, 1, 2)).rejects.toMatchObject({
        code: 'AI_SERVICE_ERROR',
      });
      expect(requests).toHaveLength(3);
    });
  });

  it.each<[string, Reply[]]>([
    ['was new', [hangUp, move]],
    [
      'had begun to answer',
      [
        move,
        (res, socket) => {
          res.writeHead(200, { 'Content-Length': '100' });
          res.write('{"move":', () => setTimeout(() => socket.destroy(), 50));
        },
        move,
      ],
    ],
    [
      'broke during the search',
      [move, (_res, socket) => setTimeout(() => socket.destroy(), 1_200), move],
    ],
  ])('gets no second request if it %s', async (_name, replies) => {
    await withService(replies, async (client, requests) => {
      if (replies.length > 2) await client.getAIMove(state, 1, 2);
      await expect(client.getAIMove(state, 1, 2)).rejects.toMatchObject({ statusCode: 502 });
      expect(requests).toHaveLength(replies.length - 1);
    });
  });

  it('gets no second request once the turn is canceled', async () => {
    const turn = new AbortController();
    const reason = new Error('turn replaced');
    const cancel: Reply = (_res, socket) => {
      turn.abort(reason);
      socket.destroy();
    };
    await withService([move, cancel, move], async (client, requests) => {
      await client.getAIMove(state, 1, 2);
      const options = { signal: turn.signal };
      await expect(client.getAIMove(state, 1, 2, undefined, undefined, options)).rejects.toBe(
        reason
      );
      expect(requests).toHaveLength(2);
    });
  });
});
