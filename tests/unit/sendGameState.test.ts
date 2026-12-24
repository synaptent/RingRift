/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
// A slow client keeps only the newest state waiting. Real Socket.IO on both ends.
import { createServer } from 'http';
import type { AddressInfo } from 'net';
import { Server, type Socket } from 'socket.io';
import { io as connect, type Socket as ClientSocket } from 'socket.io-client';
import { sendGameState } from '../../src/server/game/sendGameState';
import type { GameStateUpdateMessage } from '../../src/shared/types/websocket';

type Engine = { transport: { writable: boolean }; flush: () => void; writeBuffer: unknown[] };

const state = (move: number, gameId = 'g', autoResolved = false) =>
  ({
    type: 'game_update',
    data: {
      gameId,
      gameState: { move },
      validMoves: [],
      ...(autoResolved && { meta: { diffSummary: { decisionAutoResolved: {} } } }),
    },
    timestamp: '',
  }) as unknown as GameStateUpdateMessage;

describe('sendGameState', () => {
  let io: Server;
  let client: ClientSocket;
  let socket: Socket;
  let engine: Engine;
  let received: string[];

  beforeEach(async () => {
    const http = createServer();
    io = new Server(http);
    const joined = new Promise<Socket>((resolve) => io.on('connection', resolve));
    await new Promise<void>((resolve) => http.listen(0, '127.0.0.1', resolve));
    client = connect(`http://127.0.0.1:${(http.address() as AddressInfo).port}`, {
      transports: ['websocket'],
    });
    received = [];
    client.onAny((event: string, body: GameStateUpdateMessage) => {
      const move = (body?.data?.gameState as unknown as { move: number })?.move;
      received.push(move === undefined ? event : `${event} ${body.data.gameId}${move}`);
    });
    socket = await joined;
    await socket.join('g');
    engine = socket.conn as unknown as Engine;
  });

  afterEach(async () => {
    client.close();
    await io.close();
  });

  const pause = () => {
    engine.transport.writable = false;
  };
  const resume = async () => {
    engine.transport.writable = true;
    engine.flush();
    const done = new Promise<void>((resolve) => client.once('done', () => resolve()));
    socket.emit('done');
    await done;
    received = received.filter((event) => event !== 'done');
  };

  it('sends every state to a client that keeps up', async () => {
    for (const move of [1, 2, 3]) {
      sendGameState(socket, state(move));
      await resume();
    }
    expect(received).toEqual(['game_state g1', 'game_state g2', 'game_state g3']);
  });

  it('keeps one state waiting, however many moves are played', async () => {
    pause();
    for (let move = 1; move <= 100; move++) sendGameState(socket, state(move));
    expect(engine.writeBuffer).toHaveLength(1);
    await resume();
    expect(received).toEqual(['game_state g100']);
  });

  it('never drops or reorders any other message', async () => {
    pause();
    sendGameState(socket, state(1));
    io.to('g').emit('player_choice_required');
    sendGameState(socket, state(2));
    socket.emit('error');
    sendGameState(socket, state(3));
    io.to('g').emit('player_choice_required');
    io.to('g').emit('game_over');
    await resume();
    expect(received).toEqual([
      'player_choice_required',
      'error',
      'game_state g3',
      'player_choice_required',
      'game_over',
    ]);
  });

  it('keeps a state that says a choice was made for the player', async () => {
    pause();
    sendGameState(socket, state(1));
    sendGameState(socket, state(2, 'g', true));
    sendGameState(socket, state(3));
    sendGameState(socket, state(4));
    await resume();
    expect(received).toEqual(['game_state g2', 'game_state g4']);
  });

  it('does not replace the state of another game', async () => {
    pause();
    sendGameState(socket, state(1, 'g'));
    sendGameState(socket, state(1, 'h'));
    await resume();
    expect(received).toEqual(['game_state g1', 'game_state h1']);
  });
});
