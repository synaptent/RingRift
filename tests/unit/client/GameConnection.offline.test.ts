import { SocketGameConnection } from '../../../src/client/services/GameConnection';
import type { Move, PlayerChoice } from '../../../src/shared/types/game';

const events = new Map<string, (reason?: string) => void>();
const mockSocket = {
  io: { on: jest.fn(), off: jest.fn() },
  connected: false,
  on: (event: string, listener: (reason?: string) => void) => events.set(event, listener),
  emit: jest.fn(),
  disconnect: jest.fn(),
  removeAllListeners: () => events.clear(),
};

jest.mock('socket.io-client', () => ({ io: () => mockSocket }));
jest.mock('../../../src/client/services/socketSession', () => ({
  bindSocketSession: () => () => undefined,
}));
jest.mock('../../../src/client/utils/socketBaseUrl', () => ({
  getSocketBaseUrl: () => 'https://example.invalid',
}));

const move: Move = {
  id: 'place',
  player: 1,
  type: 'place_ring',
  to: { x: 0, y: 1 },
  moveNumber: 1,
  thinkTime: 0,
  timestamp: new Date(0),
};
const choice: PlayerChoice = {
  id: 'order',
  type: 'line_order',
  gameId: 'room',
  playerNumber: 1,
  prompt: 'Order',
  options: [],
};

describe('offline actions', () => {
  let connection: SocketGameConnection;
  function join() {
    mockSocket.connected = true;
    events.get('connect')?.();
    expect(mockSocket.emit).toHaveBeenCalledTimes(1);
    expect(mockSocket.emit).toHaveBeenCalledWith('join_game', { gameId: 'room' });
    mockSocket.emit.mockClear();
  }

  beforeEach(async () => {
    connection = new SocketGameConnection({
      onGameState: jest.fn(),
      onGameOver: jest.fn(),
      onChoiceRequired: jest.fn(),
      onChoiceCanceled: jest.fn(),
      onChatMessage: jest.fn(),
      onError: jest.fn(),
      onDisconnect: jest.fn(),
    });
    await connection.connect('room');
    join();
  });

  afterEach(() => {
    connection.disconnect();
    mockSocket.connected = false;
  });

  it('reports a rejected choice even before the disconnect event', () => {
    mockSocket.connected = false;
    expect(connection.respondToChoice(choice, 'line')).toBe(false);
    expect(mockSocket.emit).not.toHaveBeenCalled();
  });

  it('leaves offline chat for explicit resubmission instead of enqueuing it', () => {
    mockSocket.connected = false;
    const submitted = connection.sendChatMessage('hello');
    expect(mockSocket.emit).not.toHaveBeenCalled();
    expect(submitted).toBe(false);
    events.get('disconnect')?.('transport close');
    expect(connection.sendChatMessage('hello')).toBe(false);
    expect(mockSocket.emit).not.toHaveBeenCalled();
    join();
    expect(connection.sendChatMessage('hello')).toBe(true);
    expect(mockSocket.emit).toHaveBeenCalledTimes(1);
    expect(mockSocket.emit).toHaveBeenCalledWith('chat_message', { gameId: 'room', text: 'hello' });
  });

  const actions = [
    {
      label: 'rematch request',
      send: () => connection.requestRematch(),
      event: 'rematch_request',
      expected: { gameId: 'room' },
    },
    {
      label: 'rematch acceptance',
      send: () => connection.respondToRematch('r1', true),
      event: 'rematch_respond',
      expected: { requestId: 'r1', accept: true },
    },
    {
      label: 'rematch decline',
      send: () => connection.respondToRematch('r1', false),
      event: 'rematch_respond',
      expected: { requestId: 'r1', accept: false },
    },
    {
      label: 'move',
      send: () => connection.submitMove(move),
      event: 'player_move',
      expected: { gameId: 'room' },
    },
    {
      label: 'recovery',
      send: () => connection.submitMove({ ...move, type: 'recovery_slide', id: 'slide' }),
      event: 'player_move_by_id',
      expected: { gameId: 'room', moveId: 'slide' },
    },
    {
      label: 'move by ID',
      send: () => connection.submitMoveById('move-id'),
      event: 'player_move_by_id',
      expected: { gameId: 'room', moveId: 'move-id' },
    },
    {
      label: 'choice',
      send: () => connection.respondToChoice(choice, { moveId: 'line' }),
      event: 'player_choice_response',
      expected: { choiceId: 'order', selectedOption: { moveId: 'line' } },
    },
    {
      label: 'AI fallback',
      send: () => connection.respondToAIFallback('offer', 'local'),
      event: 'ai_fallback_response',
      expected: { gameId: 'room', offerId: 'offer', action: 'local' },
    },
  ];

  it.each(actions)('sends $label only over a connected socket', ({ send, event, expected }) => {
    const sendOnline = () => {
      send();
      expect(mockSocket.emit).toHaveBeenCalledTimes(1);
      expect(mockSocket.emit).toHaveBeenCalledWith(event, expect.objectContaining(expected));
      mockSocket.emit.mockClear();
    };
    sendOnline();
    mockSocket.connected = false;
    send();
    expect(mockSocket.emit).not.toHaveBeenCalled();
    events.get('disconnect')?.('transport close');
    expect(connection.status).toBe('disconnected');
    expect(connection.gameId).toBe('room');
    send();
    expect(mockSocket.emit).not.toHaveBeenCalled();
    join();
    sendOnline();
  });

  describe('when waking after the ping deadline', () => {
    // Exercise the installed Socket.IO emit path, without opening any transport.
    const { Manager } = jest.requireActual<typeof import('socket.io-client')>('socket.io-client');

    function wakingSocket(writable = true) {
      const manager = new Manager({ autoConnect: false });
      const socket = manager.socket('/');
      const packet = jest.spyOn(manager, '_packet').mockImplementation(() => undefined);
      const expired = jest.fn(() => true);
      Object.assign(manager, { engine: { _hasPingExpired: expired, transport: { writable } } });
      socket.emit('join_game', { gameId: 'room' });
      const pendingJoin = socket.sendBuffer[0];
      expect(pendingJoin).toBeDefined();
      socket.connected = true;
      Object.assign(mockSocket, { sendBuffer: socket.sendBuffer });
      mockSocket.emit.mockImplementation(socket.emit.bind(socket));
      return { socket, expired, pendingJoin, packet };
    }

    afterEach(() => {
      mockSocket.emit.mockReset();
      Reflect.deleteProperty(mockSocket, 'sendBuffer');
    });

    it.each(actions)('does not replay a stale $label on the next connection', ({ send, event }) => {
      const { socket, expired, pendingJoin, packet } = wakingSocket();
      send();
      expect(expired).toHaveBeenCalled();
      expect(packet).not.toHaveBeenCalled();
      expect(socket.sendBuffer).toEqual([pendingJoin]);

      expired.mockReturnValue(false);
      send();
      expect(packet).toHaveBeenCalledTimes(1);
      expect(packet).toHaveBeenCalledWith(
        expect.objectContaining({ data: [event, expect.any(Object)] })
      );
      expect(socket.sendBuffer).toEqual([pendingJoin]);
    });

    it('still sends on a healthy but busy transport', () => {
      const { socket, expired, pendingJoin, packet } = wakingSocket(false);
      expired.mockReturnValue(false);
      connection.submitMove(move);
      expect(packet).toHaveBeenCalledTimes(1);
      expect(socket.sendBuffer).toEqual([pendingJoin]);
    });

    it('reports a dropped choice on wake without replaying it or disturbing the join', () => {
      const { socket, expired, pendingJoin, packet } = wakingSocket();
      expect(connection.respondToChoice(choice, 'line')).toBe(false);
      expect(socket.sendBuffer).toEqual([pendingJoin]);
      expect(packet).not.toHaveBeenCalled();

      expired.mockReturnValue(false);
      expect(connection.respondToChoice(choice, 'line')).toBe(true);
      expect(packet).toHaveBeenCalledTimes(1);
    });

    it('leaves an expired chat unsent for explicit retry', () => {
      const { socket, expired, pendingJoin, packet } = wakingSocket();
      expect(connection.sendChatMessage('my draft')).toBe(false);
      expect(socket.sendBuffer).toEqual([pendingJoin]);
      expired.mockReturnValue(false);
      expect(connection.sendChatMessage('my draft')).toBe(true);
      expect(packet).toHaveBeenCalledTimes(1);
    });
  });
});
