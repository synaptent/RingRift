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

  it.each([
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
  ])('sends $label only over a connected socket', ({ send, event, expected }) => {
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
});
