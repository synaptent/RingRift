import '@testing-library/jest-dom';
import { EventEmitter } from 'events';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import {
  BackendDecisionClock,
  TimedChoiceDialog,
  useCurrentDecision,
} from '../../../src/client/components/backend/BackendDecisionClock';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { useBackendConnectionShell } from '../../../src/client/hooks/useBackendConnectionShell';
import { serializeBoardState } from '../../../src/shared/engine/contracts/serialization';
import type { LineRewardChoice } from '../../../src/shared/types/game';
import { createTestGameState } from '../../utils/fixtures';

const mockOpen = jest.fn();
jest.mock('socket.io-client', () => ({ io: () => mockOpen() }));
jest.mock('../../../src/client/services/api', () => ({ refreshAccessToken: jest.fn() }));
jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn() }),
}));

const game = createTestGameState({
  numPlayers: 3,
  currentPlayer: 1,
  currentPhase: 'line_processing',
});
const gameId = game.id;
const gameState = { ...game, board: serializeBoardState(game.board) };
const choice: LineRewardChoice = {
  id: 'line',
  gameId,
  playerNumber: 1,
  type: 'line_reward_option',
  prompt: 'Choose line reward',
  timeoutMs: 20_000,
  options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
};

function Decision() {
  const { pendingChoice, choiceDeadline, respondToChoice } = useCurrentDecision();
  return (
    <TimedChoiceDialog
      choice={pendingChoice}
      deadline={choiceDeadline}
      onSelectOption={respondToChoice}
    />
  );
}

function Room() {
  useBackendConnectionShell(gameId);
  return (
    <BackendDecisionClock>
      <Decision />
    </BackendDecisionClock>
  );
}

function session() {
  // Feed the server events locally. Exercise the installed Socket.IO send buffer
  // with no actual transport, and capture only packets that leave that buffer.
  const { Manager } = jest.requireActual<typeof import('socket.io-client')>('socket.io-client');
  const manager = new Manager({ autoConnect: false });
  const socket = manager.socket('/');
  socket.connected = true;
  const expired = jest.fn(() => false);
  Object.assign(manager, { engine: { _hasPingExpired: expired, transport: { writable: true } } });
  const packet = jest.spyOn(manager, '_packet').mockImplementation(() => undefined);
  const events = new EventEmitter();
  const receive = events.emit.bind(events);
  const wire = Object.assign(events, {
    io: new EventEmitter(),
    disconnect: jest.fn(),
    connected: true,
    emit: socket.emit.bind(socket),
    sendBuffer: socket.sendBuffer,
  });
  mockOpen.mockReturnValueOnce(wire);
  render(
    <GameProvider>
      <Room />
    </GameProvider>
  );
  function enter() {
    wire.connected = true;
    receive('connect');
    receive('game_state', {
      type: 'game_update',
      data: { gameId, gameState },
      timestamp: new Date().toISOString(),
    });
    receive('player_choice_required', { ...choice });
  }
  act(() => {
    enter();
  });
  const rejoin = () =>
    act(() => {
      wire.connected = false;
      receive('disconnect', 'transport close');
      wire.io.emit('reconnect_attempt', 1);
      expired.mockReturnValue(false);
      enter();
    });
  return { rejoin, packet, socket, receive, expired };
}

beforeEach(() => {
  jest.useFakeTimers();
  jest.clearAllMocks();
});
afterEach(() => {
  jest.useRealTimers();
});

it('restarts a reissued clock when a transport loss and fresh offer render together', () => {
  const { rejoin, receive } = session();
  act(() => {
    receive('decision_phase_timeout_warning', {
      type: 'decision_phase_timeout_warning',
      data: { gameId, playerNumber: 1, phase: 'line_processing', remainingMs: 3000 },
      timestamp: new Date().toISOString(),
    });
  });
  act(() => {
    jest.advanceTimersByTime(3000);
  });
  expect(screen.getByRole('timer')).toHaveTextContent('Time left0s');
  rejoin();
  expect(screen.getByRole('timer')).toHaveTextContent('Time left20s');
  expect(screen.getByRole('timer')).not.toHaveAttribute('data-server-capped');
});

it('warns on an expired send and sends only the new selection after rejoining', () => {
  const { rejoin, packet, socket, expired } = session();
  packet.mockClear();
  expired.mockReturnValue(true);
  fireEvent.click(screen.getAllByRole('option')[0]);
  expect(packet).not.toHaveBeenCalled();
  expect(socket.sendBuffer).toHaveLength(0);
  expect(screen.queryByRole('listbox')).toBeNull();
  expect(toast.error).toHaveBeenCalledWith(
    expect.stringContaining('Choice not sent'),
    expect.any(Object)
  );

  rejoin();
  expect(packet).toHaveBeenCalledTimes(1);
  expect(packet).toHaveBeenCalledWith(expect.objectContaining({ data: ['join_game', { gameId }] }));
  fireEvent.click(screen.getAllByRole('option')[1]);
  expect(packet).toHaveBeenCalledTimes(2);
  expect(packet).toHaveBeenLastCalledWith(
    expect.objectContaining({
      data: [
        'player_choice_response',
        expect.objectContaining({ choiceId: choice.id, selectedOption: choice.options[1] }),
      ],
    })
  );
  expect(toast.error).toHaveBeenCalledTimes(1);
});
