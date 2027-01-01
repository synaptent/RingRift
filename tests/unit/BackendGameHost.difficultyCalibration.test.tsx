import { EventEmitter } from 'events';
import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../src/client/contexts/AuthContext';
import { GameProvider } from '../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../src/client/pages/BackendGameHost';
import {
  clearDifficultyCalibrationSession,
  getDifficultyCalibrationSession,
  sendDifficultyCalibrationEvent,
} from '../../src/client/utils/difficultyCalibrationTelemetry';
import { serializeBoardState } from '../../src/shared/engine/contracts/serialization';
import { scorePosition } from '../../src/shared/engine/finalScore';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { createTestPlayer } from '../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));
jest.mock('../../src/client/utils/difficultyCalibrationTelemetry', () => ({
  clearDifficultyCalibrationSession: jest.fn(),
  getDifficultyCalibrationSession: jest.fn(),
  sendDifficultyCalibrationEvent: jest.fn(),
}));

const session = {
  boardType: 'square8',
  numPlayers: 2,
  difficulty: 4,
  isCalibrationOptIn: true,
} as const;

function openGame(viewer: 'player' | 'spectator' = 'player') {
  const game = createInitialGameState(
    'game-123',
    'square8',
    [createTestPlayer(1), createTestPlayer(2, { type: 'ai', aiProfile: { difficulty: 4 } })],
    { initialTime: 600, increment: 0, type: 'blitz' },
    false,
    1,
    rulesForNewGame('square8', 2)
  );
  const user = viewer === 'spectator' ? { id: 'spectator' } : game.players[0];
  jest.mocked(useAuth).mockReturnValue({ user } as unknown as ReturnType<typeof useAuth>);
  const socket = Object.assign(new EventEmitter(), {
    io: new EventEmitter(),
    connected: true,
    disconnect: jest.fn(),
  });
  jest.mocked(io).mockReturnValueOnce(socket as unknown as ReturnType<typeof io>);
  render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={game.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    socket.emit('connect');
  });
  const finalBoard = {
    ...game,
    board: serializeBoardState(game.board),
    gameStatus: 'completed',
    currentPhase: 'game_over',
    winner: 1,
  };
  return () =>
    act(() => {
      socket.emit('game_over', {
        type: 'game_over',
        data: {
          gameId: game.id,
          gameState: finalBoard,
          gameResult: { reason: 'resignation', winner: 1, finalScore: scorePosition(game) },
        },
        timestamp: new Date().toISOString(),
      });
    });
}

beforeEach(() => {
  jest.clearAllMocks();
  jest.mocked(getDifficultyCalibrationSession).mockReturnValue(session);
});

it('reports one opted-in win even when the room repeats the result', () => {
  const finish = openGame();
  expect(sendDifficultyCalibrationEvent).not.toHaveBeenCalled();
  finish();
  expect(getDifficultyCalibrationSession).toHaveBeenCalledWith('game-123');
  expect(clearDifficultyCalibrationSession).toHaveBeenCalledWith('game-123');
  expect(sendDifficultyCalibrationEvent).toHaveBeenCalledWith(
    expect.objectContaining({
      ...session,
      type: 'difficulty_calibration_game_completed',
      result: 'win',
    })
  );
  finish();
  expect(sendDifficultyCalibrationEvent).toHaveBeenCalledTimes(1);
  expect(clearDifficultyCalibrationSession).toHaveBeenCalledTimes(1);
});

it.each([
  { viewer: 'spectator', isCalibrationOptIn: true },
  { viewer: 'player', isCalibrationOptIn: false },
] as const)(
  'shows the result without consuming the session ($viewer, opt-in $isCalibrationOptIn)',
  ({ viewer, isCalibrationOptIn }) => {
    jest
      .mocked(getDifficultyCalibrationSession)
      .mockReturnValue({ ...session, isCalibrationOptIn });
    const finish = openGame(viewer);
    finish();
    expect(screen.getByRole('dialog')).toBeVisible();
    expect(clearDifficultyCalibrationSession).not.toHaveBeenCalled();
    expect(sendDifficultyCalibrationEvent).not.toHaveBeenCalled();
  }
);
