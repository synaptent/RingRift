/**
 * Safety & correctness regression tests for:
 * - src/server/game/decisionTimeoutPolicy.ts
 * - src/client/utils/chainPuzzle.ts
 * - src/client/utils/difficultyCalibrationTelemetry.ts
 *
 * @jest-environment jsdom
 */

import { selectTimeoutMove } from '../../src/server/game/decisionTimeoutPolicy';
import { winningMove } from '../../src/client/utils/chainPuzzle';
import api from '../../src/client/services/api';
import {
  clearDifficultyCalibrationSession,
  getDifficultyCalibrationSession,
  sendDifficultyCalibrationEvent,
  storeDifficultyCalibrationSession,
} from '../../src/client/utils/difficultyCalibrationTelemetry';
import type { GameState, Move } from '../../src/shared/types/game';
import type { DifficultyCalibrationEventPayload } from '../../src/shared/telemetry/difficultyCalibrationEvents';

jest.mock('../../src/client/services/api', () => ({
  __esModule: true,
  default: { post: jest.fn() },
}));

describe('decisionTimeoutPolicy safety regressions', () => {
  it('breaks ties deterministically independent of input order even when move.id is missing or coordinates are NaN', () => {
    const withId = {
      id: 'm1',
      type: 'continue_capture_segment',
      player: 1,
      from: { x: 0, y: 0 },
      to: { x: 2, y: 2 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;
    const withoutId = {
      id: undefined as unknown as string,
      type: 'continue_capture_segment',
      player: 1,
      from: { x: 0, y: 0 },
      to: { x: 2, y: 2 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;

    const firstOrder = selectTimeoutMove([withId, withoutId], ['continue_capture_segment']);
    const secondOrder = selectTimeoutMove([withoutId, withId], ['continue_capture_segment']);
    expect(firstOrder).toBe(secondOrder);

    const nanPos = {
      id: 'nan',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: Number.NaN, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;
    const zeroPos = {
      id: 'zero',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;
    // NaN coordinate normalizes to 0, so tie breaks by ID ('nan' < 'zero') regardless of order
    expect(selectTimeoutMove([zeroPos, nanPos], ['eliminate_rings_from_stack'])).toBe(nanPos);
    expect(selectTimeoutMove([nanPos, zeroPos], ['eliminate_rings_from_stack'])).toBe(nanPos);
  });
});

describe('chainPuzzle winningMove safety regressions', () => {
  it('returns undefined immediately for non-positive or non-integer remaining counts instead of recursing infinitely', () => {
    const fakeState = {
      gameStatus: 'active',
      currentPhase: 'movement',
    } as unknown as GameState;

    expect(winningMove(fakeState, 0)).toBeUndefined();
    expect(winningMove(fakeState, -3)).toBeUndefined();
    expect(winningMove(fakeState, Number.NaN)).toBeUndefined();
    expect(winningMove(fakeState, 1.5)).toBeUndefined();
  });
});

describe('difficultyCalibrationTelemetry safety regressions', () => {
  const mockedPost = (api as unknown as { post: jest.Mock }).post;

  beforeEach(() => {
    mockedPost.mockReset();
    (globalThis as Record<string, unknown>).__VITE_ENV__ = {};
    window.sessionStorage.clear();
  });

  it('respects case-insensitive and padded false/0 opt-out env flags', async () => {
    (globalThis as Record<string, unknown>).__VITE_ENV__ = {
      VITE_DIFFICULTY_CALIBRATION_TELEMETRY_ENABLED: ' FALSE ',
    };

    const event: DifficultyCalibrationEventPayload = {
      type: 'difficulty_calibration_game_started',
      boardType: 'square8',
      numPlayers: 2,
      difficulty: 4,
      isCalibrationOptIn: true,
    };
    await sendDifficultyCalibrationEvent(event);
    expect(mockedPost).not.toHaveBeenCalled();
  });

  it('ignores blank gameId and refuses to store or transmit invalid calibration metadata', async () => {
    storeDifficultyCalibrationSession('   ', {
      boardType: 'square8',
      numPlayers: 2,
      difficulty: 4,
      isCalibrationOptIn: true,
    });
    expect(window.sessionStorage.length).toBe(0);
    expect(getDifficultyCalibrationSession('   ')).toBeNull();
    clearDifficultyCalibrationSession('   ');

    // Invalid difficulty (99) should not be persisted
    storeDifficultyCalibrationSession('game-1', {
      boardType: 'square8',
      numPlayers: 2,
      difficulty: 99,
      isCalibrationOptIn: true,
    });
    expect(window.sessionStorage.length).toBe(0);

    // Invalid calibration payload should not be posted to backend
    await sendDifficultyCalibrationEvent({
      type: 'difficulty_calibration_game_started',
      boardType: 'square8',
      numPlayers: 2,
      difficulty: 99,
      isCalibrationOptIn: true,
    });
    expect(mockedPost).not.toHaveBeenCalled();
  });
});
