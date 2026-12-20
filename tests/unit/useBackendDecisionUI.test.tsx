/**
 * Unit tests for useBackendDecisionUI.
 *
 * usePendingChoice is replaced by a stub returning a literal object (the whole
 * useGameActions module is mocked, so importing it does not pull in the game
 * context). The wrapper hook itself is real.
 *
 * NOTE(owner): the wrapper's respondToChoice has no guard of its own and calls
 * respond whether or not a choice is pending. The real respond from
 * usePendingChoice only forwards when pendingChoice is set
 * (src/client/hooks/useGameActions.ts:361-367), so with no pending choice the
 * real call is a no-op; the stub used here cannot show that, only that the
 * wrapper still calls respond.
 *
 * @jest-environment jsdom
 */

import { renderHook } from '@testing-library/react';
import type { PlayerChoice } from '../../src/shared/types/game';
import type { PendingChoiceView } from '../../src/client/hooks/useGameActions';
import { useBackendDecisionUI } from '../../src/client/hooks/useBackendDecisionUI';

interface PendingChoiceStub {
  choice: PlayerChoice | null;
  deadline: number | null;
  timeRemaining: number | null;
  view: PendingChoiceView | null;
  respond: jest.Mock;
}

let mockPending: PendingChoiceStub;

jest.mock('../../src/client/hooks/useGameActions', () => ({
  usePendingChoice: () => mockPending,
}));

function makeChoice(id: string): PlayerChoice {
  return {
    id,
    gameId: 'g1',
    playerNumber: 1,
    type: 'line_order',
    prompt: `prompt-${id}`,
    options: [{ lineId: 'l1', markerPositions: [{ x: 0, y: 0 }], moveId: 'm1' }],
  };
}

// The hook only passes the view through, so a narrow cast stands in for a full view model.
function makeView(choice: PlayerChoice): PendingChoiceView {
  return {
    choice,
    viewModel: {} as PendingChoiceView['viewModel'],
    timeRemainingMs: 4321,
    isExpiredClientSide: false,
  };
}

const pending = makeChoice('pending-1');
const view = makeView(pending);

beforeEach(() => {
  mockPending = {
    choice: pending,
    deadline: 1700000000000,
    timeRemaining: 4321,
    view,
    respond: jest.fn(),
  };
});

describe('useBackendDecisionUI', () => {
  it('maps the pending-choice fields to the renamed keys', () => {
    const { result } = renderHook(() => useBackendDecisionUI());
    expect(result.current.pendingChoice).toBe(pending);
    expect(result.current.choiceDeadline).toBe(1700000000000);
    expect(result.current.choiceTimeRemainingMs).toBe(4321);
    expect(result.current.pendingChoiceView).toBe(view);
  });

  it('keeps deadline and time remaining distinct when they differ', () => {
    mockPending = { ...mockPending, deadline: 111, timeRemaining: 222 };
    const { result } = renderHook(() => useBackendDecisionUI());
    expect(result.current.choiceDeadline).toBe(111);
    expect(result.current.choiceTimeRemainingMs).toBe(222);
  });

  it('passes nulls through', () => {
    mockPending = { ...mockPending, choice: null, deadline: null, timeRemaining: null, view: null };
    const { result } = renderHook(() => useBackendDecisionUI());
    expect(result.current.pendingChoice).toBeNull();
    expect(result.current.choiceDeadline).toBeNull();
    expect(result.current.choiceTimeRemainingMs).toBeNull();
    expect(result.current.pendingChoiceView).toBeNull();
  });

  describe('respondToChoice', () => {
    it('calls respond once with exactly the option object', () => {
      const option = { lineId: 'l9', markerPositions: [], moveId: 'm9' };
      const { result } = renderHook(() => useBackendDecisionUI());
      result.current.respondToChoice(pending, option);
      expect(mockPending.respond).toHaveBeenCalledTimes(1);
      expect(mockPending.respond.mock.calls[0]).toHaveLength(1);
      expect(mockPending.respond.mock.calls[0][0]).toBe(option);
    });

    it('ignores a choice argument that differs from the pending one', () => {
      const other = makeChoice('other-2');
      const option = { lineId: 'l9', markerPositions: [], moveId: 'm9' };
      const { result } = renderHook(() => useBackendDecisionUI());
      result.current.respondToChoice(other, option);
      expect(mockPending.respond).toHaveBeenCalledTimes(1);
      expect(mockPending.respond.mock.calls[0][0]).toBe(option);
      expect(mockPending.respond.mock.calls[0][0]).not.toBe(other);
    });

    it('still calls respond when the choice argument is undefined', () => {
      const option = { lineId: 'l9', markerPositions: [], moveId: 'm9' };
      const { result } = renderHook(() => useBackendDecisionUI());
      // Deliberate cast: the wrapper's signature requires a choice, but the argument is ignored.
      result.current.respondToChoice(undefined as unknown as PlayerChoice, option);
      expect(mockPending.respond).toHaveBeenCalledTimes(1);
      expect(mockPending.respond.mock.calls[0][0]).toBe(option);
    });

    it('still calls respond when no choice is pending (no guard in the wrapper)', () => {
      mockPending = { ...mockPending, choice: null, view: null };
      const option = { lineId: 'l9', markerPositions: [], moveId: 'm9' };
      const { result } = renderHook(() => useBackendDecisionUI());
      result.current.respondToChoice(pending, option);
      expect(mockPending.respond).toHaveBeenCalledTimes(1);
      expect(mockPending.respond.mock.calls[0][0]).toBe(option);
    });

    it('keeps the handler stable for ticks and replaces it for a new responder', () => {
      const { result, rerender } = renderHook(() => useBackendDecisionUI());
      const first = result.current.respondToChoice;
      mockPending = { ...mockPending, timeRemaining: 1000 };
      rerender();
      expect(result.current.respondToChoice).toBe(first);
      const previous = mockPending.respond;
      const next = makeChoice('new');
      mockPending = { ...mockPending, choice: next, respond: jest.fn() };
      rerender();
      expect(result.current.respondToChoice).not.toBe(first);
      result.current.respondToChoice(next, next.options[0]);
      expect(mockPending.respond).toHaveBeenCalledWith(next.options[0]);
      expect(previous).not.toHaveBeenCalled();
    });
  });
});
