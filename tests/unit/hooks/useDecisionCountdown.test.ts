import { renderHook } from '@testing-library/react';
import {
  useDecisionCountdown,
  type UseDecisionCountdownArgs,
} from '../../../src/client/hooks/useDecisionCountdown';
import type { PlayerChoice } from '../../../src/shared/types/game';
import type { DecisionPhaseTimeoutWarningPayload } from '../../../src/shared/types/websocket';

const makeChoice = (overrides: Partial<PlayerChoice> = {}): PlayerChoice => ({
  id: 'choice-1',
  gameId: 'game-1',
  playerNumber: 1,
  type: 'line_order',
  timeoutMs: 10_000,
  prompt: 'Make a choice',
  ...overrides,
  options: [],
});

const makeWarning = (
  overrides: Partial<DecisionPhaseTimeoutWarningPayload['data']> = {}
): DecisionPhaseTimeoutWarningPayload => ({
  type: 'decision_phase_timeout_warning',
  timestamp: '2026-01-01T00:00:00Z',
  data: {
    gameId: 'game-1',
    phase: 'line_processing',
    playerNumber: 1,
    remainingMs: 2_500,
    choiceId: 'choice-1',
    ...overrides,
  },
});

describe('useDecisionCountdown', () => {
  describe('warning ownership', () => {
    const baseline = {
      effectiveTimeRemainingMs: 20000,
      isServerOverrideActive: false,
      isServerCapped: false,
    };
    const initial: UseDecisionCountdownArgs = {
      pendingChoice: makeChoice(),
      timeoutWarning: makeWarning(),
      baseTimeRemainingMs: 20000,
    };

    type Phase = DecisionPhaseTimeoutWarningPayload['data']['phase'];

    function phaseWarning(phase: Phase, remainingMs = 2500) {
      const warning = makeWarning({ phase, remainingMs, playerNumber: 3 });
      delete warning.data.choiceId;
      return warning;
    }

    const phases = ['line_processing', 'territory_processing', 'chain_capture'] as const;
    const prompts: [string, Partial<PlayerChoice>, readonly Phase[]][] = [
      ['line_order', { type: 'line_order' }, ['line_processing']],
      ['line_reward_option', { type: 'line_reward_option' }, ['line_processing']],
      ['region_order', { type: 'region_order' }, ['territory_processing']],
      [
        'ring_elimination (line)',
        { type: 'ring_elimination', eliminationContext: 'line' } as Partial<PlayerChoice>,
        ['line_processing'],
      ],
      [
        'ring_elimination (territory)',
        { type: 'ring_elimination', eliminationContext: 'territory' } as Partial<PlayerChoice>,
        ['territory_processing'],
      ],
      [
        'ring_elimination (recovery)',
        { type: 'ring_elimination', eliminationContext: 'recovery' } as Partial<PlayerChoice>,
        ['territory_processing'],
      ],
      [
        'ring_elimination (forced)',
        { type: 'ring_elimination', eliminationContext: 'forced' } as Partial<PlayerChoice>,
        [],
      ],
      [
        'ring_elimination (unspecified context)',
        { type: 'ring_elimination' },
        ['line_processing', 'territory_processing'],
      ],
      ['capture_direction', { type: 'capture_direction' }, ['chain_capture']],
    ];

    for (const [label, choiceOverrides, expectedPhases] of prompts) {
      it.each(phases)('checks a %s warning against ' + label + ' for the third seat', (phase) => {
        const props: UseDecisionCountdownArgs = {
          ...initial,
          pendingChoice: makeChoice({ ...choiceOverrides, playerNumber: 3 }),
          timeoutWarning: phaseWarning(phase),
        };
        const capped: number[] = [];
        const { result } = renderHook(() => {
          const current = useDecisionCountdown(props);
          if (current.isServerCapped) capped.push(current.effectiveTimeRemainingMs ?? -1);
          return current;
        });
        if (expectedPhases.includes(phase)) {
          expect(result.current.effectiveTimeRemainingMs).toBe(2500);
          expect(result.current.isServerCapped).toBe(true);
        } else {
          expect(result.current).toEqual(baseline);
          expect(capped).toEqual([]);
        }
      });
    }

    it('keeps a valid warning ticking when another phase reports a shorter deadline', () => {
      const props: UseDecisionCountdownArgs = {
        ...initial,
        pendingChoice: makeChoice({ playerNumber: 3 }),
        timeoutWarning: phaseWarning('line_processing', 5000),
      };
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: props });
      const late = phaseWarning('chain_capture', 100);
      rerender({ ...props, baseTimeRemainingMs: 19000, timeoutWarning: late });
      expect(result.current.effectiveTimeRemainingMs).toBe(4000);
      rerender({ ...props, baseTimeRemainingMs: 18000, timeoutWarning: late });
      expect(result.current.effectiveTimeRemainingMs).toBe(3000);
    });

    it('allows the matching prompt to consume a warning another phase rejected', () => {
      const props: UseDecisionCountdownArgs = {
        ...initial,
        pendingChoice: makeChoice({ playerNumber: 3 }),
        timeoutWarning: phaseWarning('territory_processing'),
      };
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: props });
      expect(result.current).toEqual(baseline);
      rerender({
        ...props,
        pendingChoice: makeChoice({ id: 'territory', playerNumber: 3, type: 'region_order' }),
      });
      expect(result.current.effectiveTimeRemainingMs).toBe(2500);
    });

    it('still honors an exact matching choice id when the phase label differs', () => {
      const { result } = renderHook(() =>
        useDecisionCountdown({
          ...initial,
          timeoutWarning: makeWarning({ phase: 'chain_capture' }),
        })
      );
      expect(result.current.effectiveTimeRemainingMs).toBe(2500);
    });

    it.each([
      ['a different choice', makeChoice({ id: 'choice-2' })],
      ['a different player', makeChoice({ playerNumber: 2 })],
      ['a different game', makeChoice({ gameId: 'game-2' })],
    ] as const)('never renders the old cap for %s', (_label, pendingChoice) => {
      const readings: number[] = [];
      const { result, rerender } = renderHook(
        (props: UseDecisionCountdownArgs) => {
          const reading = useDecisionCountdown(props);
          if (props.pendingChoice === pendingChoice && reading.isServerCapped)
            readings.push(reading.effectiveTimeRemainingMs ?? -1);
          return reading;
        },
        { initialProps: initial }
      );
      expect(result.current.isServerCapped).toBe(true);
      rerender({ ...initial, pendingChoice });
      expect(result.current).toEqual(baseline);
      expect(readings).toEqual([]);
    });

    it('retires a spent warning when a same-ID reissue replaces the deadline in one render', () => {
      const props = { ...initial, choiceDeadline: 20_000 };
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: props });
      rerender({ ...props, baseTimeRemainingMs: 17_000 });
      expect(result.current.effectiveTimeRemainingMs).toBe(0);
      rerender({
        ...props,
        pendingChoice: makeChoice(),
        choiceDeadline: 5000,
        baseTimeRemainingMs: 2000,
        timeoutWarning: null,
      });
      expect(result.current).toEqual({ ...baseline, effectiveTimeRemainingMs: 2000 });
    });

    it('keeps the cap for a rerendered choice but drops it on a direct replacement even without warning metadata', () => {
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: initial });
      rerender({ ...initial, pendingChoice: makeChoice(), timeoutWarning: null });
      expect(result.current.effectiveTimeRemainingMs).toBe(2500);
      rerender({ ...initial, pendingChoice: makeChoice({ id: 'choice-2' }), timeoutWarning: null });
      expect(result.current).toEqual(baseline);
    });

    it('accepts a fresh warning without choiceId once per prompt', () => {
      const warning = makeWarning();
      delete warning.data.choiceId;
      const { result, rerender } = renderHook(useDecisionCountdown, {
        initialProps: { ...initial, timeoutWarning: warning },
      });
      expect(result.current.effectiveTimeRemainingMs).toBe(2500);
      const next = { ...initial, pendingChoice: makeChoice({ id: 'choice-2' }) };
      rerender({ ...next, timeoutWarning: warning });
      expect(result.current).toEqual(baseline);
      rerender({
        ...next,
        timeoutWarning: {
          ...warning,
          data: { ...warning.data, remainingMs: 1800 },
          timestamp: '2026-01-01T00:01:00Z',
        },
      });
      expect(result.current.effectiveTimeRemainingMs).toBe(1800);
    });

    it('ignores another game with the same seat and choice ID even on first render', () => {
      const { result } = renderHook(() =>
        useDecisionCountdown({ ...initial, timeoutWarning: makeWarning({ gameId: 'other' }) })
      );
      expect(result.current).toEqual(baseline);
    });

    it('accepts a matching replacement warning', () => {
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: initial });
      rerender({
        ...initial,
        pendingChoice: makeChoice({ id: 'choice-2' }),
        timeoutWarning: makeWarning({ choiceId: 'choice-2', remainingMs: 8000 }),
      });
      expect(result.current.effectiveTimeRemainingMs).toBe(8000);
    });
  });

  describe('server cap ticks', () => {
    const initial: UseDecisionCountdownArgs = {
      pendingChoice: makeChoice(),
      timeoutWarning: makeWarning({ remainingMs: 3000 }),
      baseTimeRemainingMs: 8000,
    };

    it('counts down as the local deadline approaches without repeating the warning', () => {
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: initial });
      const samples = [8000, 7000, 6000, 4500].map((baseTimeRemainingMs) => {
        rerender({ ...initial, baseTimeRemainingMs });
        expect(result.current.isServerOverrideActive).toBe(true);
        expect(result.current.isServerCapped).toBe(true);
        return result.current.effectiveTimeRemainingMs;
      });
      expect(samples).toEqual([3000, 2000, 1000, 0]);
    });

    it('starts from the first available baseline if the warning arrives before the clock', () => {
      const args: UseDecisionCountdownArgs = { ...initial, baseTimeRemainingMs: null };
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: args });
      expect(result.current.effectiveTimeRemainingMs).toBe(3000);
      expect(result.current.isServerCapped).toBe(false);
      rerender(initial);
      rerender({ ...initial, baseTimeRemainingMs: 7250 });
      expect(result.current.effectiveTimeRemainingMs).toBe(2250);
    });

    it('uses the first finite baseline even with repeated copies of the warning', () => {
      const args = { ...initial, baseTimeRemainingMs: Infinity };
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: args });
      expect(result.current.isServerCapped).toBe(false);
      for (const baseTimeRemainingMs of [8000, 7000]) {
        rerender({
          ...initial,
          timeoutWarning: makeWarning({ remainingMs: 3000 }),
          baseTimeRemainingMs,
        });
      }
      expect(result.current.effectiveTimeRemainingMs).toBe(2000);
    });

    it('uses the current baseline for a new warning and does not reset on a duplicate', () => {
      const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: initial });
      const next = { ...initial, timeoutWarning: makeWarning({ remainingMs: 1100 }) };
      rerender({ ...next, baseTimeRemainingMs: 7000 });
      expect(result.current.effectiveTimeRemainingMs).toBe(1100);
      rerender({
        ...next,
        timeoutWarning: makeWarning({ remainingMs: 1100 }),
        baseTimeRemainingMs: 6500,
      });
      expect(result.current.effectiveTimeRemainingMs).toBe(600);
    });

    it('keeps a shorter local deadline in control', () => {
      const { result, rerender } = renderHook(useDecisionCountdown, {
        initialProps: { ...initial, baseTimeRemainingMs: 2000 },
      });
      rerender({ ...initial, baseTimeRemainingMs: 750 });
      expect(result.current.effectiveTimeRemainingMs).toBe(750);
      expect(result.current.isServerCapped).toBe(false);
    });
  });

  it('returns base time when no override is present', () => {
    const choice = makeChoice();
    const { result } = renderHook(() =>
      useDecisionCountdown({
        pendingChoice: choice,
        baseTimeRemainingMs: 5_000,
        timeoutWarning: null,
      })
    );

    expect(result.current.effectiveTimeRemainingMs).toBe(5_000);
    expect(result.current.isServerOverrideActive).toBe(false);
    expect(result.current.isServerCapped).toBe(false);
  });

  it('applies server override and marks capped when override is lower than base', () => {
    const choice = makeChoice();
    const warning = makeWarning({ remainingMs: 2_000 });

    const { result } = renderHook(() =>
      useDecisionCountdown({
        pendingChoice: choice,
        baseTimeRemainingMs: 5_000,
        timeoutWarning: warning,
      })
    );

    expect(result.current.effectiveTimeRemainingMs).toBe(2_000);
    expect(result.current.isServerOverrideActive).toBe(true);
    expect(result.current.isServerCapped).toBe(true);
  });

  it('ignores override from a different player or choice id', () => {
    const choice = makeChoice();
    const warning = makeWarning({ playerNumber: 2, remainingMs: 1_000 });

    const { result, rerender } = renderHook(
      ({ w }: { w: DecisionPhaseTimeoutWarningPayload | null }) =>
        useDecisionCountdown({
          pendingChoice: choice,
          baseTimeRemainingMs: 4_000,
          timeoutWarning: w,
        }),
      { initialProps: { w: warning } }
    );

    // Different player -> ignore
    expect(result.current.effectiveTimeRemainingMs).toBe(4_000);
    expect(result.current.isServerOverrideActive).toBe(false);

    // Mismatched choice id -> ignore
    rerender({ w: makeWarning({ choiceId: 'other-choice' }) });
    expect(result.current.effectiveTimeRemainingMs).toBe(4_000);
    expect(result.current.isServerOverrideActive).toBe(false);
  });

  it('caps at the minimum of base and override when override is higher', () => {
    const choice = makeChoice();
    const warning = makeWarning({ remainingMs: 9_000 });

    const { result } = renderHook(() =>
      useDecisionCountdown({
        pendingChoice: choice,
        baseTimeRemainingMs: 6_000,
        timeoutWarning: warning,
      })
    );

    expect(result.current.effectiveTimeRemainingMs).toBe(6_000);
    expect(result.current.isServerOverrideActive).toBe(true);
    expect(result.current.isServerCapped).toBe(false);
  });

  it('normalizes negative baseline values to zero when no override is present', () => {
    const choice = makeChoice();

    const { result } = renderHook(() =>
      useDecisionCountdown({
        pendingChoice: choice,
        baseTimeRemainingMs: -500,
        timeoutWarning: null,
      })
    );

    expect(result.current.effectiveTimeRemainingMs).toBe(0);
    expect(result.current.isServerOverrideActive).toBe(false);
    expect(result.current.isServerCapped).toBe(false);
  });

  it('clamps negative server override to zero and marks as capped', () => {
    const choice = makeChoice();
    const warning = makeWarning({ remainingMs: -250 });

    const { result } = renderHook(() =>
      useDecisionCountdown({
        pendingChoice: choice,
        baseTimeRemainingMs: 1_500,
        timeoutWarning: warning,
      })
    );

    expect(result.current.effectiveTimeRemainingMs).toBe(0);
    expect(result.current.isServerOverrideActive).toBe(true);
    expect(result.current.isServerCapped).toBe(true);
  });

  it('clears server override when pending choice is cleared', () => {
    const props: UseDecisionCountdownArgs = {
      pendingChoice: makeChoice(),
      baseTimeRemainingMs: 3_000,
      timeoutWarning: makeWarning({ remainingMs: 1_500 }),
    };
    const { result, rerender } = renderHook(useDecisionCountdown, { initialProps: props });

    expect(result.current.effectiveTimeRemainingMs).toBe(1_500);
    expect(result.current.isServerOverrideActive).toBe(true);

    // Clear the pending choice; override should reset but baseline remains.
    rerender({ ...props, pendingChoice: null });
    expect(result.current.effectiveTimeRemainingMs).toBe(3_000);
    expect(result.current.isServerOverrideActive).toBe(false);
  });
});
