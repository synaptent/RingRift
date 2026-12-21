import { renderHook, act } from '@testing-library/react';
import { useFirstTimePlayer } from '../../../src/client/hooks/useFirstTimePlayer';

const STORAGE_KEY = 'ringrift_onboarding';

describe('useFirstTimePlayer', () => {
  beforeEach(() => {
    // Clear localStorage before each test
    localStorage.clear();
    jest.clearAllMocks();
  });

  describe('initial state', () => {
    it('returns default state for new users', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.state.hasSeenWelcome).toBe(false);
      expect(result.current.state.hasCompletedFirstGame).toBe(false);
      expect(result.current.state.hasSeenControlsHelp).toBe(false);
      expect(result.current.state.gamesPlayed).toBe(0);
      expect(typeof result.current.state.firstVisit).toBe('number');
    });

    it('isFirstTimePlayer is true for new users', () => {
      const { result } = renderHook(() => useFirstTimePlayer());
      expect(result.current.isFirstTimePlayer).toBe(true);
    });

    it('shouldShowWelcome is true for new users', () => {
      const { result } = renderHook(() => useFirstTimePlayer());
      expect(result.current.shouldShowWelcome).toBe(true);
    });
  });

  describe('localStorage persistence', () => {
    it('saves state to localStorage on changes', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      act(() => {
        result.current.markWelcomeSeen();
      });

      const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      expect(stored.hasSeenWelcome).toBe(true);
    });

    it('loads existing state from localStorage', () => {
      // Set up existing state
      const existingState = {
        hasSeenWelcome: true,
        hasCompletedFirstGame: true,
        hasSeenControlsHelp: true,
        gamesPlayed: 5,
        firstVisit: 1700000000000,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(existingState));

      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.state.hasSeenWelcome).toBe(true);
      expect(result.current.state.hasCompletedFirstGame).toBe(true);
      expect(result.current.state.hasSeenControlsHelp).toBe(true);
      expect(result.current.state.gamesPlayed).toBe(5);
      expect(result.current.state.firstVisit).toBe(1700000000000);
      expect(result.current.isFirstTimePlayer).toBe(false);
      expect(result.current.shouldShowWelcome).toBe(false);
    });

    it('handles partial state in localStorage', () => {
      // Only some fields set
      const partialState = {
        hasSeenWelcome: true,
        gamesPlayed: 2,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(partialState));

      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.state.hasSeenWelcome).toBe(true);
      expect(result.current.state.gamesPlayed).toBe(2);
      // Defaults should fill in missing fields
      expect(result.current.state.hasCompletedFirstGame).toBe(false);
      expect(result.current.state.hasSeenControlsHelp).toBe(false);
    });

    it('handles invalid JSON in localStorage gracefully', () => {
      localStorage.setItem(STORAGE_KEY, 'not valid json');

      const { result } = renderHook(() => useFirstTimePlayer());

      // Should fall back to defaults
      expect(result.current.state.hasSeenWelcome).toBe(false);
      expect(result.current.state.hasCompletedFirstGame).toBe(false);
      expect(result.current.state.gamesPlayed).toBe(0);
    });
  });

  describe('onboarding state recovery', () => {
    const saved = () => JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null');

    it.each([null, 42, 'chain_capture', { capture: true }])(
      'recovers a malformed tutorial history (%j) before checking or recording hints',
      (seenTutorialPhases) => {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ seenTutorialPhases, gamesPlayed: 8 }));
        const { result } = renderHook(useFirstTimePlayer);
        expect(result.current.isPhaseHintSeen('capture')).toBe(false);
        act(() => {
          result.current.markPhaseHintSeen('capture');
          result.current.markPhaseHintSeen('capture');
        });
        expect(result.current.isPhaseHintSeen('capture')).toBe(true);
        expect(saved()).toMatchObject({ seenTutorialPhases: ['capture'], gamesPlayed: 8 });
      }
    );

    it('retains distinct phase names and valid progress while repairing bad fields', () => {
      const progress = {
        hasSeenWelcome: true,
        tutorialHintsEnabled: false,
        lastGameBoardType: 'hex8',
        firstVisit: 123,
      };
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          ...progress,
          seenTutorialPhases: ['movement', null, 'movement', 3, 'chain_capture'],
          hasCompletedFirstGame: 'false',
          lastGameNumPlayers: '2',
          lastGameTimestamp: {},
        })
      );
      const { result } = renderHook(useFirstTimePlayer);
      expect(result.current.isFirstTimePlayer).toBe(true);
      expect(result.current.isPhaseHintSeen('capture')).toBe(false);
      expect(result.current.isPhaseHintSeen('chain_capture')).toBe(true);
      expect(saved()).toMatchObject({
        ...progress,
        seenTutorialPhases: ['movement', 'chain_capture'],
        hasCompletedFirstGame: false,
        lastGameNumPlayers: null,
        lastGameTimestamp: null,
      });
      act(() => result.current.resetTutorialProgress());
      expect(saved()).toMatchObject({
        ...progress,
        tutorialHintsEnabled: true,
        seenTutorialPhases: [],
      });
      act(() => result.current.setTutorialHintsEnabled(false));
      expect(saved().tutorialHintsEnabled).toBe(false);
    });

    it.each(['"3"', 'null', '-2', '2.7', '1e400'])(
      'counts the next win numerically after %s',
      (value) => {
        localStorage.setItem(STORAGE_KEY, `{"gamesPlayed":${value},"gamesWon":${value}}`);
        const { result } = renderHook(useFirstTimePlayer);
        expect(result.current.state).toMatchObject({ gamesPlayed: 0, gamesWon: 0 });
        act(() =>
          result.current.markGameCompleted({ won: true, boardType: 'square8', numPlayers: 2 })
        );
        expect(saved()).toMatchObject({ gamesPlayed: 1, gamesWon: 1 });
        expect(result.current.isNewPlayer).toBe(true);
      }
    );

    it.each(['null', '[42]', '5', '"x"'])('discards a non-record root %s', (raw) => {
      localStorage.setItem(STORAGE_KEY, raw);
      const { result } = renderHook(useFirstTimePlayer);
      expect(result.current.shouldShowWelcome).toBe(true);
      expect(saved()).not.toHaveProperty('0');
      expect(saved()).toMatchObject({ seenTutorialPhases: [], tutorialHintsEnabled: true });
    });
  });

  describe('markWelcomeSeen', () => {
    it('sets hasSeenWelcome to true', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.state.hasSeenWelcome).toBe(false);
      expect(result.current.shouldShowWelcome).toBe(true);

      act(() => {
        result.current.markWelcomeSeen();
      });

      expect(result.current.state.hasSeenWelcome).toBe(true);
      expect(result.current.shouldShowWelcome).toBe(false);
    });

    it('preserves other state when marking welcome seen', () => {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ gamesPlayed: 3, firstVisit: 1700000000000 })
      );

      const { result } = renderHook(() => useFirstTimePlayer());

      act(() => {
        result.current.markWelcomeSeen();
      });

      expect(result.current.state.gamesPlayed).toBe(3);
      expect(result.current.state.firstVisit).toBe(1700000000000);
    });
  });

  describe('markGameCompleted', () => {
    it('sets hasCompletedFirstGame and increments gamesPlayed', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.state.hasCompletedFirstGame).toBe(false);
      expect(result.current.state.gamesPlayed).toBe(0);
      expect(result.current.isFirstTimePlayer).toBe(true);

      act(() => {
        result.current.markGameCompleted();
      });

      expect(result.current.state.hasCompletedFirstGame).toBe(true);
      expect(result.current.state.gamesPlayed).toBe(1);
      expect(result.current.isFirstTimePlayer).toBe(false);
    });

    it('increments gamesPlayed on subsequent completions', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      act(() => {
        result.current.markGameCompleted();
      });
      expect(result.current.state.gamesPlayed).toBe(1);

      act(() => {
        result.current.markGameCompleted();
      });
      expect(result.current.state.gamesPlayed).toBe(2);

      act(() => {
        result.current.markGameCompleted();
      });
      expect(result.current.state.gamesPlayed).toBe(3);
    });
  });

  describe('markControlsHelpSeen', () => {
    it('sets hasSeenControlsHelp to true', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.state.hasSeenControlsHelp).toBe(false);

      act(() => {
        result.current.markControlsHelpSeen();
      });

      expect(result.current.state.hasSeenControlsHelp).toBe(true);
    });
  });

  describe('resetOnboarding', () => {
    it('resets all state to defaults', () => {
      // Set up a used state
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          hasSeenWelcome: true,
          hasCompletedFirstGame: true,
          hasSeenControlsHelp: true,
          gamesPlayed: 10,
          firstVisit: 1600000000000,
        })
      );

      const { result } = renderHook(() => useFirstTimePlayer());

      // Verify loaded state
      expect(result.current.state.hasSeenWelcome).toBe(true);
      expect(result.current.state.gamesPlayed).toBe(10);

      act(() => {
        result.current.resetOnboarding();
      });

      expect(result.current.state.hasSeenWelcome).toBe(false);
      expect(result.current.state.hasCompletedFirstGame).toBe(false);
      expect(result.current.state.hasSeenControlsHelp).toBe(false);
      expect(result.current.state.gamesPlayed).toBe(0);
      // firstVisit should be reset to current time
      expect(result.current.state.firstVisit).toBeGreaterThan(1600000000000);
    });

    it('clears localStorage before syncing new default state', () => {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ hasSeenWelcome: true, gamesPlayed: 10 }));

      const { result } = renderHook(() => useFirstTimePlayer());

      act(() => {
        result.current.resetOnboarding();
      });

      // After reset, the new default state is synced to localStorage by the effect
      // so storage won't be null, but it will have the reset values
      const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      expect(stored.hasSeenWelcome).toBe(false);
      expect(stored.gamesPlayed).toBe(0);
      expect(stored.hasCompletedFirstGame).toBe(false);
    });

    it('returns to first-time player state after reset', () => {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          hasSeenWelcome: true,
          hasCompletedFirstGame: true,
        })
      );

      const { result } = renderHook(() => useFirstTimePlayer());

      expect(result.current.isFirstTimePlayer).toBe(false);
      expect(result.current.shouldShowWelcome).toBe(false);

      act(() => {
        result.current.resetOnboarding();
      });

      expect(result.current.isFirstTimePlayer).toBe(true);
      expect(result.current.shouldShowWelcome).toBe(true);
    });
  });

  describe('derived flags', () => {
    it('isFirstTimePlayer is based on hasCompletedFirstGame', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      // New user - first time player
      expect(result.current.isFirstTimePlayer).toBe(true);

      // See welcome but don't complete game - still first time
      act(() => {
        result.current.markWelcomeSeen();
      });
      expect(result.current.isFirstTimePlayer).toBe(true);

      // Complete game - no longer first time
      act(() => {
        result.current.markGameCompleted();
      });
      expect(result.current.isFirstTimePlayer).toBe(false);
    });

    it('shouldShowWelcome is based on hasSeenWelcome', () => {
      const { result } = renderHook(() => useFirstTimePlayer());

      // New user - should show
      expect(result.current.shouldShowWelcome).toBe(true);

      // Mark as seen - should not show
      act(() => {
        result.current.markWelcomeSeen();
      });
      expect(result.current.shouldShowWelcome).toBe(false);
    });
  });

  describe('callback stability', () => {
    it('callbacks have stable references', () => {
      const { result, rerender } = renderHook(() => useFirstTimePlayer());

      const markWelcomeSeen1 = result.current.markWelcomeSeen;
      const markGameCompleted1 = result.current.markGameCompleted;
      const markControlsHelpSeen1 = result.current.markControlsHelpSeen;
      const resetOnboarding1 = result.current.resetOnboarding;

      rerender();

      expect(result.current.markWelcomeSeen).toBe(markWelcomeSeen1);
      expect(result.current.markGameCompleted).toBe(markGameCompleted1);
      expect(result.current.markControlsHelpSeen).toBe(markControlsHelpSeen1);
      expect(result.current.resetOnboarding).toBe(resetOnboarding1);
    });
  });
});
