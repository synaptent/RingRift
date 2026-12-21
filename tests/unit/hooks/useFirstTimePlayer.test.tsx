import { StrictMode } from 'react';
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

  describe('onboarding in more than one tab', () => {
    const saved = () => JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null');
    const seed = (played: number) =>
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          gamesPlayed: played,
          hasCompletedFirstGame: true,
          gamesWon: 1,
          hasWonAGame: true,
          lastGameBoardType: 'hex8',
          lastGameNumPlayers: 3,
          firstVisit: 42,
          seenTutorialPhases: ['capture'],
          tutorialHintsEnabled: false,
        })
      );
    const blocked = () => {
      throw new Error('Storage unavailable');
    };

    afterEach(() => {
      jest.restoreAllMocks();
    });

    it('keeps the first visit on remount without writing a valid record again', () => {
      const first = renderHook(useFirstTimePlayer);
      const original = saved();
      expect(original.firstVisit).toBe(first.result.current.state.firstVisit);
      first.unmount();
      const writes = jest.spyOn(Storage.prototype, 'setItem');
      const second = renderHook(useFirstTimePlayer);
      expect(second.result.current.state).toEqual(original);
      expect(writes).not.toHaveBeenCalledWith(STORAGE_KEY, expect.anything());
    });

    it('counts one completion on the latest totals under StrictMode', () => {
      seed(3);
      const { result } = renderHook(useFirstTimePlayer, { wrapper: StrictMode });
      seed(5);
      act(() => result.current.markGameCompleted());
      expect(saved()).toMatchObject({
        gamesPlayed: 6,
        gamesWon: 1,
        hasWonAGame: true,
        lastGameBoardType: 'hex8',
        lastGameNumPlayers: 3,
      });
      act(() =>
        result.current.markGameCompleted({ won: true, boardType: 'square8', numPlayers: 2 })
      );
      expect(saved()).toMatchObject({
        gamesPlayed: 7,
        gamesWon: 2,
        lastGameBoardType: 'square8',
        lastGameNumPlayers: 2,
      });
    });

    it('merges phase hints and preserves games through tutorial resets', () => {
      const { result } = renderHook(useFirstTimePlayer);
      seed(5);
      act(() => {
        result.current.markPhaseHintSeen('capture');
        result.current.markPhaseHintSeen('movement');
        result.current.markControlsHelpSeen();
      });
      expect(saved()).toMatchObject({
        gamesPlayed: 5,
        firstVisit: 42,
        seenTutorialPhases: ['capture', 'movement'],
        tutorialHintsEnabled: false,
        hasSeenControlsHelp: true,
      });
      seed(6);
      act(() => result.current.resetTutorialProgress());
      expect(saved()).toMatchObject({
        gamesPlayed: 6,
        gamesWon: 1,
        seenTutorialPhases: [],
        tutorialHintsEnabled: true,
      });
    });

    it('does not restore progress after another tab reset onboarding', () => {
      seed(4);
      const first = renderHook(useFirstTimePlayer);
      const stale = renderHook(useFirstTimePlayer);
      act(() => first.result.current.resetOnboarding());
      act(() => stale.result.current.markWelcomeSeen());
      expect(saved()).toMatchObject({
        hasSeenWelcome: true,
        gamesPlayed: 0,
        gamesWon: 0,
        seenTutorialPhases: [],
        hasCompletedFirstGame: false,
      });
    });

    it('never replaces progress with defaults when the first read fails', () => {
      seed(5);
      jest.spyOn(Storage.prototype, 'getItem').mockImplementationOnce(blocked);
      const { result } = renderHook(useFirstTimePlayer);
      expect(saved()).toMatchObject({ gamesPlayed: 5, firstVisit: 42 });
      act(() => result.current.markWelcomeSeen());
      expect(saved()).toMatchObject({ gamesPlayed: 5, hasSeenWelcome: true });
    });

    it.each(['getItem', 'setItem'] as const)('keeps updates local when %s fails', (method) => {
      seed(5);
      const { result } = renderHook(useFirstTimePlayer);
      const failure = jest.spyOn(Storage.prototype, method).mockImplementation(blocked);
      act(() => {
        result.current.markGameCompleted();
        result.current.markGameCompleted();
        result.current.markVictoryModalSeen();
      });
      expect(result.current.state.gamesPlayed).toBe(7);
      expect(result.current.state.hasSeenVictoryModal).toBe(true);
      failure.mockRestore();
      expect(saved()).toMatchObject({ gamesPlayed: 5 });
      expect(saved().hasSeenVictoryModal).not.toBe(true);
    });

    it('can reset locally even when the browser blocks storage', () => {
      seed(3);
      const { result } = renderHook(useFirstTimePlayer);
      jest.spyOn(Storage.prototype, 'removeItem').mockImplementation(blocked);
      jest.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
      act(() => result.current.resetOnboarding());
      expect(result.current.state.gamesPlayed).toBe(0);
      expect(saved()).toMatchObject({ gamesPlayed: 3 });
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

    it('replaces saved progress with the full default state', () => {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ hasSeenWelcome: true, gamesPlayed: 10 }));

      const { result } = renderHook(() => useFirstTimePlayer());

      act(() => {
        result.current.resetOnboarding();
      });

      // Reset persists the new record directly, with no gap between removal and write.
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
