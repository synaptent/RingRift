/**
 * @fileoverview Tests for ScreenReaderAnnouncer component and hooks.
 *
 * Tests cover:
 * - Basic announcement functionality (simple message mode)
 * - Priority queue mode (category-based announcements)
 * - Politeness levels (polite vs assertive)
 * - Debouncing behavior
 * - Game announcement helpers
 * - State announcement hooks
 */

import React from 'react';
import '@testing-library/jest-dom';
import { render, renderHook, screen, act } from '@testing-library/react';
import {
  ScreenReaderAnnouncer,
  useScreenReaderAnnouncement,
  useGameAnnouncements,
  useGameStateAnnouncements,
  GameAnnouncements,
  mergeAnnouncementQueues,
} from '../../../src/client/components/ScreenReaderAnnouncer';
import type {
  QueuedAnnouncement,
  AnnouncementCategory,
} from '../../../src/client/components/ScreenReaderAnnouncer';

// Silence console.error during tests for cleaner output
const originalError = console.error;
beforeAll(() => {
  console.error = jest.fn();
});
afterAll(() => {
  console.error = originalError;
});

describe('ScreenReaderAnnouncer', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  describe('Simple message mode', () => {
    it('renders visually hidden live regions', () => {
      render(<ScreenReaderAnnouncer message="" />);

      expect(screen.getByTestId('sr-announcer-polite-1')).toBeInTheDocument();
      expect(screen.getByTestId('sr-announcer-polite-2')).toBeInTheDocument();
      expect(screen.getByTestId('sr-announcer-assertive-1')).toBeInTheDocument();
      expect(screen.getByTestId('sr-announcer-assertive-2')).toBeInTheDocument();
    });

    it('announces a message in the polite region by default', () => {
      const { rerender } = render(<ScreenReaderAnnouncer message="" />);

      rerender(<ScreenReaderAnnouncer message="Hello screen reader" />);

      // One of the polite regions should contain the message
      const polite1 = screen.getByTestId('sr-announcer-polite-1');
      const polite2 = screen.getByTestId('sr-announcer-polite-2');

      expect(
        polite1.textContent === 'Hello screen reader' ||
          polite2.textContent === 'Hello screen reader'
      ).toBe(true);
    });

    it('announces a message in the assertive region when politeness is assertive', () => {
      const { rerender } = render(<ScreenReaderAnnouncer message="" politeness="assertive" />);

      rerender(<ScreenReaderAnnouncer message="Urgent message" politeness="assertive" />);

      const assertive1 = screen.getByTestId('sr-announcer-assertive-1');
      const assertive2 = screen.getByTestId('sr-announcer-assertive-2');

      expect(
        assertive1.textContent === 'Urgent message' || assertive2.textContent === 'Urgent message'
      ).toBe(true);
    });

    it('clears message after timeout to allow re-announcement', async () => {
      const { rerender } = render(<ScreenReaderAnnouncer message="" />);

      rerender(<ScreenReaderAnnouncer message="First message" />);

      act(() => {
        jest.advanceTimersByTime(1000);
      });

      const polite1 = screen.getByTestId('sr-announcer-polite-1');
      const polite2 = screen.getByTestId('sr-announcer-polite-2');

      // After timeout, message should be cleared
      expect(polite1.textContent).toBe('');
      expect(polite2.textContent).toBe('');
    });

    it('alternates between regions for consecutive announcements', () => {
      const { rerender } = render(<ScreenReaderAnnouncer message="" />);

      // First announcement
      rerender(<ScreenReaderAnnouncer message="Message 1" />);
      const polite1After1 = screen.getByTestId('sr-announcer-polite-1').textContent;

      // Clear and advance
      act(() => {
        jest.advanceTimersByTime(1100);
      });

      // Second announcement
      rerender(<ScreenReaderAnnouncer message="Message 2" />);
      const polite1After2 = screen.getByTestId('sr-announcer-polite-1').textContent;
      const polite2After2 = screen.getByTestId('sr-announcer-polite-2').textContent;

      // If first was in polite-1, second should be in polite-2 (or vice versa)
      if (polite1After1 === 'Message 1') {
        expect(polite2After2).toBe('Message 2');
      } else {
        expect(polite1After2).toBe('Message 2');
      }
    });
  });

  describe('Queue mode', () => {
    it('leaves a standalone message intact when there is no queue in StrictMode', () => {
      render(
        <React.StrictMode>
          <ScreenReaderAnnouncer message="Standalone" />
        </React.StrictMode>
      );
      expect(screen.getByText('Standalone')).toBeInTheDocument();
    });

    function liveQueue(strict = false) {
      const spoken = jest.fn();
      let controls: ReturnType<typeof useGameAnnouncements>;
      function GameMessages() {
        controls = useGameAnnouncements();
        const { queue, removeAnnouncement } = controls;
        return (
          <ScreenReaderAnnouncer
            queue={queue}
            onAnnouncementSpoken={(id) => {
              spoken(id);
              removeAnnouncement(id);
            }}
          />
        );
      }
      const view = render(
        strict ? (
          <React.StrictMode>
            <GameMessages />
          </React.StrictMode>
        ) : (
          <GameMessages />
        )
      );
      return {
        ...view,
        spoken,
        say(text: string, category: AnnouncementCategory) {
          act(() => controls.announce(text, category));
          return controls.queue[controls.queue.length - 1].id;
        },
        clear() {
          act(() => controls.clearQueue());
        },
        remove(id: string) {
          act(() => controls.removeAnnouncement(id));
        },
      };
    }

    const advance = (ms: number) =>
      act(() => {
        jest.advanceTimersByTime(ms);
      });

    it.each(['timer_warning', 'info'] as const)(
      'keeps the turn announcement in place and on time when %s arrives',
      (category) => {
        const { say, spoken } = liveQueue();
        const turn = say("It's your turn!", 'your_turn');
        const region = screen.getByText("It's your turn!");
        advance(500);
        const next = say('Next event', category);
        expect(screen.getByText("It's your turn!")).toBe(region);
        expect(screen.queryByText('Next event')).toBeNull();
        advance(499);
        expect(spoken).not.toHaveBeenCalled();
        advance(1);
        expect(spoken.mock.calls).toEqual([[turn]]);
        expect(screen.getByText('Next event')).toBeInTheDocument();
        advance(1000);
        expect(spoken.mock.calls).toEqual([[turn], [next]]);
      }
    );

    it('retires an active result immediately and gives the corrected one a full second', () => {
      const { say, spoken } = liveQueue(true);
      say('You won.', 'victory');
      expect(screen.getByText('You won.')).toBeInTheDocument();
      advance(600);
      const correction = say('The game ended in a draw.', 'game_over');
      expect(screen.queryByText('You won.')).toBeNull();
      expect(screen.getByText('The game ended in a draw.')).toBeInTheDocument();
      advance(999);
      expect(spoken).not.toHaveBeenCalled();
      advance(1);
      expect(spoken.mock.calls).toEqual([[correction]]);
      expect(screen.queryByText('The game ended in a draw.')).toBeNull();
    });

    it('keeps an unrelated alert in front of a corrected result', () => {
      const { say, spoken } = liveQueue();
      const alert = say('Connection lost.', 'error');
      say('You lost.', 'defeat');
      const correction = say('You won.', 'victory');
      expect(screen.getByText('Connection lost.')).toBeInTheDocument();
      advance(1000);
      expect(screen.getByText('You won.')).toBeInTheDocument();
      advance(1000);
      expect(spoken.mock.calls).toEqual([[alert], [correction]]);
      expect(screen.queryByText('You lost.')).toBeNull();
    });

    it('interrupts for a higher priority and resumes the queued item', () => {
      const { say, spoken } = liveQueue();
      const info = say('Quiet message', 'info');
      advance(600);
      const urgent = say('Urgent warning', 'timer_warning');
      expect(screen.getByText('Urgent warning')).toBeInTheDocument();
      advance(999);
      expect(spoken).not.toHaveBeenCalled();
      advance(1);
      expect(spoken.mock.calls).toEqual([[urgent]]);
      expect(screen.getByText('Quiet message')).toBeInTheDocument();
      advance(1000);
      expect(spoken.mock.calls).toEqual([[urgent], [info]]);
    });

    it('discards removed messages and their timers, including the last one', () => {
      const { say, spoken, remove, clear } = liveQueue();
      const turn = say('Turn now', 'your_turn');
      say('Next', 'info');
      advance(400);
      remove(turn);
      expect(screen.getByText('Next')).toBeInTheDocument();
      advance(600);
      expect(spoken).not.toHaveBeenCalled();
      clear();
      expect(screen.queryByText('Next')).toBeNull();
      advance(1000);
      expect(spoken).not.toHaveBeenCalled();
    });

    it('does not interrupt the active item for an older equal-priority entry in a merged queue', () => {
      const active: QueuedAnnouncement = {
        id: 'a',
        message: 'Current',
        category: 'info',
        priority: 'low',
        politeness: 'polite',
        timestamp: 2,
      };
      const older = { ...active, id: 'b', message: 'Delayed', timestamp: 1 };
      const done = jest.fn();
      const renderQueue = (queue: QueuedAnnouncement[]) => (
        <React.StrictMode>
          <ScreenReaderAnnouncer queue={queue} onAnnouncementSpoken={done} />
        </React.StrictMode>
      );
      const { rerender } = render(renderQueue([active]));
      const region = screen.getByText('Current');
      advance(500);
      rerender(renderQueue([older, active]));
      expect(screen.getByText('Current')).toBe(region);
      advance(500);
      expect(done.mock.calls).toEqual([['a']]);
      rerender(renderQueue([older]));
      expect(screen.getByText('Delayed')).toBeInTheDocument();
      advance(1000);
      expect(done.mock.calls).toEqual([['a'], ['b']]);
    });

    it('uses the latest completion handler without restarting the timer', () => {
      const entry: QueuedAnnouncement = {
        id: 'm1',
        message: 'Same item',
        category: 'info',
        priority: 'low',
        politeness: 'polite',
        timestamp: 1,
      };
      const first = jest.fn();
      const latest = jest.fn();
      const { rerender } = render(
        <ScreenReaderAnnouncer queue={[entry]} onAnnouncementSpoken={first} />
      );
      const region = screen.getByText(entry.message);
      advance(700);
      rerender(<ScreenReaderAnnouncer queue={[{ ...entry }]} onAnnouncementSpoken={latest} />);
      expect(screen.getByText(entry.message)).toBe(region);
      advance(300);
      expect(first).not.toHaveBeenCalled();
      expect(latest.mock.calls).toEqual([['m1']]);
    });

    it('keeps identical messages with separate ids distinct and cancels work on unmount', () => {
      const { say, spoken, unmount } = liveQueue(true);
      const first = say('Same', 'info');
      const original = screen.getByText('Same');
      const second = say('Same', 'your_turn');
      expect(screen.getByText('Same')).not.toBe(original);
      advance(1000);
      expect(spoken.mock.calls).toEqual([[second]]);
      expect(screen.getByText('Same')).toBe(original);
      advance(1000);
      expect(spoken.mock.calls).toEqual([[second], [first]]);
      say('Pending', 'timer_warning');
      unmount();
      advance(2000);
      expect(spoken).toHaveBeenCalledTimes(2);
    });

    it('processes announcements from the queue', () => {
      const mockOnSpoken = jest.fn();
      const queue: QueuedAnnouncement[] = [
        {
          id: 'ann-1',
          message: 'First in queue',
          category: 'info',
          priority: 'low',
          politeness: 'polite',
          timestamp: Date.now(),
        },
      ];

      render(<ScreenReaderAnnouncer queue={queue} onAnnouncementSpoken={mockOnSpoken} />);

      const polite1 = screen.getByTestId('sr-announcer-polite-1');
      const polite2 = screen.getByTestId('sr-announcer-polite-2');

      expect(
        polite1.textContent === 'First in queue' || polite2.textContent === 'First in queue'
      ).toBe(true);
    });

    it('calls onAnnouncementSpoken after speaking', () => {
      const mockOnSpoken = jest.fn();
      const queue: QueuedAnnouncement[] = [
        {
          id: 'ann-1',
          message: 'Test message',
          category: 'info',
          priority: 'low',
          politeness: 'polite',
          timestamp: Date.now(),
        },
      ];

      render(<ScreenReaderAnnouncer queue={queue} onAnnouncementSpoken={mockOnSpoken} />);

      act(() => {
        jest.advanceTimersByTime(1000);
      });

      expect(mockOnSpoken).toHaveBeenCalledWith('ann-1');
    });

    it('prioritizes high priority announcements', () => {
      const mockOnSpoken = jest.fn();
      const now = Date.now();
      const queue: QueuedAnnouncement[] = [
        {
          id: 'low-1',
          message: 'Low priority',
          category: 'info',
          priority: 'low',
          politeness: 'polite',
          timestamp: now,
        },
        {
          id: 'high-1',
          message: 'High priority',
          category: 'victory',
          priority: 'high',
          politeness: 'assertive',
          timestamp: now + 100, // Added later but higher priority
        },
      ];

      render(<ScreenReaderAnnouncer queue={queue} onAnnouncementSpoken={mockOnSpoken} />);

      // High priority should be announced first
      const assertive1 = screen.getByTestId('sr-announcer-assertive-1');
      const assertive2 = screen.getByTestId('sr-announcer-assertive-2');

      expect(
        assertive1.textContent === 'High priority' || assertive2.textContent === 'High priority'
      ).toBe(true);
    });

    it('uses assertive region for high priority assertive announcements', () => {
      const queue: QueuedAnnouncement[] = [
        {
          id: 'urgent-1',
          message: 'Victory!',
          category: 'victory',
          priority: 'high',
          politeness: 'assertive',
          timestamp: Date.now(),
        },
      ];

      render(<ScreenReaderAnnouncer queue={queue} />);

      const assertive1 = screen.getByTestId('sr-announcer-assertive-1');
      const assertive2 = screen.getByTestId('sr-announcer-assertive-2');

      expect(assertive1.textContent === 'Victory!' || assertive2.textContent === 'Victory!').toBe(
        true
      );
    });
  });
});

describe('useScreenReaderAnnouncement', () => {
  it('returns message and announce function', () => {
    const { result } = renderHook(() => useScreenReaderAnnouncement());

    expect(result.current.message).toBe('');
    expect(typeof result.current.announce).toBe('function');
  });

  it('updates message when announce is called', () => {
    const { result } = renderHook(() => useScreenReaderAnnouncement());

    act(() => {
      result.current.announce('Test announcement');
    });

    expect(result.current.message).toBe('Test announcement');
  });
});

describe('useGameAnnouncements', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('returns queue and management functions', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    expect(result.current.queue).toEqual([]);
    expect(typeof result.current.announce).toBe('function');
    expect(typeof result.current.removeAnnouncement).toBe('function');
    expect(typeof result.current.clearQueue).toBe('function');
  });

  it('adds announcement to queue with correct properties', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    act(() => {
      result.current.announce("It's your turn!", 'your_turn');
    });

    expect(result.current.queue.length).toBe(1);
    expect(result.current.queue[0].message).toBe("It's your turn!");
    expect(result.current.queue[0].category).toBe('your_turn');
    expect(result.current.queue[0].priority).toBe('high');
    expect(result.current.queue[0].politeness).toBe('polite');
  });

  it('removes announcement from queue', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    act(() => {
      result.current.announce('Test', 'info');
    });

    const id = result.current.queue[0].id;

    act(() => {
      result.current.removeAnnouncement(id);
    });

    expect(result.current.queue.length).toBe(0);
  });

  it('clears all announcements', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    act(() => {
      result.current.announce('Test 1', 'info');
      result.current.announce('Test 2', 'move');
      result.current.announce('Test 3', 'capture');
    });

    expect(result.current.queue.length).toBe(3);

    act(() => {
      result.current.clearQueue();
    });

    expect(result.current.queue.length).toBe(0);
  });

  it('debounces announcements of the same category', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    act(() => {
      result.current.announce('Move 1', 'move');
      result.current.announce('Move 2', 'move'); // Should be debounced
      result.current.announce('Move 3', 'move'); // Should be debounced
    });

    expect(result.current.queue.length).toBe(1);
    expect(result.current.queue[0].message).toBe('Move 1');
  });

  it('allows different categories without debouncing', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    act(() => {
      result.current.announce('Move', 'move');
      result.current.announce('Capture', 'capture');
      result.current.announce('Turn', 'turn_change');
    });

    expect(result.current.queue.length).toBe(3);
  });

  it('allows same category after debounce period', () => {
    const { result } = renderHook(() => useGameAnnouncements());

    act(() => {
      result.current.announce('Move 1', 'move');
    });

    expect(result.current.queue.length).toBe(1);

    act(() => {
      // Move category has 200ms debounce
      jest.advanceTimersByTime(300);
    });

    act(() => {
      result.current.announce('Move 2', 'move');
    });

    expect(result.current.queue.length).toBe(2);
  });
});

describe('GameAnnouncements helpers', () => {
  describe('turnChange', () => {
    it('returns your turn message when isYourTurn is true', () => {
      expect(GameAnnouncements.turnChange('Player 1', true)).toBe("It's your turn!");
    });

    it('returns other player turn message when isYourTurn is false', () => {
      expect(GameAnnouncements.turnChange('Player 2', false)).toBe("It's Player 2's turn.");
    });
  });

  describe('phaseTransition', () => {
    it('returns phase name only when no description', () => {
      expect(GameAnnouncements.phaseTransition('Movement Phase')).toBe('Movement Phase');
    });

    it('includes description when provided', () => {
      expect(GameAnnouncements.phaseTransition('Ring Placement', 'Place a ring on the board')).toBe(
        'Ring Placement. Place a ring on the board'
      );
    });
  });

  describe('move', () => {
    it('returns your move message', () => {
      expect(GameAnnouncements.move('Me', 'a1', 'b2', true)).toBe('You moved from a1 to b2.');
    });

    it('returns other player move message', () => {
      expect(GameAnnouncements.move('Player 2', 'c3', 'd4', false)).toBe(
        'Player 2 moved from c3 to d4.'
      );
    });
  });

  describe('placement', () => {
    it('returns simple placement message', () => {
      expect(GameAnnouncements.placement('Me', 'e5', 1, true)).toBe('You placed a ring at e5.');
    });

    it('includes stack height when greater than 1', () => {
      expect(GameAnnouncements.placement('Player 2', 'f6', 3, false)).toBe(
        'Player 2 placed a ring at f6. Stack height is now 3.'
      );
    });
  });

  describe('capture', () => {
    it('returns your capture message with rings gained', () => {
      expect(GameAnnouncements.capture('Me', 'a1', 'c3', 2, true)).toBe(
        'You captured at a1, landing at c3. Gained 2 rings.'
      );
    });

    it('handles singular ring', () => {
      expect(GameAnnouncements.capture('Player', 'a1', 'c3', 1, false)).toBe(
        'Player captured at a1, landing at c3. Gained 1 ring.'
      );
    });

    it('omits rings info when zero', () => {
      expect(GameAnnouncements.capture('Me', 'a1', 'c3', 0, true)).toBe(
        'You captured at a1, landing at c3.'
      );
    });
  });

  describe('chainCapture', () => {
    it('lists positions in path', () => {
      expect(GameAnnouncements.chainCapture(['a1', 'c3', 'e5'])).toBe(
        'Chain capture in progress. Path: a1 to c3 to e5.'
      );
    });
  });

  describe('lineFormed', () => {
    it('returns your line message', () => {
      expect(GameAnnouncements.lineFormed('Me', 5, true)).toBe(
        'You formed a line of 5! Choose your reward.'
      );
    });

    it('returns other player line message', () => {
      expect(GameAnnouncements.lineFormed('Player 2', 4, false)).toBe(
        'Player 2 formed a line of 4.'
      );
    });
  });

  describe('territoryClaimed', () => {
    it('returns your territory message with plural', () => {
      expect(GameAnnouncements.territoryClaimed('Me', 3, 10, true)).toBe(
        'You claimed 3 territory spaces. Total: 10.'
      );
    });

    it('returns singular for 1 space', () => {
      expect(GameAnnouncements.territoryClaimed('Player', 1, 5, false)).toBe(
        'Player claimed 1 territory space. Total: 5.'
      );
    });
  });

  describe('victory', () => {
    it('returns your victory by elimination', () => {
      expect(GameAnnouncements.victory('Me', 'elimination', true)).toBe(
        'Victory! You won the game by ring elimination!'
      );
    });

    it('returns other player territory victory', () => {
      expect(GameAnnouncements.victory('Player 2', 'territory', false)).toBe(
        'Game over. Player 2 won by territory control.'
      );
    });

    it('returns last player standing victory', () => {
      expect(GameAnnouncements.victory('Player 1', 'last_player_standing', false)).toBe(
        'Game over. Player 1 won as last player standing.'
      );
    });
  });

  describe('playerEliminated', () => {
    it('returns your elimination message', () => {
      expect(GameAnnouncements.playerEliminated('Me', true)).toBe(
        "You've been eliminated from the game."
      );
    });

    it('returns other player elimination', () => {
      expect(GameAnnouncements.playerEliminated('Player 3', false)).toBe(
        'Player 3 has been eliminated.'
      );
    });
  });

  describe('timerWarning', () => {
    it('returns urgent warning for 10 seconds or less', () => {
      expect(GameAnnouncements.timerWarning(5)).toBe('Warning! 5 seconds remaining!');
    });

    it('returns normal warning for more than 10 seconds', () => {
      expect(GameAnnouncements.timerWarning(30)).toBe('30 seconds remaining.');
    });
  });

  describe('cellSelected', () => {
    it('returns simple selection message', () => {
      expect(GameAnnouncements.cellSelected('a1')).toBe('Selected a1.');
    });

    it('includes stack info when provided', () => {
      expect(GameAnnouncements.cellSelected('b2', 'Height 3, cap 2')).toBe(
        'Selected b2. Height 3, cap 2'
      );
    });
  });

  describe('validMoves', () => {
    it('returns no valid moves message', () => {
      expect(GameAnnouncements.validMoves(0)).toBe('No valid moves available.');
    });

    it('returns singular move message', () => {
      expect(GameAnnouncements.validMoves(1)).toBe('1 valid move available.');
    });

    it('returns plural moves message', () => {
      expect(GameAnnouncements.validMoves(5)).toBe('5 valid moves available.');
    });
  });

  describe('decisionRequired', () => {
    it('returns decision message with options count', () => {
      expect(GameAnnouncements.decisionRequired('Line reward', 3)).toBe(
        'Decision required: Line reward. 3 options available.'
      );
    });

    it('handles singular option', () => {
      expect(GameAnnouncements.decisionRequired('Territory region', 1)).toBe(
        'Decision required: Territory region. 1 option available.'
      );
    });
  });

  describe('ringStats', () => {
    it('returns formatted ring statistics', () => {
      expect(GameAnnouncements.ringStats('Player 1', 5, 10, 3)).toBe(
        'Player 1: 5 rings in hand, 10 on board, 3 eliminated.'
      );
    });
  });
});

describe('useGameStateAnnouncements', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('announces turn change when isYourTurn changes', () => {
    const mockAnnounce = jest.fn();

    const { rerender } = renderHook(
      ({ isYourTurn }) =>
        useGameStateAnnouncements({
          currentPlayerName: 'Player 1',
          isYourTurn,
          announce: mockAnnounce,
        }),
      { initialProps: { isYourTurn: false } }
    );

    // First render with isYourTurn=false
    expect(mockAnnounce).toHaveBeenCalledWith("It's Player 1's turn.", 'turn_change');

    mockAnnounce.mockClear();

    // Change to your turn
    rerender({ isYourTurn: true });

    expect(mockAnnounce).toHaveBeenCalledWith("It's your turn!", 'your_turn');
  });

  describe('turn ownership', () => {
    it('follows consecutive opponents and repeated local renders without duplicates', () => {
      const announce = jest.fn();
      const { rerender } = renderHook(
        ({ name, yours }) =>
          useGameStateAnnouncements({ currentPlayerName: name, isYourTurn: yours, announce }),
        { initialProps: { name: 'Bob', yours: false } }
      );
      rerender({ name: 'Carol', yours: false });
      rerender({ name: 'Carol', yours: false });
      rerender({ name: 'Alice', yours: true });
      rerender({ name: 'Alice', yours: true });
      expect(announce.mock.calls).toEqual([
        ["It's Bob's turn.", 'turn_change'],
        ["It's Carol's turn.", 'turn_change'],
        ["It's your turn!", 'your_turn'],
      ]);
    });

    it('waits for a name, ignores terminal turns and resets for a new game', () => {
      const announce = jest.fn();
      const { rerender } = renderHook(
        ({ currentPlayerName, isGameOver }) =>
          useGameStateAnnouncements({ currentPlayerName, isGameOver, isYourTurn: false, announce }),
        { initialProps: { currentPlayerName: '', isGameOver: false } }
      );
      rerender({ currentPlayerName: 'Bob', isGameOver: false });
      rerender({ currentPlayerName: 'Carol', isGameOver: true });
      rerender({ currentPlayerName: 'Bob', isGameOver: false });
      expect(announce.mock.calls).toEqual([
        ["It's Bob's turn.", 'turn_change'],
        ["It's Bob's turn.", 'turn_change'],
      ]);
    });

    it('keeps only the latest turn through fast handovers and clears it on a result', () => {
      const { result } = renderHook(() => useGameAnnouncements());
      act(() => {
        result.current.announce('Capture', 'capture');
        result.current.announce('Bob', 'turn_change');
        result.current.announce('Carol', 'turn_change');
      });
      const messages = () => result.current.queue.map(({ message }) => message);
      expect(messages()).toEqual(['Capture', 'Carol']);
      act(() => {
        result.current.announce('You', 'your_turn');
        result.current.announce('Bob', 'turn_change');
      });
      expect(messages()).toEqual(['Capture', 'Bob']);
      act(() => result.current.announce('Draw', 'game_over'));
      expect(messages()).toEqual(['Capture', 'Draw']);
    });
  });

  it('announces phase transitions', () => {
    const mockAnnounce = jest.fn();

    const { rerender } = renderHook(
      ({ phase, previousPhase }: { phase: string; previousPhase: string | undefined }) =>
        useGameStateAnnouncements({
          phase,
          ...(previousPhase !== undefined && { previousPhase }),
          phaseDescription: 'Move your pieces',
          announce: mockAnnounce,
        }),
      { initialProps: { phase: 'ring_placement', previousPhase: undefined as string | undefined } }
    );

    // No announcement on initial render (no previousPhase)
    expect(mockAnnounce).not.toHaveBeenCalled();

    // Change phase
    rerender({ phase: 'movement', previousPhase: 'ring_placement' });

    expect(mockAnnounce).toHaveBeenCalledWith('movement. Move your pieces', 'phase_transition');
  });

  describe('countdown announcements', () => {
    it.each([null, undefined, 90000])('rearms the next countdown after %s', (reset) => {
      const announce = jest.fn();
      const { rerender } = renderHook(
        (timeRemaining: number | null | undefined) =>
          useGameStateAnnouncements({
            ...(timeRemaining !== undefined && { timeRemaining }),
            announce,
          }),
        { initialProps: 5000 as number | null | undefined }
      );
      announce.mockClear();
      rerender(reset);
      for (const ms of [60000, 59800, 30000, 22000, 10000, 9200, 5000, 1000]) rerender(ms);
      expect(announce.mock.calls.map(([text]) => text)).toEqual([
        '60 seconds remaining.',
        '30 seconds remaining.',
        'Warning! 10 seconds remaining!',
        'Warning! 5 seconds remaining!',
      ]);
    });

    it('matches the displayed seconds at fractional boundaries without repeating', () => {
      const announce = jest.fn();
      const { rerender } = renderHook(
        (timeRemaining: number) => useGameStateAnnouncements({ timeRemaining, announce }),
        { initialProps: 10100 }
      );
      expect(announce.mock.calls).toEqual([['11 seconds remaining.', 'timer_warning']]);
      rerender(9900);
      rerender(9300);
      rerender(5200);
      expect(announce).toHaveBeenLastCalledWith('Warning! 10 seconds remaining!', 'timer_warning');
      expect(announce).toHaveBeenCalledTimes(2);
      rerender(4999);
      expect(announce).toHaveBeenLastCalledWith('Warning! 5 seconds remaining!', 'timer_warning');
    });

    it('replaces the eight-second warning with the urgent five-second warning', () => {
      const { result, rerender } = renderHook(
        (timeRemaining: number) => {
          const { queue, announce } = useGameAnnouncements();
          useGameStateAnnouncements({ timeRemaining, announce });
          return queue;
        },
        { initialProps: 8000 }
      );
      expect(result.current.map((item) => item.message)).toEqual(['Warning! 8 seconds remaining!']);
      act(() => jest.advanceTimersByTime(3000));
      rerender(5000);
      expect(result.current.map((item) => item.message)).toEqual(['Warning! 5 seconds remaining!']);
    });

    it.each([
      ['draw', false, 'game_over'],
      ['territory', true, 'victory'],
      ['elimination', false, 'defeat'],
    ] as const)('retires pending warnings on %s', (victoryCondition, isWinner, category) => {
      const { result, rerender } = renderHook(
        (isGameOver: boolean) => {
          const { queue, announce } = useGameAnnouncements();
          useGameStateAnnouncements({
            isGameOver,
            victoryCondition,
            isWinner,
            winnerName: 'Alice',
            timeRemaining: isGameOver ? 5000 : 30000,
            announce,
          });
          return queue;
        },
        { initialProps: false }
      );
      expect(result.current.map((item) => item.category)).toEqual(['timer_warning']);
      rerender(true);
      expect(result.current.map((item) => item.category)).toEqual([category]);
    });

    it('does not issue a warning for a terminal snapshot', () => {
      const announce = jest.fn();
      renderHook(() =>
        useGameStateAnnouncements({ timeRemaining: 5000, isGameOver: true, announce })
      );
      expect(announce).not.toHaveBeenCalled();
    });
  });

  it('announces timer warnings at thresholds', () => {
    const mockAnnounce = jest.fn();

    const { rerender } = renderHook(
      ({ timeRemaining }) =>
        useGameStateAnnouncements({
          timeRemaining,
          announce: mockAnnounce,
        }),
      { initialProps: { timeRemaining: 120000 } } // 2 minutes
    );

    // No warning at 2 minutes
    expect(mockAnnounce).not.toHaveBeenCalled();

    // Cross 60 second threshold
    rerender({ timeRemaining: 59000 });
    expect(mockAnnounce).toHaveBeenCalledWith('59 seconds remaining.', 'timer_warning');

    mockAnnounce.mockClear();

    // Cross 30 second threshold
    rerender({ timeRemaining: 29000 });
    expect(mockAnnounce).toHaveBeenCalledWith('29 seconds remaining.', 'timer_warning');

    mockAnnounce.mockClear();

    // Cross 10 second threshold (urgent)
    rerender({ timeRemaining: 9000 });
    expect(mockAnnounce).toHaveBeenCalledWith('Warning! 9 seconds remaining!', 'timer_warning');
  });

  describe('game end announcements', () => {
    it('announces late points evidence even after the original message has been consumed', () => {
      const { result, rerender } = renderHook(
        (confirmed: boolean) => {
          const controls = useGameAnnouncements();
          useGameStateAnnouncements({
            isGameOver: true,
            winnerName: 'Alice',
            isWinner: true,
            victoryCondition: 'ring_elimination',
            scoreEnding: confirmed ? 'points' : 'unconfirmed',
            announce: controls.announce,
          });
          return controls;
        },
        { initialProps: false }
      );
      const original = result.current.queue[0];
      expect(original.message).toBe('Victory! You won the game!');
      act(() => result.current.removeAnnouncement(original.id));
      rerender(false);
      expect(result.current.queue).toHaveLength(0);
      rerender(true);
      rerender(true);
      expect(result.current.queue.map((item) => item.message)).toEqual([
        'Victory! You won the game on points!',
      ]);
    });

    it('announces a changed winner once when a completed board is corrected', () => {
      const announce = jest.fn();
      const { rerender } = renderHook(
        (winnerName: string) =>
          useGameStateAnnouncements({
            isGameOver: true,
            victoryCondition: 'game_completed',
            winnerName,
            announce,
          }),
        { initialProps: 'Alice' }
      );
      rerender('Alice');
      rerender('Bob');
      rerender('Bob');
      expect(announce.mock.calls).toEqual([
        ['Game over. Alice won after a structural stalemate.', 'defeat'],
        ['Game over. Bob won after a structural stalemate.', 'defeat'],
      ]);
    });

    it('replaces a stale spoken stalemate winner with a corrected draw without repeating either result', () => {
      const { result, rerender } = renderHook(
        (draw: boolean) => {
          const { queue, announce } = useGameAnnouncements();
          useGameStateAnnouncements({
            isGameOver: true,
            winnerName: draw ? undefined : 'Alice',
            isWinner: false,
            victoryCondition: draw ? 'draw' : 'game_completed',
            announce,
          });
          return queue.map((entry) => entry.message);
        },
        { initialProps: false }
      );
      rerender(false);
      expect(result.current).toEqual(['Game over. Alice won after a structural stalemate.']);
      rerender(true);
      rerender(true);
      expect(result.current).toEqual(['Game over. The game ended in a draw.']);
    });

    it.each([
      ['points', 'Victory! You won the game on points!'],
      ['ring_tiebreak', 'Victory! You won the game on a tiebreak for rings eliminated!'],
      ['unconfirmed', 'Victory! You won the game!'],
    ] as const)('announces the %s result only once', (scoreEnding, expected) => {
      const announce = jest.fn();
      const { rerender } = renderHook(() =>
        useGameStateAnnouncements({
          isGameOver: true,
          winnerName: 'Alice',
          isWinner: true,
          victoryCondition: 'ring_elimination',
          scoreEnding,
          announce,
        })
      );
      rerender();
      expect(announce).toHaveBeenCalledTimes(1);
      expect(announce).toHaveBeenCalledWith(expected, 'victory');
    });

    it('speaks the correct result to an opponent without overriding territory or draws', () => {
      expect(GameAnnouncements.victory('Alice', 'ring_elimination', false, 'points')).toBe(
        'Game over. Alice won on points.'
      );
      expect(GameAnnouncements.victory('Alice', 'territory_control', false, 'points')).toBe(
        'Game over. Alice won by territory control.'
      );
      expect(GameAnnouncements.victory(undefined, 'draw', false, 'points')).toBe(
        'Game over. The game ended in a draw.'
      );
    });

    it.each([
      ['ring_elimination', 'by ring elimination'],
      ['territory_control', 'by territory control'],
      ['last_player_standing', 'as last player standing'],
      ['resignation', 'by resignation'],
      ['timeout', 'on time'],
      ['abandonment', 'by abandonment'],
      ['game_completed', 'after a structural stalemate'],
    ] as const)('describes %s for both perspectives', (reason, phrase) => {
      expect(GameAnnouncements.victory('Alice', reason, true)).toBe(
        `Victory! You won the game ${phrase}!`
      );
      expect(GameAnnouncements.victory('Alice', reason, false)).toBe(
        `Game over. Alice won ${phrase}.`
      );
    });

    it.each([
      ['draw', 'Game over. The game ended in a draw.'],
      ['abandonment', 'Game over. The game was abandoned.'],
      ['game_completed', 'Game over. The game ended in a structural stalemate.'],
    ] as const)('announces a winnerless %s only once per game', (victoryCondition, message) => {
      const announce = jest.fn();
      const { rerender } = renderHook(
        (isGameOver: boolean) =>
          useGameStateAnnouncements({ isGameOver, victoryCondition, announce }),
        { initialProps: false }
      );
      rerender(true);
      rerender(true);
      expect(announce.mock.calls).toEqual([[message, 'game_over']]);
      rerender(false);
      rerender(true);
      expect(announce.mock.calls).toEqual([
        [message, 'game_over'],
        [message, 'game_over'],
      ]);
    });
  });

  it('announces game over', () => {
    const mockAnnounce = jest.fn();

    const { rerender } = renderHook(
      ({ isGameOver }) =>
        useGameStateAnnouncements({
          isGameOver,
          winnerName: 'Player 1',
          victoryCondition: 'elimination',
          isWinner: true,
          announce: mockAnnounce,
        }),
      { initialProps: { isGameOver: false } }
    );

    expect(mockAnnounce).not.toHaveBeenCalled();

    rerender({ isGameOver: true });

    expect(mockAnnounce).toHaveBeenCalledWith(
      'Victory! You won the game by ring elimination!',
      'victory'
    );
  });

  it('announces defeat when not the winner', () => {
    const mockAnnounce = jest.fn();

    const { rerender } = renderHook(
      ({ isGameOver }) =>
        useGameStateAnnouncements({
          isGameOver,
          winnerName: 'Player 2',
          victoryCondition: 'territory',
          isWinner: false,
          announce: mockAnnounce,
        }),
      { initialProps: { isGameOver: false } }
    );

    rerender({ isGameOver: true });

    expect(mockAnnounce).toHaveBeenCalledWith(
      'Game over. Player 2 won by territory control.',
      'defeat'
    );
  });
});

describe('mergeAnnouncementQueues', () => {
  it('merges multiple queues and sorts by priority', () => {
    const now = Date.now();

    const queue1: QueuedAnnouncement[] = [
      {
        id: 'low-1',
        message: 'Low',
        category: 'info',
        priority: 'low',
        politeness: 'polite',
        timestamp: now,
      },
    ];

    const queue2: QueuedAnnouncement[] = [
      {
        id: 'high-1',
        message: 'High',
        category: 'victory',
        priority: 'high',
        politeness: 'assertive',
        timestamp: now,
      },
      {
        id: 'medium-1',
        message: 'Medium',
        category: 'capture',
        priority: 'medium',
        politeness: 'polite',
        timestamp: now,
      },
    ];

    const merged = mergeAnnouncementQueues(queue1, queue2);

    expect(merged.length).toBe(3);
    expect(merged[0].priority).toBe('high');
    expect(merged[1].priority).toBe('medium');
    expect(merged[2].priority).toBe('low');
  });

  it('sorts by timestamp when priority is equal', () => {
    const now = Date.now();

    const queue: QueuedAnnouncement[] = [
      {
        id: 'later',
        message: 'Later',
        category: 'info',
        priority: 'low',
        politeness: 'polite',
        timestamp: now + 100,
      },
      {
        id: 'earlier',
        message: 'Earlier',
        category: 'move',
        priority: 'low',
        politeness: 'polite',
        timestamp: now,
      },
    ];

    const merged = mergeAnnouncementQueues(queue);

    expect(merged[0].id).toBe('earlier');
    expect(merged[1].id).toBe('later');
  });

  it('handles empty queues', () => {
    expect(mergeAnnouncementQueues()).toEqual([]);
    expect(mergeAnnouncementQueues([], [])).toEqual([]);
  });
});
