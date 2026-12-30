import { render, renderHook, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useEventLogViewModel } from '../../../src/client/hooks/useGameState';
import { GameEventLog } from '../../../src/client/components/GameEventLog';
import {
  GameHistoryEntry,
  GameResult,
  Move,
  GamePhase,
  GameStatus,
  ProgressSnapshot,
} from '../../../src/shared/types/game';
import {
  toEventLogViewModel,
  type EventLogViewModel,
} from '../../../src/client/adapters/gameViewModels';

const mockUseGame = jest.fn();
jest.mock('../../../src/client/contexts/GameContext', () => ({ useGame: () => mockUseGame() }));

// Helper to create a minimal Move
function createMove(overrides: Partial<Move> = {}): Move {
  return {
    id: 'move-1',
    type: 'place_ring',
    player: 1,
    to: { x: 3, y: 3 },
    timestamp: new Date(),
    thinkTime: 1000,
    moveNumber: 1,
    ...overrides,
  };
}

// Helper to create a GameHistoryEntry
function createHistoryEntry(overrides: Partial<GameHistoryEntry> = {}): GameHistoryEntry {
  return {
    moveNumber: 1,
    action: createMove(),
    actor: 1,
    phaseBefore: 'ring_placement' as GamePhase,
    phaseAfter: 'ring_placement' as GamePhase,
    statusBefore: 'active' as GameStatus,
    statusAfter: 'active' as GameStatus,
    progressBefore: { markers: 0, collapsed: 0, eliminated: 0, S: 0 } as ProgressSnapshot,
    progressAfter: { markers: 0, collapsed: 0, eliminated: 0, S: 0 } as ProgressSnapshot,
    ...overrides,
  };
}

// Helper to create a victory result
function createVictoryResult(overrides: Partial<GameResult>): GameResult {
  return {
    reason: 'ring_elimination',
    finalScore: {
      ringsEliminated: { 1: 0, 2: 18 },
      territorySpaces: { 1: 10, 2: 5 },
      ringsRemaining: { 1: 18, 2: 0 },
    },
    ...overrides,
  };
}

describe('GameEventLog', () => {
  describe('basic rendering', () => {
    it('renders the component with data-testid', () => {
      render(<GameEventLog history={[]} />);
      expect(screen.getByTestId('game-event-log')).toBeInTheDocument();
    });

    it('displays "Game log" header', () => {
      render(<GameEventLog history={[]} />);
      expect(screen.getByText('Game log')).toBeInTheDocument();
    });

    it('displays "No events yet." when history is empty', () => {
      render(<GameEventLog history={[]} />);
      expect(screen.getByText('No events yet.')).toBeInTheDocument();
    });

    it('has scrollable container with max height', () => {
      render(<GameEventLog history={[]} systemEvents={['Test event']} />);
      expect(screen.getByText('Test event').closest('.max-h-64')).toHaveClass('overflow-y-auto');
    });
  });

  describe('legacy props interface', () => {
    it('renders move entries from history', () => {
      const history = [createHistoryEntry({ moveNumber: 1 })];
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P1 placed/)).toBeInTheDocument();
    });

    it('renders multiple move entries in reverse order (most recent first)', () => {
      const history = [
        createHistoryEntry({
          moveNumber: 1,
          action: createMove({ type: 'place_ring', player: 1, moveNumber: 1 }),
        }),
        createHistoryEntry({
          moveNumber: 2,
          action: createMove({ type: 'place_ring', player: 2, moveNumber: 2 }),
        }),
      ];
      render(<GameEventLog history={history} />);
      const items = screen.getAllByRole('listitem');
      expect(items[0]).toHaveTextContent('P2 placed');
      expect(items[1]).toHaveTextContent('P1 placed');
    });

    it('renders system events', () => {
      render(<GameEventLog history={[]} systemEvents={['Game started', 'Player connected']} />);
      expect(screen.getByText('Game started')).toBeInTheDocument();
      expect(screen.getByText('Player connected')).toBeInTheDocument();
    });

    it('labels connection and rules events when there are any', () => {
      render(<GameEventLog history={[]} systemEvents={['Test event']} />);
      expect(screen.getByText('Connection and rules')).toBeInTheDocument();
    });

    it('respects maxEntries limit', () => {
      const history = Array.from({ length: 100 }, (_, i) =>
        createHistoryEntry({
          moveNumber: i + 1,
          action: createMove({ moveNumber: i + 1 }),
        })
      );
      render(<GameEventLog history={history} maxEntries={5} />);
      const items = screen.getAllByRole('listitem');
      // Only recent moves from maxEntries limit should appear
      expect(items.length).toBeLessThanOrEqual(10); // some buffer for system events
    });
  });

  describe('victory display', () => {
    it('distinguishes a bare-board tiebreak from points even when just the totals change', () => {
      const victoryState = createVictoryResult({ winner: 2 });
      const gameState = {
        boardType: 'square8',
        history: [createHistoryEntry()],
        rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
        board: { stacks: new Map() },
        players: [{ playerNumber: 2 }, { playerNumber: 1 }],
      };
      const setPoints = (points: number[], gameStatus = 'completed') =>
        mockUseGame.mockReturnValue({
          gameState: { ...gameState, gameStatus, turnPoints: { points, ringsAtTurnStart: 0 } },
          victoryState,
        });
      const systemEvents: string[] = [];
      setPoints([48, 1]);
      const { result, rerender } = renderHook(() => useEventLogViewModel({ systemEvents }));
      expect(result.current.victoryMessage).toBe('Player P2 wins · Points (target 48)');
      setPoints([32, 47]);
      rerender();
      expect(result.current.victoryMessage).toBe(
        'Player P2 wins on a tiebreak for rings eliminated'
      );
      setPoints([32, 47], 'active');
      rerender();
      expect(result.current.victoryMessage).toBe('Player P2 wins');
      setPoints([32, 48]);
      rerender();
      expect(result.current.victoryMessage).toBe('Player P2 wins');
      setPoints([]);
      rerender();
      expect(result.current.victoryMessage).toBe('Player P2 wins');
    });

    it('updates a points win when only the recorded scoring rules change', () => {
      const victoryState = createVictoryResult({ winner: 2 });
      const history = [createHistoryEntry()];
      const gameState = {
        boardType: 'square8',
        history,
        players: [{ playerNumber: 1 }, { playerNumber: 2 }],
        turnPoints: { points: [0, 144], ringsAtTurnStart: 0 },
      };
      mockUseGame.mockReturnValue({ gameState, victoryState });
      const systemEvents: string[] = [];
      const { result, rerender } = renderHook(() => useEventLogViewModel({ systemEvents }));
      expect(result.current.victoryMessage).toBe('Player P2 wins by Ring Elimination');

      for (const pointsTarget of [144, 48]) {
        const rulesOptions = { scoring: 'multiplier', pointsTarget };
        mockUseGame.mockReturnValue({ gameState: { ...gameState, rulesOptions }, victoryState });
        rerender();
        const text = `Player P2 wins · Points (target ${pointsTarget})`;
        expect(result.current.victoryMessage).toBe(text);
        expect(result.current.entries[0]).toMatchObject({ type: 'victory', text });
      }
      expect(victoryState.reason).toBe('ring_elimination');
    });

    it('shows points from the saved rules and preserves a territory win under those rules', () => {
      const rulesOptions = {
        swapRuleEnabled: false,
        scoring: 'multiplier' as const,
        pointsTarget: 24,
      };
      const victory = createVictoryResult({ winner: 1 });
      const { rerender } = render(
        <GameEventLog history={[]} victoryState={victory} rulesOptions={rulesOptions} />
      );
      expect(
        screen.getByText('Player P1 wins · Points or ring tiebreak (target 24)')
      ).toBeVisible();

      const territory = createVictoryResult({ winner: 1, reason: 'territory_control' });
      rerender(<GameEventLog history={[]} victoryState={territory} rulesOptions={rulesOptions} />);
      expect(screen.getByText('Player P1 wins by Territory Control')).toBeVisible();
      expect(screen.queryByText(/Points/)).toBeNull();
    });

    it('does not invent a seat or target for incomplete points results', () => {
      const rulesOptions = { swapRuleEnabled: false, scoring: 'multiplier' as const };
      render(
        <GameEventLog
          history={[]}
          victoryState={createVictoryResult({})}
          rulesOptions={rulesOptions}
        />
      );
      expect(screen.getByText('Result: Points or ring tiebreak')).toBeVisible();
      expect(screen.queryByText(/wins|target/i)).toBeNull();
    });

    it('displays victory message when victoryState is provided', () => {
      const victory = createVictoryResult({ winner: 1, reason: 'ring_elimination' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText(/Player P1 wins by Ring Elimination/)).toBeInTheDocument();
    });

    it('displays draw message when victory reason is draw', () => {
      const victory = createVictoryResult({ reason: 'draw' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText('Game ended in a draw.')).toBeInTheDocument();
    });

    it('displays victory by territory control', () => {
      const victory = createVictoryResult({ winner: 2, reason: 'territory_control' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText(/Player P2 wins by Territory Control/)).toBeInTheDocument();
    });

    it('displays victory by last player standing', () => {
      const victory = createVictoryResult({ winner: 1, reason: 'last_player_standing' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText(/Player P1 wins by Last Player Standing/)).toBeInTheDocument();
    });

    it('displays victory by timeout', () => {
      const victory = createVictoryResult({ winner: 1, reason: 'timeout' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText(/Player P1 wins by Timeout/)).toBeInTheDocument();
    });

    it('displays victory by resignation', () => {
      const victory = createVictoryResult({ winner: 1, reason: 'resignation' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText(/Player P1 wins by Resignation/)).toBeInTheDocument();
    });

    it('displays abandonment result', () => {
      const victory = createVictoryResult({ reason: 'abandonment' });
      render(<GameEventLog history={[]} victoryState={victory} />);
      expect(screen.getByText(/Abandonment/)).toBeInTheDocument();
    });

    it('makes the result stand out from the other lines', () => {
      render(<GameEventLog history={[]} victoryState={createVictoryResult({ winner: 1 })} />);
      expect(screen.getByText(/Player P1 wins/)).toHaveClass('font-bold');
    });
  });

  describe('move type formatting', () => {
    it('formats swap_sides moves with a pie rule description', () => {
      const history = [
        createHistoryEntry({
          moveNumber: 3,
          action: createMove({
            type: 'swap_sides',
            player: 2,
            moveNumber: 3,
          }),
        }),
      ];

      render(<GameEventLog history={history} />);
      expect(
        screen.getByText('#3 — P2 invoked the pie rule and swapped colours with P1')
      ).toBeInTheDocument();
    });

    it('formats place_ring moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'place_ring',
            player: 1,
            to: { x: 3, y: 4 },
            placementCount: 1,
          }),
        }),
      ];
      // Default boardType is square8 with squareRankFromBottom: d4 = (x:3, y:4)
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P1 placed 1 ring at d4/)).toBeInTheDocument();
    });

    it('formats multiple ring placements correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'place_ring',
            player: 1,
            to: { x: 0, y: 0 },
            placementCount: 3,
          }),
        }),
      ];
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P1 placed 3 rings/)).toBeInTheDocument();
    });

    it('formats move_stack moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'move_stack',
            player: 2,
            from: { x: 0, y: 0 },
            to: { x: 3, y: 3 },
          }),
        }),
      ];
      // With squareRankFromBottom (default for square8): a8 = (0,0), d5 = (3,3)
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P2 moved from a8 to d5/)).toBeInTheDocument();
    });

    it('formats overtaking_capture moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'overtaking_capture',
            player: 1,
            from: { x: 0, y: 0 },
            captureTarget: { x: 1, y: 1 },
            to: { x: 2, y: 2 },
            overtakenRings: [2, 2],
          }),
        }),
      ];
      // With squareRankFromBottom: a8 = (0,0), b7 = (1,1), c6 = (2,2)
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P1 capture from a8 over b7 to c6 x2/)).toBeInTheDocument();
    });

    it('formats continue_capture_segment moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'continue_capture_segment',
            player: 1,
            from: { x: 2, y: 2 },
            captureTarget: { x: 3, y: 3 },
            to: { x: 4, y: 4 },
            overtakenRings: [2],
          }),
        }),
      ];
      // With squareRankFromBottom: c6 = (2,2), d5 = (3,3), e4 = (4,4)
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P1 continued capture from c6 over d5 to e4 x1/)).toBeInTheDocument();
    });

    describe('recorded decisions', () => {
      it('shows the blocked player, chosen stack and cap cost in board notation', () => {
        const to = { x: 0, y: 0 };
        const action = createMove({
          type: 'forced_elimination',
          to,
          player: 3,
          eliminatedRings: [{ player: 3, count: 2 }],
          eliminationFromStack: { position: to, capHeight: 2, totalHeight: 5 },
        });
        const history = [
          createHistoryEntry({
            moveNumber: 9,
            actor: 3,
            phaseBefore: 'forced_elimination',
            action,
          }),
        ];
        render(<GameEventLog history={history} />);
        expect(screen.getByRole('listitem')).toHaveTextContent(
          '#9 — P3 was blocked and had to remove 2 rings from a8'
        );
      });

      it('uses the recorded cap alone on Hex8 and honors an updated payment', () => {
        const to = { x: -2, y: 1, z: 1 };
        const forced = createMove({ type: 'forced_elimination', to });
        const log = (action: Move) =>
          toEventLogViewModel(
            [createHistoryEntry({ action, phaseBefore: 'forced_elimination' })],
            [],
            null,
            { boardType: 'hex8' }
          );
        const { rerender } = render(
          <GameEventLog
            viewModel={log({
              ...forced,
              eliminationFromStack: { position: to, capHeight: 1, totalHeight: 3 },
            })}
          />
        );
        expect(screen.getByRole('listitem')).toHaveTextContent(
          'P1 was blocked and had to remove 1 ring from f7'
        );
        rerender(
          <GameEventLog
            viewModel={log({ ...forced, eliminatedRings: [{ player: 1, count: 3 }] })}
          />
        );
        expect(screen.getByRole('listitem')).toHaveTextContent(
          'P1 was blocked and had to remove 3 rings from f7'
        );
      });

      it.each<Partial<Move>>([
        {},
        { eliminatedRings: [{ player: 2, count: 3 }] },
        { eliminatedRings: [{ player: 1, count: 0 }] },
        {
          eliminatedRings: [{ player: 1, count: 1 }],
          eliminationFromStack: { position: { x: 3, y: 3 }, capHeight: 2, totalHeight: 3 },
        },
        { eliminationFromStack: { position: { x: 2, y: 3 }, capHeight: 2, totalHeight: 3 } },
      ])('does not invent a count for an incomplete or inconsistent record %#', (details) => {
        const action = createMove({ type: 'forced_elimination', ...details });
        render(<GameEventLog history={[createHistoryEntry({ action })]} />);
        expect(screen.getByRole('listitem')).toHaveTextContent(
          'P1 was blocked and had to remove a cap from d5'
        );
      });

      it('omits an invalid target instead of inventing a cell', () => {
        const action = createMove({ type: 'forced_elimination', to: { x: 8, y: 0 } });
        render(<GameEventLog history={[createHistoryEntry({ action })]} />);
        expect(screen.getByRole('listitem').textContent).toBe(
          '#1 — P1 was blocked and had to remove a cap'
        );
      });

      it.each([
        ['line', 1, 'gave up 1 ring from d5 to score a line'],
        ['territory', 3, 'gave up 3 rings from d5 to claim territory'],
        ['recovery', 1, 'gave up 1 buried ring from d5 to claim territory'],
      ] as const)(
        'shows a %s payment separately from a forced cap',
        (eliminationContext, count, text) => {
          const action = createMove({
            type: 'eliminate_rings_from_stack',
            eliminationContext,
            eliminatedRings: [{ player: 1, count }],
            eliminationFromStack: { position: { x: 3, y: 3 }, capHeight: 3, totalHeight: 5 },
          });
          render(<GameEventLog history={[createHistoryEntry({ action })]} />);
          expect(screen.getByRole('listitem').textContent).toBe('#1 — P1 ' + text);
        }
      );

      it('avoids inventing either end of a partial recovery', () => {
        const action = createMove({ type: 'recovery_slide', recoveryMode: 'fallback' });
        render(<GameEventLog history={[createHistoryEntry({ action })]} />);
        expect(screen.getByRole('listitem').textContent).toBe('#1 — P1 used recovery');
      });

      it.each([
        ['no_placement_action', 'had no legal placement'],
        ['no_movement_action', 'could neither move nor capture'],
        ['no_line_action', 'had no line to score'],
        ['no_territory_action', 'had no region to claim'],
        ['skip_capture', 'declined a capture'],
        ['skip_recovery', 'declined recovery'],
        ['choose_line_option', 'chose how to score a line'],
        ['choose_territory_option', 'chose a region to claim'],
      ] as const)(
        'distinguishes %s without showing placeholder coordinates',
        (type, description) => {
          const action = createMove({ type, to: { x: 0, y: 0 } });
          render(<GameEventLog history={[createHistoryEntry({ action })]} />);
          expect(screen.getByRole('listitem').textContent).toBe('#1 — P1 ' + description);
        }
      );

      it.each([
        ['line', 'slid a marker from c6 to d5 for recovery'],
        ['fallback', 'slid a marker from c6 to d5 for recovery'],
        ['stack_strike', 'sacrificed the marker on c6 to strike the stack on d5'],
      ] as const)(
        'describes %s recovery without confusing a strike with a landing',
        (recoveryMode, text) => {
          const action = createMove({ type: 'recovery_slide', recoveryMode, from: { x: 2, y: 2 } });
          render(<GameEventLog history={[createHistoryEntry({ action })]} />);
          expect(screen.getByRole('listitem')).toHaveTextContent('P1 ' + text);
        }
      );
    });

    it('formats skip_placement moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({ type: 'skip_placement', player: 1 }),
        }),
      ];
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/P1 skipped placement/)).toBeInTheDocument();
    });

    it('formats build_stack moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'build_stack',
            player: 1,
            from: { x: 2, y: 2 },
            to: { x: 3, y: 3 },
            buildAmount: 2,
          }),
        }),
      ];
      // With squareRankFromBottom: d5 = (3,3)
      render(<GameEventLog history={history} />);
      expect(screen.getByText(/#1 — P1 built stack at d5/)).toBeInTheDocument();
    });

    it('formats process_line moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'process_line',
            player: 1,
            formedLines: [{ positions: [], player: 1, length: 3, direction: { x: 1, y: 0 } }],
          }),
        }),
      ];
      render(<GameEventLog history={history} />);
      // The format includes move number and [Line order] prefix, e.g. "#1 — P1 [Line order] processed 1 line"
      expect(screen.getByText(/\[Line order\] processed 1 line/)).toBeInTheDocument();
    });

    describe('legacy territory totals', () => {
      const loss = { player: 2, count: 3 };
      const area = { spaces: [{ x: 2, y: 3 }], controllingPlayer: 1, isDisconnected: true };

      it.each([
        { eliminatedRings: { 2: 3 } },
        { eliminatedRings: [loss, null] },
        { eliminatedRings: [loss, { player: 3, count: '2' }] },
        { eliminatedRings: [loss, { player: 3, count: -1 }] },
        { eliminatedRings: [loss, { player: 3, count: 0.5 }] },
        { eliminatedRings: [loss, { player: 3, count: Number.MAX_SAFE_INTEGER }] },
        { eliminatedRings: [loss, { player: 0, count: 1 }] },
      ])(
        'keeps the area and nearby moves without reporting a partial loss %#',
        ({ eliminatedRings }) => {
          const action = createMove({
            type: 'process_territory_region',
            moveNumber: 2,
            disconnectedRegions: [area],
            eliminatedRings: eliminatedRings as unknown as NonNullable<Move['eliminatedRings']>,
          });
          render(
            <GameEventLog
              history={[createHistoryEntry(), createHistoryEntry({ moveNumber: 2, action })]}
            />
          );
          expect(screen.getByText(/#1 — P1 placed/)).toBeInTheDocument();
          expect(screen.getByText(/Territory \/ elimination processing by P1/)).toHaveTextContent(
            /\(1 region\)$/
          );
        }
      );

      it('keeps all players’ losses when the region list is incomplete', () => {
        const action = createMove({
          type: 'process_territory_region',
          claimedTerritory: [area, null] as unknown as NonNullable<Move['claimedTerritory']>,
          eliminatedRings: [loss, { player: 3, count: 0 }, { player: 4, count: 2 }],
        });
        render(<GameEventLog history={[createHistoryEntry({ action })]} />);
        expect(screen.getByRole('listitem')).toHaveTextContent(/by P1 \(5 rings eliminated\)$/);
      });
    });

    it('formats territory processing moves correctly', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'process_territory_region',
            player: 1,
            claimedTerritory: [{ spaces: [], controllingPlayer: 1, isDisconnected: false }],
            eliminatedRings: [{ player: 2, count: 3 }],
          }),
        }),
      ];
      render(<GameEventLog history={history} />);
      expect(
        screen.getByText(
          /Territory \/ elimination processing by P1 \(1 region, 3 rings eliminated\)/
        )
      ).toBeInTheDocument();
    });
  });

  describe('hexagonal position formatting', () => {
    it('displays hex positions in algebraic notation for hex boards', () => {
      const history = [
        createHistoryEntry({
          action: createMove({
            type: 'move_stack',
            player: 1,
            // Hex coordinates within hex8 board (radius 4, size 9)
            from: { x: 0, y: 0, z: 0 },
            to: { x: 1, y: -1, z: 0 },
          }),
        }),
      ];
      // Pass boardType: 'hex8' to enable hex coordinate formatting
      render(<GameEventLog history={history} boardType="hex8" />);
      // Hex boards use algebraic-like notation (file+rank mapped from q,r)
      // For hex8 (radius 4): q=0 -> rank 5, r=0 -> file 'e'
      expect(screen.getByText(/e5/)).toBeInTheDocument();
    });
  });

  describe('view model props interface', () => {
    it('renders using view model when provided', () => {
      const viewModel: EventLogViewModel = {
        entries: [{ key: 'move-1', text: 'Custom move text', type: 'move', moveNumber: 1 }],
        hasContent: true,
      };
      render(<GameEventLog viewModel={viewModel} />);
      expect(screen.getByText('Custom move text')).toBeInTheDocument();
    });

    it('displays victory message from view model', () => {
      const viewModel: EventLogViewModel = {
        entries: [{ key: 'victory', text: 'Player 1 wins by Ring Elimination', type: 'victory' }],
        victoryMessage: 'Player 1 wins by Ring Elimination',
        hasContent: true,
      };
      render(<GameEventLog viewModel={viewModel} />);
      expect(screen.getByText('Player 1 wins by Ring Elimination')).toBeInTheDocument();
    });

    it('displays system events from view model', () => {
      const viewModel: EventLogViewModel = {
        entries: [{ key: 'system-0', text: 'System event from view model', type: 'system' }],
        hasContent: true,
      };
      render(<GameEventLog viewModel={viewModel} />);
      expect(screen.getByText('System event from view model')).toBeInTheDocument();
    });

    it('shows empty state when view model has no content', () => {
      const viewModel: EventLogViewModel = {
        entries: [],
        hasContent: false,
      };
      render(<GameEventLog viewModel={viewModel} />);
      expect(screen.getByText('No events yet.')).toBeInTheDocument();
    });
  });

  describe('section labels', () => {
    it('displays "Recent moves" label when moves exist', () => {
      const history = [createHistoryEntry()];
      render(<GameEventLog history={history} />);
      expect(screen.getByText('Recent moves')).toBeInTheDocument();
    });

    it('does not display "Recent moves" label when no moves exist', () => {
      render(<GameEventLog history={[]} systemEvents={['System event']} />);
      expect(screen.queryByText('Recent moves')).not.toBeInTheDocument();
    });
  });

  describe('layout', () => {
    it('renders moves in a list', () => {
      const history = [createHistoryEntry(), createHistoryEntry({ moveNumber: 2 })];
      render(<GameEventLog history={history} />);
      const listItems = screen.getAllByRole('listitem');
      expect(listItems.length).toBeGreaterThan(0);
    });
  });
});
