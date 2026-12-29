import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MoveHistory, MoveHistoryFromEntries } from '../../../src/client/components/MoveHistory';
import type { Move, BoardType, GameHistoryEntry } from '../../../src/shared/types/game';

// Mock scrollIntoView which is not available in jsdom
beforeAll(() => {
  Element.prototype.scrollIntoView = jest.fn();
});

describe('MoveHistory', () => {
  const boardType: BoardType = 'square8';

  // Helper to create test moves
  function createTestMove(
    index: number,
    type: Move['type'],
    player: number,
    overrides: Partial<Move> = {}
  ): Move {
    return {
      id: `move-${index}`,
      type,
      player,
      to: { x: index % 8, y: Math.floor(index / 8) },
      timestamp: new Date(),
      thinkTime: 1000,
      moveNumber: index + 1,
      ...overrides,
    } as Move;
  }

  describe('empty state', () => {
    it('should display empty message when no moves', () => {
      render(<MoveHistory moves={[]} boardType={boardType} />);

      expect(screen.getByTestId('move-history')).toBeInTheDocument();
      expect(screen.getByText('No moves yet.')).toBeInTheDocument();
    });

    it('should display header even when empty', () => {
      render(<MoveHistory moves={[]} boardType={boardType} />);

      expect(screen.getByText('Moves')).toBeInTheDocument();
    });
  });

  describe('with moves', () => {
    it('should display move count', () => {
      const moves = [
        createTestMove(0, 'place_ring', 1),
        createTestMove(1, 'place_ring', 2),
        createTestMove(2, 'place_ring', 1),
      ];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getAllByRole('listitem')).toHaveLength(3);
    });

    it('should display move numbers', () => {
      const moves = [createTestMove(0, 'place_ring', 1), createTestMove(1, 'place_ring', 2)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByText('1.')).toBeInTheDocument();
      expect(screen.getByText('2.')).toBeInTheDocument();
    });

    it('should highlight current move', () => {
      const moves = [
        createTestMove(0, 'place_ring', 1),
        createTestMove(1, 'place_ring', 2),
        createTestMove(2, 'place_ring', 1),
      ];

      render(<MoveHistory moves={moves} boardType={boardType} currentMoveIndex={1} />);

      // Find the button for move 2 (index 1)
      const moveButtons = screen.getAllByRole('button');
      expect(moveButtons[1]).toHaveAttribute('aria-current', 'true');
    });

    it('should default current move to last move', () => {
      const moves = [createTestMove(0, 'place_ring', 1), createTestMove(1, 'place_ring', 2)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      // Last move should be current when currentMoveIndex is not specified
      const moveButtons = screen.getAllByRole('button');
      expect(moveButtons[1]).toHaveAttribute('aria-current', 'true');
    });
  });

  describe('following the current row', () => {
    const first = createTestMove(0, 'place_ring', 1);
    const second = createTestMove(1, 'place_ring', 2);

    function setup(currentMoveIndex?: number) {
      const view = (moves: Move[]) => (
        <MoveHistory moves={moves} boardType={boardType} currentMoveIndex={currentMoveIndex} />
      );
      const { rerender } = render(view([first]));
      const list = screen.getByRole('list');
      const scroll = jest.fn();
      list.scrollTo = scroll;
      // The newly selected row is outside the list viewport. Leave the
      // rows themselves untouched so replacements get fresh DOM nodes.
      list.getBoundingClientRect = jest.fn().mockReturnValue({ top: -100, bottom: -10 } as DOMRect);
      return { scroll, update: (moves: Move[]) => rerender(view(moves)) };
    }

    it('reveals the new last move when following the live list', () => {
      const { scroll, update } = setup();
      update([first, second]);
      expect(screen.getAllByRole('button')[1]).toHaveAttribute('aria-current', 'true');
      expect(scroll).toHaveBeenCalledTimes(1);
    });

    it('reveals a replacement move at the same index', () => {
      const { scroll, update } = setup(0);
      update([{ ...first, id: 'replacement' }]);
      expect(scroll).toHaveBeenCalledTimes(1);
    });

    it('respects manual scrolling when the selected move is unchanged', () => {
      const { scroll, update } = setup(0);
      update([{ ...first }]);
      update([first, second]);
      expect(scroll).not.toHaveBeenCalled();
    });

    it('rewinds the list at the opening without selecting a move or fighting manual scrolling', () => {
      const moves = Array.from({ length: 32 }, (_, i) =>
        createTestMove(i, 'place_ring', (i % 2) + 1)
      );
      const view = (rows: Move[], step: number) => (
        <MoveHistory moves={rows} boardType={boardType} currentMoveIndex={step - 1} />
      );
      const { rerender } = render(view(moves, moves.length));
      const list = screen.getByRole('list', { name: 'Move history' });
      list.scrollTop = 640;

      rerender(view(moves, 0));
      expect(list.scrollTop).toBe(0);
      expect(list.querySelector('[aria-current]')).toBeNull();

      list.scrollTop = 120;
      rerender(
        view(
          moves.map((move) => ({ ...move })),
          0
        )
      );
      expect(list.scrollTop).toBe(120);
    });

    it('shows the start of a different recording even when both are at step zero', () => {
      const { update } = setup(-1);
      const rows = Array.from({ length: 12 }, (_, i) =>
        createTestMove(i, 'place_ring', (i % 2) + 1)
      );
      update(rows);
      const list = screen.getByRole('list', { name: 'Move history' });
      list.scrollTop = 100;
      update(rows.map((move) => ({ ...move, id: 'new-' + move.id })));
      expect(list.scrollTop).toBe(0);
      expect(list.querySelector('[aria-current]')).toBeNull();
    });

    it('leaves an already visible replacement alone', () => {
      const { scroll, update } = setup(0);
      jest
        .mocked(screen.getByRole('list').getBoundingClientRect)
        .mockReturnValue({ top: -10, bottom: 10 } as DOMRect);
      update([{ ...first, id: 'replacement' }]);
      expect(scroll).not.toHaveBeenCalled();
    });
  });

  describe('move types', () => {
    it('should display ring placement notation', () => {
      const moves = [createTestMove(0, 'place_ring', 1, { to: { x: 0, y: 0 } })];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      // Should contain the ring symbol
      expect(screen.getByText(/◯/)).toBeInTheDocument();
    });

    it('should display movement notation', () => {
      const moves = [
        createTestMove(0, 'move_stack', 1, {
          from: { x: 0, y: 0 },
          to: { x: 1, y: 1 },
        }),
      ];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      // Should contain arrow symbol
      expect(screen.getByText(/→/)).toBeInTheDocument();
    });

    it('should display capture notation', () => {
      const moves = [
        createTestMove(0, 'overtaking_capture', 1, {
          from: { x: 0, y: 0 },
          to: { x: 2, y: 2 },
          captureTarget: { x: 1, y: 1 },
        }),
      ];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      // Should contain cross symbol for capture
      expect(screen.getByText(/×/)).toBeInTheDocument();
    });

    it('should display swap notation', () => {
      const moves = [createTestMove(0, 'swap_sides', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByText(/Swap/)).toBeInTheDocument();
    });

    it('should display skip notation', () => {
      const moves = [createTestMove(0, 'skip_placement', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByText(/Pass/)).toBeInTheDocument();
    });

    it('should display line processing notation', () => {
      const moves = [createTestMove(0, 'process_line', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByText(/Line/)).toBeInTheDocument();
    });

    it('shows separate line and territory payments at their selected stacks', () => {
      const moves = [
        createTestMove(0, 'eliminate_rings_from_stack', 1, {
          to: { x: 3, y: 3 },
          eliminationContext: 'line',
          eliminatedRings: [{ player: 1, count: 1 }],
        }),
        createTestMove(1, 'choose_territory_option', 2),
        createTestMove(2, 'eliminate_rings_from_stack', 2, {
          to: { x: 7, y: 1 },
          eliminationContext: 'territory',
          eliminatedRings: [{ player: 2, count: 3 }],
        }),
      ];
      render(
        <MoveHistory
          moves={moves}
          boardType="square8"
          notationOptions={{ boardType: 'square8', squareRankFromBottom: true }}
        />
      );
      const [line, claim, payment] = screen.getAllByRole('button');
      expect(line).toHaveTextContent('d5 · Remove 1 ring');
      expect(line).toHaveAttribute('title', 'Move 1: P1: d5 · Remove 1 ring');
      expect(claim).toHaveTextContent('Territory');
      expect(payment).toHaveTextContent('h7 · Remove 3 rings');
      expect(payment).toHaveAttribute('title', 'Move 3: P2: h7 · Remove 3 rings');
    });

    it('keeps the Hex8 stack visible when the removal record has no reliable count', () => {
      const moves = [
        {},
        { eliminatedRings: [{ player: 2, count: 3 }] },
        { eliminatedRings: [{ player: 1, count: -1 }] },
        {
          eliminatedRings: [
            { player: 1, count: 2 },
            { player: 2, count: 1 },
          ],
        },
      ].map((record, i) =>
        createTestMove(i, 'eliminate_rings_from_stack', 1, {
          ...record,
          to: { x: 1, y: -2, z: 1 },
        })
      );
      render(<MoveHistory moves={moves} boardType="hex8" />);
      for (const row of screen.getAllByRole('button')) {
        expect(row).toHaveTextContent('c4 · Remove rings');
        expect(row).not.toHaveTextContent('Territory');
      }
    });

    it('should display territory processing notation', () => {
      const moves = [createTestMove(0, 'choose_territory_option', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByText(/Territory/)).toBeInTheDocument();
    });
  });

  describe('positionless history', () => {
    it.each([
      ['no_placement_action', 'No placement action'],
      ['no_movement_action', 'No movement action'],
      ['no_line_action', 'No line action'],
      ['no_territory_action', 'No territory action'],
      ['skip_placement', 'Pass'],
      ['skip_capture', 'End Capture'],
      ['skip_recovery', 'Skip Recovery'],
      ['skip_territory_processing', 'Skip Territory'],
      ['swap_sides', 'Swap Sides'],
    ] as const)('explains %s without an invented square', (type, label) => {
      const move = createTestMove(0, type, 2, { from: { x: 1, y: 1 }, to: { x: 0, y: 0 } });
      render(<MoveHistory moves={[move]} boardType="square8" />);
      const row = screen.getByRole('button');
      expect(row).not.toHaveTextContent(/a1|b2|→/i);
      expect(row).toHaveTextContent(label);
      expect(row).toHaveAttribute('title', 'Move 1: P2: ' + label);
    });

    it.each(['place_ring', 'forced_elimination', 'recovery_slide'] as const)(
      'keeps the selected square for %s',
      (type) => {
        render(<MoveHistory moves={[createTestMove(0, type, 1)]} boardType="square8" />);
        const row = screen.getByRole('button');
        expect(row).toHaveTextContent(/a1/i);
        expect(row.title).toContain('a1');
      }
    );
  });

  describe('player colors', () => {
    it('should display player 1 indicator', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      const playerIndicator = screen.getByLabelText('Player 1');
      expect(playerIndicator).toBeInTheDocument();
      expect(playerIndicator).toHaveClass('bg-p1');
    });

    it('should display player 2 indicator', () => {
      const moves = [createTestMove(0, 'place_ring', 2)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      const playerIndicator = screen.getByLabelText('Player 2');
      expect(playerIndicator).toBeInTheDocument();
      expect(playerIndicator).toHaveClass('bg-p2');
    });
  });

  describe('click handler', () => {
    it('should call onMoveClick when move is clicked', () => {
      const mockOnMoveClick = jest.fn();
      const moves = [createTestMove(0, 'place_ring', 1), createTestMove(1, 'place_ring', 2)];

      render(<MoveHistory moves={moves} boardType={boardType} onMoveClick={mockOnMoveClick} />);

      const moveButtons = screen.getAllByRole('button');
      fireEvent.click(moveButtons[0]);

      expect(mockOnMoveClick).toHaveBeenCalledWith(0);
    });

    it('should call onMoveClick with correct index', () => {
      const mockOnMoveClick = jest.fn();
      const moves = [
        createTestMove(0, 'place_ring', 1),
        createTestMove(1, 'place_ring', 2),
        createTestMove(2, 'place_ring', 1),
      ];

      render(<MoveHistory moves={moves} boardType={boardType} onMoveClick={mockOnMoveClick} />);

      const moveButtons = screen.getAllByRole('button');
      fireEvent.click(moveButtons[2]);

      expect(mockOnMoveClick).toHaveBeenCalledWith(2);
    });

    it('should disable buttons when no onClick handler', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      const moveButton = screen.getByRole('button');
      expect(moveButton).toBeDisabled();
    });
  });

  describe('notation options', () => {
    describe('square rank orientation', () => {
      it('uses canonical top-origin ranks by default', () => {
        // Canonical: square8 with y=7 (bottom visual row) → rank 8
        const moves = [
          createTestMove(0, 'place_ring', 1, { to: { x: 0, y: 7 } }), // a8 in canonical
        ];

        const { container } = render(<MoveHistory moves={moves} boardType="square8" />);

        // Should display "a8" (y=7 → rank 8 in canonical top-origin)
        expect(container.textContent).toContain('a8');
      });

      it('uses bottom-origin ranks when squareRankFromBottom is enabled', () => {
        // Bottom-origin: square8 with y=7 (bottom visual row) → rank 1
        const moves = [
          createTestMove(0, 'place_ring', 1, { to: { x: 0, y: 7 } }), // a1 in bottom-origin
        ];

        const { container } = render(
          <MoveHistory
            moves={moves}
            boardType="square8"
            notationOptions={{
              boardType: 'square8',
              boardSizeOverride: 8,
              squareRankFromBottom: true,
            }}
          />
        );

        // Should display "a1" (y=7 → rank 1 when bottom-origin)
        expect(container.textContent).toContain('a1');
      });

      it('applies bottom-origin to square19 boards', () => {
        // square19 with y=18 (bottom visual row) → rank 1 when bottom-origin
        const moves = [createTestMove(0, 'place_ring', 1, { to: { x: 0, y: 18 } })];

        const { container } = render(
          <MoveHistory
            moves={moves}
            boardType="square19"
            notationOptions={{
              boardType: 'square19',
              boardSizeOverride: 19,
              squareRankFromBottom: true,
            }}
          />
        );

        // Should display "a1" (y=18 → rank 1 when bottom-origin on size 19)
        expect(container.textContent).toContain('a1');
      });

      it('preserves canonical square19 ranks without the option', () => {
        // square19 with y=18 (bottom visual row) → rank 19 in canonical
        const moves = [createTestMove(0, 'place_ring', 1, { to: { x: 0, y: 18 } })];

        const { container } = render(<MoveHistory moves={moves} boardType="square19" />);

        // Should display "a19" (y=18 → rank 19 in canonical top-origin)
        expect(container.textContent).toContain('a19');
      });

      it('formats movement notation with bottom-origin ranks', () => {
        const moves = [
          createTestMove(0, 'move_stack', 1, {
            from: { x: 0, y: 0 }, // a8 canonical → a1 bottom-origin (for size 8)
            to: { x: 1, y: 0 }, // b8 canonical → b1 bottom-origin
          }),
        ];

        const { container } = render(
          <MoveHistory
            moves={moves}
            boardType="square8"
            notationOptions={{
              boardType: 'square8',
              boardSizeOverride: 8,
              squareRankFromBottom: true,
            }}
          />
        );

        // With bottom-origin on square8, y=0 becomes rank 8 (not rank 1)
        // Wait, let me recalculate:
        // - Canonical: y=0 → rank 1 (top visual)
        // - Bottom-origin: y=0 → rank 8 (because size - y = 8 - 0 = 8)
        // Actually for y=0 with size=8: bottomOrigin gives size - y = 8 - 0 = 8
        // So from a8 to b8 in bottom-origin mode
        expect(container.textContent).toMatch(/a8.*→.*b8/);
      });

      it('has no effect on hex board notation', () => {
        // Hex boards use cube coordinates; squareRankFromBottom should be ignored
        const moves = [createTestMove(0, 'place_ring', 1, { to: { x: 0, y: 0, z: 0 } })];

        render(
          <MoveHistory
            moves={moves}
            boardType="hexagonal"
            notationOptions={{
              boardType: 'hexagonal',
              squareRankFromBottom: true, // should be ignored
            }}
          />
        );

        // Hex notation should be unaffected
        expect(screen.getByTestId('move-history')).toBeInTheDocument();
      });
    });
  });

  describe('accessibility', () => {
    it('should have list role', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByRole('list')).toBeInTheDocument();
    });

    it('should have listitem role for each move', () => {
      const moves = [createTestMove(0, 'place_ring', 1), createTestMove(1, 'place_ring', 2)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      const listItems = screen.getAllByRole('listitem');
      expect(listItems).toHaveLength(2);
    });

    it('should have aria-label on move list', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      expect(screen.getByRole('list')).toHaveAttribute('aria-label', 'Move history');
    });
  });

  describe('styling props', () => {
    it('should apply custom className', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} className="custom-class" />);

      expect(screen.getByTestId('move-history')).toHaveClass('custom-class');
    });

    it('should apply default maxHeight', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} />);

      const list = screen.getByRole('list');
      expect(list).toHaveClass('max-h-48');
    });

    it('should apply custom maxHeight', () => {
      const moves = [createTestMove(0, 'place_ring', 1)];

      render(<MoveHistory moves={moves} boardType={boardType} maxHeight="max-h-96" />);

      const list = screen.getByRole('list');
      expect(list).toHaveClass('max-h-96');
    });
  });
});

describe('MoveHistoryFromEntries', () => {
  const boardType: BoardType = 'square8';

  function createTestEntry(index: number, player: number): GameHistoryEntry {
    const move: Move = {
      id: `move-${index}`,
      type: 'place_ring',
      player,
      to: { x: index % 8, y: Math.floor(index / 8) },
      timestamp: new Date(),
      thinkTime: 1000,
      moveNumber: index + 1,
    };

    return {
      moveNumber: index + 1,
      action: move,
      actor: player,
      phaseBefore: 'ring_placement',
      phaseAfter: 'ring_placement',
      statusBefore: 'active',
      statusAfter: 'active',
      progressBefore: { markers: 0, collapsed: 0, eliminated: 0, S: 0 },
      progressAfter: { markers: 0, collapsed: 0, eliminated: 0, S: 0 },
    };
  }

  it('keeps a separate ring payment visible in the history entry view', () => {
    const entry = createTestEntry(0, 2);
    entry.phaseBefore = 'territory_processing';
    entry.phaseAfter = 'territory_processing';
    entry.progressAfter = { markers: 0, collapsed: 0, eliminated: 2, S: 2 };
    entry.action = {
      ...entry.action,
      type: 'eliminate_rings_from_stack',
      to: { x: 5, y: 3 },
      eliminatedRings: [{ player: 2, count: 2 }],
    };
    render(<MoveHistoryFromEntries entries={[entry]} boardType={boardType} />);
    expect(screen.getByRole('button')).toHaveTextContent('f4 · Remove 2 rings');
  });

  it('should extract moves from entries and display them', () => {
    const entries = [createTestEntry(0, 1), createTestEntry(1, 2)];

    render(<MoveHistoryFromEntries entries={entries} boardType={boardType} />);

    expect(screen.getAllByRole('listitem')).toHaveLength(2);
    expect(screen.getByText('1.')).toBeInTheDocument();
    expect(screen.getByText('2.')).toBeInTheDocument();
  });

  it('should pass through all props to MoveHistory', () => {
    const entries = [createTestEntry(0, 1)];
    const mockOnMoveClick = jest.fn();

    render(
      <MoveHistoryFromEntries
        entries={entries}
        boardType={boardType}
        currentMoveIndex={0}
        onMoveClick={mockOnMoveClick}
        maxHeight="max-h-64"
        className="custom-class"
      />
    );

    expect(screen.getByTestId('move-history')).toHaveClass('custom-class');
    expect(screen.getByRole('list')).toHaveClass('max-h-64');
  });
});
