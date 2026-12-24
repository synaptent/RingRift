import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView } from '../../../src/client/components/BoardView';
import type { BoardState } from '../../../src/shared/types/game';

function createBoard(type: 'square8' | 'square19' | 'hexagonal', size: number): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size,
    type,
  };
}

describe('BoardView movement grid overlay', () => {
  it('renders movement grid SVG when showMovementGrid is true (square8)', () => {
    const board = createBoard('square8', 8);
    render(<BoardView boardType="square8" board={board} showMovementGrid={true} />);

    const lines = screen.getByTestId('movement-grid');
    // 7 per row and column each way, and 49 for each diagonal direction.
    expect(lines.querySelectorAll('line')).toHaveLength(7 * 8 * 2 + 49 * 2);
    expect(lines.querySelectorAll('circle')).toHaveLength(64);
  });

  it('renders movement grid for hex boards using cube coordinates', () => {
    const board = createBoard('hexagonal', 3);
    render(<BoardView boardType="hexagonal" board={board} showMovementGrid={true} />);

    // Seven spaces, one in the middle: six spokes and six sides.
    const lines = screen.getByTestId('movement-grid');
    expect(lines.querySelectorAll('line')).toHaveLength(12);
    expect(lines.querySelectorAll('circle')).toHaveLength(7);
  });
});
