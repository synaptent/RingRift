import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView } from '../../../src/client/components/BoardView';
import type { BoardState, Position } from '../../../src/shared/types/game';

function createBoard(): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };
}

describe('BoardView chain capture path overlay', () => {
  it('renders chain capture arrow overlay when path has multiple positions', () => {
    const board = createBoard();
    // Provide two positions so the overlay draws at least one segment.
    const chainCapturePath: Position[] = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 1 },
    ];

    render(<BoardView boardType="square8" board={board} chainCapturePath={chainCapturePath} />);

    const overlay = screen.getByTestId('chain-capture-path');
    // One arrow per hop, and a ring on every space the chain has stood on.
    expect(overlay.querySelectorAll('line')).toHaveLength(2);
    expect(overlay.querySelectorAll('circle')).toHaveLength(3);
  });

  // A chain capture may jump back and forth over the same cells. The overlay
  // keyed arrows by "from->to" and rings by cell, so a repeated hop gave two
  // children the same key (React warned in the browser on a 4-AI game) and
  // could drop or duplicate arrows. Every hop now gets its own arrow.
  it('draws one arrow per hop when the chain revisits a cell', () => {
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});

    const board = createBoard();
    const path: Position[] = [
      { x: 5, y: 0 },
      { x: 1, y: 0 },
      { x: 5, y: 0 },
      { x: 1, y: 0 },
    ];
    render(<BoardView boardType="square8" board={board} chainCapturePath={path} />);

    expect(screen.getByTestId('chain-capture-path').querySelectorAll('line')).toHaveLength(3);
    const dupKeyWarnings = errorSpy.mock.calls.filter((c) =>
      String(c[0]).includes('two children with the same key')
    );
    expect(dupKeyWarnings).toHaveLength(0);

    errorSpy.mockRestore();
  });
});
