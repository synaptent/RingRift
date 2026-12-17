import React from 'react';
import { render } from '@testing-library/react';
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
    const rectSpy = jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function getRect(this: HTMLElement) {
        const xAttr = this.getAttribute?.('data-x');
        const yAttr = this.getAttribute?.('data-y');
        const base = 20;
        const left = xAttr != null ? Number(xAttr) * base : 0;
        const top = yAttr != null ? Number(yAttr) * base : 0;
        const width = 20;
        const height = 20;

        return {
          x: left,
          y: top,
          width,
          height,
          top,
          left,
          right: left + width,
          bottom: top + height,
          toJSON: () => ({}),
        } as DOMRect;
      });

    const board = createBoard();
    // Provide two positions so the overlay draws at least one segment.
    const chainCapturePath: Position[] = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 1 },
    ];

    const { container, rerender } = render(
      <BoardView boardType="square8" board={board} chainCapturePath={chainCapturePath} />
    );

    // Rerender to allow refs to be set before overlay computation.
    rerender(<BoardView boardType="square8" board={board} chainCapturePath={chainCapturePath} />);

    const overlay = container.querySelector('svg');
    expect(overlay).toBeInTheDocument();
    // Expect at least one line segment and a highlight circle.
    expect(overlay?.querySelectorAll('line').length).toBeGreaterThan(0);
    expect(overlay?.querySelectorAll('circle').length).toBeGreaterThan(0);

    rectSpy.mockRestore();
  });

  // A chain capture may jump back and forth over the same cells. The overlay
  // keyed arrows by "from->to" and rings by cell, so a repeated hop gave two
  // children the same key (React warned in the browser on a 4-AI game) and
  // could drop or duplicate arrows. Every hop now gets its own arrow.
  it('draws one arrow per hop when the chain revisits a cell', () => {
    const rectSpy = jest
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function getRect(this: HTMLElement) {
        const x = Number(this.getAttribute?.('data-x') ?? 0) * 20;
        const y = Number(this.getAttribute?.('data-y') ?? 0) * 20;
        return {
          x,
          y,
          left: x,
          top: y,
          width: 20,
          height: 20,
          right: x + 20,
          bottom: y + 20,
          toJSON: () => ({}),
        } as DOMRect;
      });
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});

    const board = createBoard();
    const path: Position[] = [
      { x: 5, y: 0 },
      { x: 1, y: 0 },
      { x: 5, y: 0 },
      { x: 1, y: 0 },
    ];
    const { container, rerender } = render(
      <BoardView boardType="square8" board={board} chainCapturePath={path} />
    );
    rerender(<BoardView boardType="square8" board={board} chainCapturePath={path} />);

    const overlay = container.querySelector('svg');
    expect(overlay?.querySelectorAll('line').length).toBe(3);
    const dupKeyWarnings = errorSpy.mock.calls.filter((c) =>
      String(c[0]).includes('two children with the same key')
    );
    expect(dupKeyWarnings).toHaveLength(0);

    errorSpy.mockRestore();
    rectSpy.mockRestore();
  });
});
