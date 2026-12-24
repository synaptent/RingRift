/**
 * The last move stays readable after it is played: the stack travels along its
 * path, then a trace of the move remains. Players who ask for less motion get the
 * trace straight away and no travel.
 */
import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import type { BoardState } from '../../../src/shared/types/game';

const board: BoardState = {
  stacks: new Map([
    [
      '4,2',
      { position: { x: 4, y: 2 }, rings: [1], stackHeight: 1, capHeight: 1, controllingPlayer: 1 },
    ],
  ]),
  markers: new Map([['1,2', { player: 1, position: { x: 1, y: 2 }, type: 'regular' as const }]]),
  collapsedSpaces: new Map(),
  territories: new Map(),
  formedLines: [],
  eliminatedRings: {},
  size: 8,
  type: 'square8',
};

const move: MoveAnimationData = {
  type: 'move',
  from: { x: 1, y: 2 },
  to: { x: 4, y: 2 },
  playerNumber: 1,
  id: 'move-1',
};

const show = (pendingAnimation?: MoveAnimationData) =>
  render(
    <AccessibilityProvider>
      <BoardView boardType="square8" board={board} pendingAnimation={pendingAnimation} />
    </AccessibilityProvider>
  );

describe('the last move on the board', () => {
  afterEach(() => localStorage.clear());

  it('carries the stack along its path', () => {
    show(move);
    expect(screen.getByTestId('moving-stack')).toBeInTheDocument();
  });

  it('puts the stack in place even when the browser stops drawing frames', () => {
    jest.useFakeTimers();
    const frames = jest.spyOn(window, 'requestAnimationFrame').mockReturnValue(0);
    try {
      show(move);
      const stack = () => document.querySelector('[data-x="4"][data-y="2"] g[opacity="0"]');
      expect(stack()).not.toBeNull();
      act(() => {
        jest.advanceTimersByTime(1000);
      });
      expect(screen.queryByTestId('moving-stack')).toBeNull();
      expect(stack()).toBeNull();
    } finally {
      frames.mockRestore();
      jest.useRealTimers();
    }
  });

  it('leaves out the travel but keeps the trace when motion is reduced', () => {
    localStorage.setItem(
      'ringrift-accessibility-preferences',
      JSON.stringify({ reducedMotion: true })
    );
    show(move);
    expect(screen.queryByTestId('moving-stack')).toBeNull();
    expect(screen.getByTestId('last-move-trace')).toBeInTheDocument();
  });

  it('draws no trace before the first move', () => {
    show();
    expect(screen.queryByTestId('last-move-trace')).toBeNull();
  });
});
