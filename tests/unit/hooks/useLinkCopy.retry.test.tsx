import '@testing-library/jest-dom';
import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import { useLinkCopy } from '../../../src/client/hooks/useLinkCopy';
import type { GameResult, GameState, Player } from '../../../src/shared/types/game';

jest.mock('../../../src/client/utils/rulesUxTelemetry', () => ({
  logRulesUxEvent: jest.fn(),
  newOverlaySessionId: jest.fn(() => 'overlay-session'),
}));

jest.mock('../../../src/client/components/TeachingOverlay', () => {
  const React = require('react');
  return {
    TeachingOverlay: ({ children }: { children: React.ReactNode }) =>
      React.createElement('div', { 'data-testid': 'teaching-overlay' }, children),
    useTeachingOverlay: () => ({
      currentTopic: null,
      isOpen: false,
      showTopic: jest.fn(),
      hideTopic: jest.fn(),
    }),
  };
});

const PATH = '/sandbox?preset=sq8-1h-1ai';

function buildVictoryProps() {
  const players: Player[] = [
    {
      id: 'p1',
      username: 'Alice',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 3,
      eliminatedRings: 15,
      territorySpaces: 20,
    },
    {
      id: 'p2',
      username: 'Bob',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 10,
      eliminatedRings: 8,
      territorySpaces: 10,
    },
  ];
  const gameResult: GameResult = {
    winner: 1,
    reason: 'ring_elimination',
    finalScore: {
      ringsEliminated: { 1: 15, 2: 8 },
      territorySpaces: { 1: 20, 2: 10 },
      ringsRemaining: { 1: 3, 2: 10 },
    },
  };
  const now = new Date();
  const gameState: GameState = {
    id: 'g1',
    boardType: 'square8',
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: { 1: 15, 2: 8 },
      size: 8,
      type: 'square8',
    },
    players,
    currentPhase: 'game_over',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'completed',
    createdAt: now,
    lastMoveAt: now,
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: 36,
    totalRingsEliminated: 23,
    victoryThreshold: 18,
    territoryVictoryThreshold: 33,
  };
  return { players, gameResult, gameState };
}

describe('VictoryModal Share a link retry state isolation', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    Object.defineProperty(navigator, 'share', {
      configurable: true,
      value: undefined,
    });
  });

  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('clears the manual-copy box in VictoryModal when a second Share a link click succeeds immediately', async () => {
    let resolveSlow!: () => void;
    const writeText = jest
      .fn<Promise<void>, [string]>()
      .mockImplementationOnce(
        () =>
          new Promise<void>((resolve) => {
            resolveSlow = resolve;
          })
      )
      .mockResolvedValueOnce(undefined);

    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    const { players, gameResult, gameState } = buildVictoryProps();
    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    const shareButton = screen.getByRole('button', { name: 'Share a link' });
    fireEvent.click(shareButton);
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    expect(screen.getByLabelText('Select and copy this link')).toBeInTheDocument();

    await act(async () => {
      resolveSlow();
      await Promise.resolve();
    });
    expect(screen.getByLabelText('Select and copy this link')).toBeInTheDocument();

    // After the 2s copied reset, player clicks Share a link again and clipboard resolves immediately.
    act(() => {
      jest.advanceTimersByTime(2000);
    });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Share a link' }));
      await Promise.resolve();
    });
    expect(screen.getByRole('button', { name: 'Link copied' })).toBeInTheDocument();
    expect(screen.queryByLabelText('Select and copy this link')).not.toBeInTheDocument();
  });

  it('invokes fallback on a subsequent fast clipboard failure after an earlier slow attempt', async () => {
    let rejectSlow!: (err: Error) => void;
    const writeText = jest
      .fn<Promise<void>, [string]>()
      .mockImplementationOnce(
        () =>
          new Promise<void>((_resolve, reject) => {
            rejectSlow = reject;
          })
      )
      .mockRejectedValueOnce(new Error('denied'));

    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    const fallback = jest.fn(() => true);
    const { result } = renderHook(() => useLinkCopy(PATH, { fallback }));

    let first!: Promise<void>;
    act(() => {
      first = result.current.copy();
    });
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    await act(async () => {
      rejectSlow(new Error('slow denied'));
      await first;
    });
    expect(fallback).not.toHaveBeenCalled();

    await act(async () => {
      await result.current.copy();
    });
    expect(fallback).toHaveBeenCalledTimes(1);
    expect(fallback).toHaveBeenCalledWith(window.location.origin + PATH);
    expect(result.current.copied).toBe(true);
    expect(result.current.manualLink).toBeNull();
  });
});
