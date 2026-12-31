import React from 'react';
import { render, screen } from '@testing-library/react';
import { buildPosition } from '../utils/finalRankingCases';
import { toVictoryViewModel } from '../../src/client/adapters/gameViewModels';
import { VictoryModal } from '../../src/client/components/VictoryModal';
import type { GameResult, GameState, Player } from '../../src/shared/types/game';

jest.mock('../../src/client/utils/rulesUxTelemetry', () => ({
  logRulesUxEvent: jest.fn(),
  newOverlaySessionId: jest.fn(() => 'overlay-session'),
}));

jest.mock('../../src/client/components/TeachingOverlay', () => {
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

function buildPlayers(): Player[] {
  return [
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
}

function buildGameResult(): GameResult {
  return {
    winner: 1,
    reason: 'ring_elimination',
    finalScore: {
      ringsEliminated: { 1: 15, 2: 8 },
      territorySpaces: { 1: 20, 2: 10 },
      ringsRemaining: { 1: 3, 2: 10 },
    },
  };
}

function buildGameState(players: Player[]): GameState {
  const now = new Date();
  return {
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
    gameStatus: 'finished',
    createdAt: now,
    lastMoveAt: now,
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: 36,
    totalRingsEliminated: 23,
    victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
    territoryVictoryThreshold: 33,
  };
}

describe('VictoryModal render', () => {
  it('emits weird_state_banner_impression once per open', () => {
    const { logRulesUxEvent } = require('../../src/client/utils/rulesUxTelemetry');
    (logRulesUxEvent as jest.Mock).mockClear();

    const players = buildPlayers();
    const gameState = buildGameState(players);
    const gameResult: GameResult = {
      ...buildGameResult(),
      reason: 'game_completed', // maps to structural-stalemate weird state
    };

    const { rerender } = render(
      <VictoryModal
        isOpen
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(logRulesUxEvent).toHaveBeenCalledTimes(1);

    // Rerender with the same references should not emit again
    rerender(
      <VictoryModal
        isOpen
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(logRulesUxEvent).toHaveBeenCalledTimes(1);
  });

  it('allows weird_state_banner_impression to fire again after close/reopen', () => {
    const { logRulesUxEvent } = require('../../src/client/utils/rulesUxTelemetry');
    (logRulesUxEvent as jest.Mock).mockClear();

    const players = buildPlayers();
    const gameState = buildGameState(players);
    const gameResult: GameResult = {
      ...buildGameResult(),
      reason: 'game_completed',
    };

    const { rerender } = render(
      <VictoryModal
        isOpen
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(logRulesUxEvent).toHaveBeenCalledTimes(1);

    // Close the modal
    rerender(
      <VictoryModal
        isOpen={false}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    // Reopen should log again
    rerender(
      <VictoryModal
        isOpen
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(logRulesUxEvent).toHaveBeenCalledTimes(2);
  });
});

describe('VictoryModal final points', () => {
  it.each([
    ['completed', [40, 7], 1, 'Points (target 36)'],
    ['completed', [18, 7], 1, 'Ring elimination tiebreak'],
    ['active', [18, 7], undefined, 'Points or ring tiebreak (target 36)'],
    ['completed', [7, 40], 2, 'Points or ring tiebreak (target 36)'],
  ] as const)(
    'labels a multiplier result without score rows on a board marked %s (%j)',
    (gameStatus, points, winner, label) => {
      const players = buildPlayers();
      const state = Object.assign(buildGameState(players), {
        gameStatus,
        winner,
        rulesOptions: { scoring: 'multiplier' as const, pointsTarget: 36 },
        turnPoints: { points: [...points], ringsAtTurnStart: 0 },
      });
      const result = { ...buildGameResult(), finalScore: undefined } as unknown as GameResult;
      render(
        <VictoryModal
          isOpen
          gameResult={result}
          players={players}
          gameState={state}
          onClose={jest.fn()}
          onReturnToLobby={jest.fn()}
        />
      );
      expect(screen.getByRole('dialog').textContent).toContain(
        label + '. Final scores unavailable.'
      );
      expect(screen.queryByRole('table')).toBeNull();
    }
  );

  function show(
    points: number[] | undefined,
    options: {
      target?: number | null;
      copiedRoster?: boolean;
      tiedTerritory?: boolean;
      reason?: GameResult['reason'];
      status?: GameState['gameStatus'];
      boardWinner?: number;
    } = {}
  ) {
    const players = buildPlayers();
    const state = Object.assign(buildGameState(players), {
      gameStatus: options.status ?? 'completed',
      winner: options.boardWinner ?? 1,
      rulesOptions: {
        scoring: 'multiplier' as const,
        ...(options.target === null ? {} : { pointsTarget: options.target ?? 48 }),
      },
      ...(points && { turnPoints: { points, ringsAtTurnStart: 0 } }),
    });
    const result = buildGameResult();
    result.reason = options.reason ?? result.reason;
    if (result.reason === 'territory_control') result.finalScore.territorySpaces[1] = 33;
    if (options.tiedTerritory) result.finalScore.territorySpaces[2] = 20;

    // The roster can be rebuilt from another read, in a different order.
    render(
      <VictoryModal
        isOpen
        gameResult={result}
        players={options.copiedRoster ? buildPlayers().reverse() : players}
        gameState={state}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    const table = screen.getByRole('table') as HTMLTableElement;
    const column = Array.from(table.rows[0].cells).findIndex((cell) =>
      cell.textContent?.startsWith('Points')
    );
    expect(column).toBeGreaterThan(-1);
    return {
      header: table.rows[0].cells[column].textContent,
      totals: Array.from(table.rows)
        .slice(1)
        .map((row) => row.cells[column].textContent),
    };
  }

  it('matches copied players by seat, independent of roster and display order', () => {
    const { totals, header } = show([51, 7], { copiedRoster: true });
    expect(header).toContain('48');
    expect(totals).toEqual(['51', '7']);
    expect(screen.queryByText(/reached the ring elimination target/i)).toBeNull();
  });

  it('preserves a genuine zero in a territory win', () => {
    expect(show([0, 18], { reason: 'territory_control' }).totals).toEqual(['0', '18']);
  });

  it('keeps the totals when the same player reaches the territory and points targets', () => {
    expect(show([48, 7], { reason: 'territory_control' }).totals).toEqual(['48', '7']);
    expect(screen.queryByText(/scored 48 points/i)).toBeNull();
  });

  it('withholds totals that put a different player at the target in a territory win', () => {
    expect(show([10, 48], { reason: 'territory_control' }).totals).toEqual([
      'Unavailable',
      'Unavailable',
    ]);
  });

  it('keeps three copied seats with their names and points in the view-model-only path', () => {
    const players = buildPlayers();
    players.push({ ...players[1], id: 'p3', playerNumber: 3, username: 'Cara' });
    const state = buildGameState(players);
    state.maxPlayers = 3;
    state.gameStatus = 'completed';
    state.winner = 3;
    state.rulesOptions = { scoring: 'multiplier', swapRuleEnabled: false, pointsTarget: 48 };
    state.turnPoints = { points: [18, 0, 52], ringsAtTurnStart: 0 };
    const result = {
      ...buildGameResult(),
      winner: 3,
      finalRanking: { ranks: { 1: 2, 2: 3, 3: 1 } },
    };
    const roster = [players[1], players[2], players[0]].map((p) => ({ ...p }));
    const viewModel = toVictoryViewModel(result, roster, state);
    render(
      <VictoryModal isOpen viewModel={viewModel} onClose={jest.fn()} onReturnToLobby={jest.fn()} />
    );
    const rows = Array.from((screen.getByRole('table') as HTMLTableElement).rows).slice(1);
    expect(rows.map((row) => row.cells[2].textContent)).toEqual(['52', '18', '0']);
    expect(rows[0].cells[1]).toHaveTextContent('Cara');
    expect(rows[1].cells[1]).toHaveTextContent('Alice');
    expect(rows[2].cells[1]).toHaveTextContent('Bob');
    // With three columns of numbers a fixed width leaves a phone no room for the names.
    for (const name of [/^Points/, /^Territory/])
      expect(screen.getByRole('columnheader', { name })).toHaveClass('@max-[24rem]:w-px');
  });

  it('keeps valid legacy tiebreak scores on finished boards', () => {
    const { totals } = show([15, 39], { status: 'finished', tiedTerritory: true });
    expect(totals).toEqual(['15', '39']);
    expect(screen.getByText(/Rings out come next/i)).toBeVisible();
  });

  it('withholds totals and the scoring claim when the final board says another seat won', () => {
    expect(show([51, 7], { boardWinner: 2 }).totals).toEqual(['Unavailable', 'Unavailable']);
    expect(screen.queryByText(/scored 51 points/i)).toBeNull();
  });

  it('keeps the actual points when eliminated rings broke a tie', () => {
    expect(show([15, 39], { tiedTerritory: true }).totals).toEqual(['15', '39']);
    expect(screen.queryByText(/reached the ring elimination target/i)).toBeNull();
  });

  it.each([
    { label: 'missing', points: undefined },
    { label: 'partial', points: [51] },
    { label: 'invalid', points: [51, -1] },
    { label: 'fractional', points: [51, 2.5] },
    { label: 'extra', points: [51, 2, 0] },
    { label: 'contradictory', points: [10, 48] },
    { label: 'sparse', points: Array<number>(2) },
  ])('distinguishes $label totals from actual zeroes', ({ points }) => {
    expect(show(points).totals).toEqual(['Unavailable', 'Unavailable']);
  });

  it('does not pass off a retained earlier board as final scores', () => {
    expect(show([12, 5], { status: 'active' }).totals).toEqual(['Unavailable', 'Unavailable']);
  });

  it('retains the last recorded totals for an abandoned game', () => {
    expect(show([12, 5], { status: 'abandoned', reason: 'abandonment' }).totals).toEqual([
      '12',
      '5',
    ]);
  });

  it('does not invent a missing target from modern defaults or the ring threshold', () => {
    expect(show([51, 7], { target: null })).toEqual({ header: 'Points', totals: ['51', '7'] });
  });
});

describe('final board places', () => {
  // Only the marker tiebreak changes. The announced score and winner are the same.
  const board = (seat: 2 | 3) =>
    buildPosition(1, [
      [1, 18],
      [2, 1, seat === 2 ? 1 : 0],
      [2, 1, seat === 3 ? 1 : 0],
    ]);
  const result: GameResult = {
    reason: 'ring_elimination',
    winner: 1,
    finalScore: {
      territorySpaces: { 1: 1, 2: 2, 3: 2 },
      ringsEliminated: { 1: 18, 2: 1, 3: 1 },
      ringsRemaining: { 1: 1, 2: 1, 3: 1 },
    },
  };

  function display(state: GameState, announced: GameResult) {
    const vm = toVictoryViewModel(announced, state.players, state);
    if (!vm) throw new Error('Missing result');
    return <VictoryModal isOpen viewModel={vm} onClose={jest.fn()} onReturnToLobby={jest.fn()} />;
  }

  it.each(['paused', 'waiting', 'active'] as const)(
    'does not rank a retained %s position before the finish',
    (gameStatus) => {
      const announced = { ...result };
      const page = render(display({ ...board(2), gameStatus, winner: undefined }, announced));
      expect(screen.queryByRole('columnheader', { name: 'Place' })).toBeNull();
      page.rerender(display({ ...board(3), winner: undefined }, announced));
      expect(screen.getAllByRole('row')[2].textContent).toContain('Player 3');
    }
  );

  it('follows a correction to the last board while the result stays the same', () => {
    const announced = { ...result };
    const page = render(display(board(2), announced));
    expect(screen.getAllByRole('row')[2].textContent).toContain('Player 2');
    page.rerender(display({ ...board(3), gameStatus: 'finished' }, announced));
    expect(screen.getAllByRole('row')[2].textContent).toContain('Player 3');
    expect(screen.getAllByRole('row')[3].textContent).toContain('Player 2');
  });

  it('follows a revised result even when the board omits the winner and stays the same', () => {
    const snapshot = { ...board(2), winner: undefined };
    const page = render(display(snapshot, result));
    expect(screen.getAllByRole('row')[1].textContent).toContain('Player 1');
    page.rerender(display(snapshot, { ...result, winner: 3 }));
    expect(screen.getAllByRole('row')[1].textContent).toContain('Player 3');
  });

  it('shows the missing places when the final board restores a recorded departure', () => {
    const announced = { ...result, reason: 'timeout' as const };
    const state = { ...board(2), rulesOptions: { departureProtocol: 'play-on-v1' as const } };
    const page = render(display(state, announced));
    expect(screen.queryByRole('columnheader', { name: 'Place' })).toBeNull();
    page.rerender(
      display(
        {
          ...state,
          moveHistory: [
            {
              type: 'timeout',
              id: 'expiry',
              player: 2,
              moveNumber: 1,
              timestamp: new Date(0),
              thinkTime: 0,
              to: { x: 0, y: 0 },
            },
          ],
        },
        announced
      )
    );
    expect(screen.getAllByRole('row')[3].textContent).toContain('ran out of time');
  });

  it('does not infer places from a conflicting winner and keeps supplied places authoritative', () => {
    const stale = { ...board(2), winner: 2 };
    const page = render(display(stale, { ...result }));
    expect(screen.queryByRole('columnheader', { name: 'Place' })).toBeNull();
    page.rerender(display(stale, { ...result, finalRanking: { ranks: { 1: 1, 2: 3, 3: 2 } } }));
    expect(screen.getAllByRole('row')[2].textContent).toContain('Player 3');
  });

  const ranks = { 1: 1, 2: 2, 3: 3 };
  it.each([
    ['missing ranks', { left: [3] }],
    ['partial seats', { ranks: { 1: 1, 3: 2 } }],
    ['extra seats', { ranks: { ...ranks, 4: 4 } }],
    ['an array', { ranks: [0, 1, 2, 3] }],
    ['string places', { ranks: { ...ranks, 3: '3' } }],
    ['a different winner', { ranks: { 1: 2, 2: 1, 3: 3 } }],
    ['two first places', { ranks: { 1: 1, 2: 1, 3: 3 } }],
    ['no second place', { ranks: { 1: 1, 2: 3, 3: 3 } }],
    ['an early leaver ranked over a stayer', { ranks, left: [2] }],
    ['a leaver tied with a stayer', { ranks: { ...ranks, 3: 2 }, left: [2] }],
    ['duplicate leavers', { ranks, left: [3, 3] }],
    ['unknown finish without a tie', { ranks, eliminationOrderUnknown: [2, 3] }],
    ['unknown seat', { ranks, left: [4] }],
    ['invalid departure data', { ranks, left: {} }],
    ['invalid tie data', { ranks: { ...ranks, 3: 2 }, eliminationOrderUnknown: {} }],
  ] as const)('withholds malformed hosted places with %s without losing the scores', (_, raw) => {
    const finalRanking = JSON.parse(JSON.stringify(raw));
    const state = board(2);
    const vm = toVictoryViewModel({ ...result, finalRanking }, state.players, state);
    expect(vm?.finalStats.map((row) => row.place)).toEqual([undefined, undefined, undefined]);
    expect(vm?.winner?.playerNumber).toBe(1);
    expect(vm?.finalStats[0].ringsEliminated).toBe(18);
  });

  it('keeps malformed hosted places out of the stalemate explanation', () => {
    const finalRanking = JSON.parse('{"left":{}}');
    render(display(board(2), { ...result, reason: 'game_completed', finalRanking }));
    expect(screen.getByRole('dialog').textContent).toContain('territory was level');
    expect(screen.queryByRole('columnheader', { name: 'Place' })).toBeNull();
  });

  it('keeps valid hosted places for simultaneous departures', () => {
    const finalRanking = { ranks: { ...ranks, 3: 2 }, left: [3, 2] };
    render(display(board(2), { ...result, reason: 'timeout', finalRanking }));
    expect(screen.getAllByText('2nd')).toHaveLength(2);
    expect(screen.getAllByText('left the game')).toHaveLength(2);
  });

  it('keeps valid hosted places with an unresolved tie', () => {
    const finalRanking = { ranks: { ...ranks, 3: 2 }, eliminationOrderUnknown: [2, 3] };
    render(display(board(2), { ...result, finalRanking }));
    expect(screen.getAllByText('2nd')).toHaveLength(2);
    expect(screen.getAllByText('order not recorded')).toHaveLength(2);
  });
});
