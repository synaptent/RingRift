import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameHistoryPanel } from '../../../src/client/components/GameHistoryPanel';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';

import { gameApi, type GameHistoryResponse } from '../../../src/client/services/api';
import { loadOnlineReview, sameReviewPosition } from '../../../src/client/services/gameReview';
import { reconstructStateAtMove } from '../../../src/shared/engine/replayHelpers';
import type { GameState, Move } from '../../../src/shared/types/game';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import source from '../../fixtures/hosted-recovery-712.json';

jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

// A synthetic hosted game. After the swap, seat 2 pays a four-ring cap at
// move 131. The engine still reaches the same winner if the room misreports it.
const record = source as unknown as GameRecord;
const swap = record.moves.find((m) => m.type === 'swap_sides')?.moveNumber ?? Infinity;
const players = record.players.map((p) => ({ ...p, id: 'p' + p.playerNumber, rating: 1500 }));
const history: GameHistoryResponse = {
  gameId: source.id,
  totalMoves: source.totalMoves,
  rngSeed: source.rngSeed,
  rulesOptions: source.rulesOptions,
  moves: record.moves.map((move) => {
    const player = players[(move.moveNumber > swap ? 3 - move.player : move.player) - 1];
    return {
      moveNumber: move.moveNumber,
      moveType: move.type,
      moveData: { ...move },
      playerId: player.id,
      playerName: player.username,
      timestamp: source.startedAt,
    };
  }),
  result: { winner: source.winner, reason: 'last_player_standing', finalScore: source.finalScore },
};
let game: GameState;
beforeAll(() => {
  // The saved exercise has anonymous seats. Use the same synthetic accounts
  // as the hosted details so the engine swaps their actual identities.
  game = reconstructStateAtMove({ ...record, players }, record.totalMoves);
  expect(game.moveHistory[130]).toMatchObject({
    type: 'forced_elimination',
    eliminatedRings: [{ player: 2, count: 4 }],
  });
});
beforeEach(() => {
  jest.mocked(gameApi.getGameHistory).mockResolvedValue(history);
  jest.mocked(gameApi.getGameDetails).mockResolvedValue({
    id: source.id,
    status: 'completed',
    boardType: source.boardType,
    maxPlayers: source.numPlayers,
    players,
    isRated: false,
    allowSpectators: true,
    moveCount: source.totalMoves,
    winner: players[1],
    createdAt: source.startedAt,
    updatedAt: source.endedAt,
  });
});

function corrected(change: (move: Move) => void) {
  const moveHistory = game.moveHistory.slice();
  const move = { ...moveHistory[130] };
  change(move);
  moveHistory[130] = move;
  return { ...game, moveHistory };
}

it.each([
  ['amount', { eliminatedRings: [{ player: 2, count: 1 }] }],
  ['payer', { eliminatedRings: [{ player: 1, count: 4 }] }],
  ['context', { eliminationContext: 'line' }],
  ['source', { eliminationFromStack: { position: { x: 1, y: 1 }, capHeight: 1, totalHeight: 1 } }],
] as const)(
  'a corrected forced elimination %s invalidates an open review and blocks retry',
  async (_, change) => {
    const next = corrected((m) => Object.assign(m, change));
    expect(sameReviewPosition(game, next)).toBe(false);
    await expect(loadOnlineReview(next)).rejects.toThrow(/move 131/i);
  }
);

function omitRecordedCost() {
  const moves = history.moves.map((row) => {
    if (row.moveNumber !== 131) return row;
    const moveData = { ...row.moveData };
    delete moveData.eliminatedRings;
    return { ...row, moveData };
  });
  jest.mocked(gameApi.getGameHistory).mockResolvedValue({ ...history, moves });
}

it('checks the room payment even if the stored move omitted its cost', async () => {
  omitRecordedCost();
  const next = corrected((m) => {
    m.eliminatedRings = [{ player: 2, count: 1 }];
  });
  await expect(loadOnlineReview(next)).rejects.toThrow(/move 131/i);
  expect((await loadOnlineReview(game)).moves).toHaveLength(164);
});

const panel = (room: GameState) =>
  React.createElement(GameHistoryPanel, {
    gameId: room.id,
    roomState: room,
  });
const open = async () => {
  const button = await screen.findByTestId('open-replay-button');
  await act(async () => {
    fireEvent.click(button);
  });
};

it('recovers missing moves after a rejoin and opens the full swap recording only on request', async () => {
  const read = jest.mocked(gameApi.getGameHistory);
  read
    .mockResolvedValueOnce({ ...history, totalMoves: 0, moves: [] })
    .mockRejectedValueOnce(new Error('Offline'));
  render(panel({ ...game, moveHistory: [] }));
  const reload = await screen.findByRole('button', { name: 'Reload history' });
  expect(screen.getByText(/recording has no moves/i)).toBeVisible();
  expect(screen.queryByText('Won by player 1')).toBeNull();
  expect(screen.queryByTestId('open-replay-button')).toBeNull();
  reload.focus();
  await act(async () => {
    fireEvent.click(reload);
  });
  expect(screen.getByText(/Offline/)).toBeVisible();
  const retry = screen.getByRole('button', { name: 'Retry' });
  expect(retry).toHaveFocus();
  await act(async () => {
    fireEvent.click(retry);
  });
  expect(screen.getByTestId('open-replay-button')).toHaveFocus();
  expect(read).toHaveBeenCalledTimes(3);
  expect(gameApi.getGameDetails).not.toHaveBeenCalled();
  await open();
  expect(screen.getByLabelText('Move scrubber')).toHaveAttribute('max', '164');
  expect(screen.getByText('Won by player 1')).toBeVisible();
  expect(gameApi.getGameDetails).toHaveBeenCalledTimes(1);
});

it('checks an announced score by final seat after a swap, including when the old recording omits its score', async () => {
  jest.mocked(gameApi.getGameHistory).mockResolvedValue({
    ...history,
    result: { winner: source.winner, reason: 'last_player_standing' },
  });
  const finalScore = source.finalScore;
  const read = (score: typeof finalScore) =>
    loadOnlineReview(game, undefined, 'last_player_standing', score);
  await expect(read(finalScore)).resolves.toMatchObject({ moves: expect.any(Array) });
  await expect(read({ ...finalScore, ringsEliminated: { 1: 16, 2: 6 } })).rejects.toThrow(
    /announced score/i
  );
});

it('checks the final human accounts after the swap even without a room revision', async () => {
  const renamed = {
    ...game,
    players: [...game.players].reverse().map((p) => ({ ...p, username: 'Former player' })),
  };
  expect(renamed.players.find((p) => p.playerNumber === 1)?.id).toBe(players[1].id);
  expect(sameReviewPosition(game, renamed)).toBe(true);
  await expect(loadOnlineReview(renamed)).resolves.toHaveProperty('moves.length', 164);
  const view = render(panel(renamed));
  await open();
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();

  // The same two people in their original seats would still produce the same board.
  const wrong = {
    ...renamed,
    players: renamed.players.map((p) => ({ ...p, id: players[p.playerNumber - 1].id })),
  };
  expect(sameReviewPosition(game, wrong)).toBe(false);
  await expect(loadOnlineReview(wrong)).rejects.toThrow(/recorded players/i);
  view.rerender(panel(wrong));
  expect(screen.getByText(/Replay unavailable.*recorded players/i)).toBeVisible();
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  view.rerender(panel(renamed));
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
});

function withExtraRing(seat: number) {
  return {
    ...game,
    players: [...game.players]
      .reverse()
      .map((player) =>
        player.playerNumber === seat ? { ...player, ringsInHand: player.ringsInHand + 1 } : player
      ),
  };
}

it('rechecks a corrected hand by final seat even if the room lost its move list', async () => {
  const retained = { ...game, moveHistory: [] };
  const changed = { ...withExtraRing(1), moveHistory: [] };
  expect(sameReviewPosition(retained, changed)).toBe(false);
  await expect(loadOnlineReview(changed)).rejects.toThrow(/rings in hand/i);
  await expect(loadOnlineReview(retained)).resolves.toHaveProperty('moves.length', 164);
});

it('retires a disputed final hand while viewing an earlier turn and recovers on correction', async () => {
  const view = render(panel(game));
  await open();
  fireEvent.click(screen.getByLabelText('Jump to start'));
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('0');
  view.rerender(panel(withExtraRing(2)));
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  expect(screen.getByText(/Replay unavailable.*rings in hand/i)).toBeVisible();
  view.rerender(panel(game));
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
  expect(gameApi.getGameDetails).toHaveBeenCalledTimes(1);
});

it('preserves reordered seats after a swap but refuses the same ring total credited to the wrong seat', async () => {
  const view = render(panel(game));
  await open();
  const seats = [...game.players].reverse();
  view.rerender(panel({ ...game, players: seats }));
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();

  const changed = {
    ...game,
    players: seats.map((p) => ({ ...p, eliminatedRings: p.playerNumber === 1 ? 7 : 15 })),
  };
  await expect(loadOnlineReview(changed)).rejects.toThrow(/ring credits/i);
  view.rerender(panel(changed));
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  expect(screen.getByText(/Replay unavailable.*ring credits/i)).toBeVisible();
  view.rerender(panel(game));
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
});

it('retires a saved swap when the same room is corrected to no swap', async () => {
  expect(game.moveHistory.some((move) => move.type === 'swap_sides')).toBe(true);
  const view = render(panel(game));
  await open();
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();

  const correctedRoom = { ...game, rulesOptions: { ...game.rulesOptions, swapRuleEnabled: false } };
  await act(async () => view.rerender(panel(correctedRoom)));
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  expect(screen.queryByTestId('open-replay-button')).toBeNull();
  expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();

  await act(async () => view.rerender(panel(game)));
  await open();
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
});

it('rechecks a corrected payment in the sidebar when the saved cap was omitted', async () => {
  omitRecordedCost();
  const view = render(panel(game));
  await open();
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
  const wrong = corrected((m) => {
    m.eliminatedRings = [{ player: 2, count: 1 }];
  });
  await act(async () => view.rerender(panel(wrong)));
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  await open();
  expect(screen.getByText(/move 131.*forced elimination/i)).toBeVisible();
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  await act(async () => view.rerender(panel(game)));
  await open();
  expect(screen.getByLabelText('Move scrubber')).toBeEnabled();
});

it('explains the hosted win at the last step, using the seats after the swap', async () => {
  const load = () => loadOnlineReview(game, undefined, 'last_player_standing');
  await act(async () => {
    render(React.createElement(GameReviewDialog, { load, onBack: jest.fn() }));
  });
  const step = screen.getByTestId('review-step');
  expect(step).not.toHaveTextContent(/won\./);
  fireEvent.click(screen.getByRole('button', { name: 'Jump to end' }));
  // Seat two took the last action, but seat one won after the swap.
  expect(step).toHaveTextContent(
    'Player 1 won. For 3 full rounds, only Player 1 could place, move or capture.'
  );
  fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
  expect(step).not.toHaveTextContent(/won\./);
});

it('accepts a verified cost, a legacy omission and new timestamps', async () => {
  const refreshed = corrected((m) => {
    m.timestamp = new Date(0);
    m.id = 'new';
    m.eliminatedRings = [{ count: 4, player: 2 }];
  });
  expect(sameReviewPosition(game, refreshed)).toBe(true);
  const review = await loadOnlineReview(refreshed, undefined, 'last_player_standing');
  expect(review.boardAt(164)).toEqual(game.board);
  const legacy = corrected((m) => {
    delete m.eliminatedRings;
  });
  expect((await loadOnlineReview(legacy)).moves).toHaveLength(164);
});

it.each(['draw', 'game_completed'] as const)(
  'does not accept %s just because the winning seat agrees',
  async (reason) => {
    jest.mocked(gameApi.getGameHistory).mockResolvedValue({
      ...history,
      result: { reason, winner: source.winner, finalScore: source.finalScore },
    });
    await expect(loadOnlineReview(game, undefined, reason)).rejects.toThrow(/reason disagrees/i);
  }
);

it('refuses an expired three-round review when the room requires five rounds', async () => {
  const rulesOptions = { ...source.rulesOptions, lpsRoundsRequired: 5 };
  const next = { ...game, rulesOptions, lpsRoundsRequired: 5 };
  expect(sameReviewPosition(game, next)).toBe(false);
  expect(() => reconstructStateAtMove({ ...record, rulesOptions }, record.totalMoves)).toThrow(
    /still active/i
  );
  await expect(loadOnlineReview(next, undefined, 'last_player_standing')).rejects.toThrow(/rules/i);
});
