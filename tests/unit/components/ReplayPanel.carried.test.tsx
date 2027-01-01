import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { gameApi } from '../../../src/client/services/api';
import { positionToString, type GameState } from '../../../src/shared/types/game';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'p1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

async function openChain(boardType: 'square8' | 'hex8', leaves?: 'top' | 'bottom', json = false) {
  const at = (x: number, y = 0) =>
    boardType === 'hex8' ? { x, y, z: -x - y } : { x: x + 3, y: y + 3 };
  const time = '2026-01-01T00:00:00Z';
  // The first jump adds a ring underneath. Coming back to the marker
  // takes a second ring but also loses the original top ring.
  const moves = [
    { type: 'place_ring', to: at(0, 2), placementCount: 2 },
    { type: 'move_stack', from: at(0, 2), to: at(0) },
    { type: 'no_line_action' },
    { type: 'no_territory_action' },
    { type: 'place_ring', to: at(-1), placementCount: 2 },
    { type: 'overtaking_capture', from: at(-1), to: at(2), captureTarget: at(0) },
    { type: 'continue_capture_segment', from: at(2), to: at(-1), captureTarget: at(0) },
  ].map((move, i) => {
    const player = i < 4 ? 1 : 2;
    const data = { ...move, moveNumber: i + 1, player, ...(i === 6 && leaves && { leaves }) };
    return {
      moveType: move.type,
      playerId: 'p' + player,
      playerName: 'P' + player,
      timestamp: time,
      moveNumber: i + 1,
      moveData: json ? (JSON.stringify(data) as unknown as Record<string, unknown>) : data,
    };
  });
  const game = {
    id: 'ring-trip',
    boardType,
    status: 'completed' as const,
    maxPlayers: 2,
    moveCount: moves.length,
    createdAt: time,
    playerCount: 2,
  };
  jest.mocked(gameApi.getUserGames).mockResolvedValueOnce({
    games: [game],
    pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
  });
  jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
    ...game,
    updatedAt: time,
    isRated: false,
    allowSpectators: true,
    players: [1, 2].map((i) => ({ id: 'p' + i, username: 'P' + i, rating: 1500 })),
  });
  jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
    gameId: game.id,
    totalMoves: moves.length,
    ...(leaves && { rulesOptions: { leaveRing: 'either' as const } }),
    moves,
    result: { reason: 'resignation', winner: 2 },
  });
  const show = jest.fn<void, [GameState | null]>();
  const animate = jest.fn<void, [MoveAnimationData | null]>();
  render(
    <ReplayPanel
      defaultCollapsed={false}
      onStateChange={show}
      onAnimationChange={animate}
      onReplayModeChange={jest.fn()}
      onForkFromPosition={jest.fn()}
    />
  );
  const recording = await screen.findByText('ring-tri');
  // Flush both mocked reads and the chain replay before checking the last move.
  await act(async () => {
    fireEvent.click(recording);
  });
  expect(screen.getByTitle(/^Move 7:/)).toBeInTheDocument();
  const select = (step: number) =>
    fireEvent.click(screen.getByTitle(new RegExp('^Move ' + step + ':')));
  const landed = (x: number) =>
    show.mock.calls.at(-1)?.[0]?.board.stacks.get(positionToString(at(x)))?.rings;
  return { at, show, animate, select, landed };
}

it.each([
  ['square8', 'top', false, [2, 1], 2],
  ['square8', 'bottom', true, [2, 2], 1],
  ['hex8', 'top', true, [2, 1], 2],
  ['hex8', 'bottom', false, [2, 2], 1],
] as const)(
  'leaves the %s %s ring at the source during a chain jump',
  async (board, leaves, json, carried, stays) => {
    const { animate, select, landed } = await openChain(board, leaves, json);
    expect(landed(2)).toEqual([stays]);
    expect(animate.mock.calls.at(-1)?.[0]?.rings).toEqual(carried);
    expect(screen.getByText('Left the ' + leaves + ' ring behind')).toBeVisible();
    select(6);
    expect(landed(2)).toEqual([2, 2, 1]);
    expect(screen.queryByText(/ring behind/)).toBeNull();
    select(7);
    select(7);
    expect(animate.mock.calls.at(-1)?.[0]?.rings).toEqual(carried);
  }
);

it.each(['square8', 'hex8'] as const)(
  'carries just the source rings on both legs and a repeated seek on %s',
  async (boardType) => {
    const { at, show, animate, select, landed } = await openChain(boardType);
    expect(landed(-1)).toEqual([2, 1, 1]);
    expect(animate).toHaveBeenLastCalledWith(
      expect.objectContaining({ type: 'chain_capture', rings: [2, 2, 1] })
    );
    select(2);
    expect(animate).toHaveBeenLastCalledWith(
      expect.objectContaining({ type: 'move', rings: [1, 1] })
    );
    select(6);
    expect(landed(2)).toEqual([2, 2, 1]);
    expect(animate).toHaveBeenLastCalledWith(
      expect.objectContaining({ type: 'capture', rings: [2, 2] })
    );
    const before = show.mock.calls.at(-1)?.[0];
    if (!before) throw new Error('Missing source board');
    show.mockClear();
    animate.mockClear();
    select(6);
    expect(show).not.toHaveBeenCalled();
    expect(animate).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'capture', rings: [2, 2] })
    );
    select(5);
    expect(animate.mock.calls.at(-1)?.[0]).toMatchObject({ type: 'place' });
    expect(animate.mock.calls.at(-1)?.[0]).not.toHaveProperty('rings');
    select(7);
    expect(animate).toHaveBeenLastCalledWith(
      expect.objectContaining({ type: 'chain_capture', rings: [2, 2, 1] })
    );

    const after = show.mock.calls.at(-1)?.[0];
    expect(after?.moveHistory.at(-1)?.captureTarget).toEqual(at(0));
    const flight = animate.mock.calls.at(-1)?.[0];
    if (!after || !flight) throw new Error('Missing landing or animation');
    const view = render(
      <BoardView boardType={boardType} board={after.board} pendingAnimation={flight} />
    );
    const from = render(<BoardView boardType={boardType} board={before.board} />);
    const stack = from.container.querySelector(
      '[data-x="' + at(2).x + '"][data-y="' + at(2).y + '"] [data-piece="stack"]'
    );
    expect(stack).toHaveAttribute('data-height', '3');
    expect(view.getByTestId('moving-stack').firstElementChild?.innerHTML).toBe(stack?.innerHTML);
  }
);
