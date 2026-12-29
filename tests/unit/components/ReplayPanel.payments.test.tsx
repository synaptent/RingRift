import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import { gameApi } from '../../../src/client/services/api';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';
import type { GameState, Move } from '../../../src/shared/types/game';
import { createTestMove } from '../../utils/fixtures';
import hosted from '../../fixtures/hosted-recovery-712.json';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'p1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

it.each(['object', 'json'])('shows payments across a swap (%s)', async (encoding) => {
  if (hosted.boardType !== 'square8') throw new Error('Expected the Square8 replay');
  const game = {
    id: hosted.id,
    boardType: 'square8' as const,
    status: 'completed' as const,
    maxPlayers: 2,
    moveCount: hosted.totalMoves,
    createdAt: hosted.startedAt,
    playerCount: 2,
  };
  const players = hosted.players.map((p) => ({
    id: 'p' + p.playerNumber,
    username: p.username,
    rating: 1500,
  }));
  jest.mocked(gameApi.getUserGames).mockResolvedValueOnce({
    games: [game],
    pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
  });
  jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
    ...game,
    updatedAt: hosted.endedAt,
    isRated: false,
    allowSpectators: true,
    players,
  });
  let swapped = false;
  jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
    gameId: game.id,
    result: {
      winner: hosted.winner,
      reason: 'last_player_standing',
      finalScore: hosted.finalScore,
    },
    rulesOptions: hosted.rulesOptions,
    rngSeed: hosted.rngSeed,
    totalMoves: hosted.totalMoves,
    moves: hosted.moves.map((moveData) => {
      const player = players[(swapped ? 3 - moveData.player : moveData.player) - 1];
      if (moveData.type === 'swap_sides') swapped = true;
      return {
        playerId: player.id,
        playerName: player.username,
        timestamp: hosted.startedAt,
        moveNumber: moveData.moveNumber,
        moveType: moveData.type,
        moveData:
          encoding === 'json'
            ? (JSON.stringify(moveData) as unknown as Record<string, unknown>)
            : moveData,
      };
    }),
  });
  const show = jest.fn<void, [GameState | null]>();
  const animate = jest.fn();
  render(
    <ReplayPanel
      onAnimationChange={animate}
      onStateChange={show}
      onReplayModeChange={jest.fn()}
      onForkFromPosition={jest.fn()}
      defaultCollapsed={false}
    />
  );
  fireEvent.click(await screen.findByText(game.id.slice(0, 8)));
  await screen.findByTitle(/^Move 164:/);
  for (const [step, description] of [
    [
      153,
      /P2 sacrificed the marker on a2 to strike the stack on a1 and gave up 1 buried ring from d8/,
    ],
    [131, /P2 was blocked and had to remove 4 rings from b7/],
    [145, /P2 slid a marker from b6 to c5 for recovery and gave up 1 buried ring from b7/],
    [137, /P2 slid a marker from d6 to c6 for recovery and gave up 1 buried ring from a1/],
  ] as const) {
    const row = screen.getByTitle(new RegExp('^Move ' + step + ':'));
    fireEvent.click(row);
    expect(row).toHaveAttribute('aria-current', 'true');
    expect(screen.getByText(description)).toBeVisible();
    const move = hosted.moves[step - 1];
    if (move.type === 'recovery_slide') {
      expect(show.mock.calls.at(-1)?.[0]?.moveHistory.at(-1)?.extractionStacks).toEqual(
        move.extractionStacks
      );
      expect(animate).toHaveBeenLastCalledWith(
        expect.objectContaining({ asMarker: true, playerNumber: 2, from: move.from, to: move.to })
      );
    }
  }
  // The pass retains the marker's path without sending it across the board again.
  fireEvent.click(screen.getByTitle(/^Move 138:/));
  expect(animate).toHaveBeenLastCalledWith(
    expect.objectContaining({ asMarker: true, settled: true, to: hosted.moves[136].to })
  );
  fireEvent.click(screen.getByTitle(/^Move 2:/));
  const slide = animate.mock.calls.at(-1)?.[0];
  expect(slide).toMatchObject({ type: 'move', playerNumber: 1 });
  expect(slide.asMarker).toBeFalsy();
  fireEvent.click(screen.getByTitle(/^Move 1:/));
  expect(screen.queryByText(/P2 slid a marker/)).not.toBeInTheDocument();
  expect(screen.getByText('f3')).toBeVisible();
});

const strike: Move = {
  ...createTestMove(2, { moveNumber: 12 }),
  type: 'recovery_slide',
  recoveryMode: 'stack_strike',
  from: { x: -3, y: 4, z: -1 },
  to: { x: -4, y: 4, z: 0 },
  extractionStacks: ['1,1,-2'],
};
const row: ReplayMoveRecord = {
  moveNumber: 12,
  turnNumber: 4,
  phase: 'movement',
  player: 2,
  moveType: strike.type,
  move: { from: strike.from, to: strike.to },
  timestamp: null,
  thinkTimeMs: 320,
  engineEval: 0.4,
  engineDepth: 6,
};

it('uses the same selected action as the Hex8 move list and keeps timing and evaluation', () => {
  const card = (recordedMove: Move) => (
    <MoveInfo
      move={row}
      moveNumber={12}
      notationOptions={{ boardType: 'hex8' }}
      recordedMove={recordedMove}
    />
  );
  const view = render(card(strike));
  expect(screen.getByText(/P2 sacrificed.*i8.*i9.*from f4/)).toBeVisible();
  expect(screen.getByText('320ms')).toBeVisible();
  expect(screen.getByText('+0.40')).toBeVisible();
  expect(screen.getByText('d6')).toBeVisible();
  view.rerender(card({ ...strike, extractionStacks: ['-2,3,-1', '1,1,-2'] }));
  expect(screen.getByText(/P2 sacrificed.*i8.*i9/)).not.toHaveTextContent(/buried|f4|h7/);
  for (const stale of [{ player: 1 }, { moveNumber: 11 }, { type: 'move_stack' as const }]) {
    view.rerender(card({ ...strike, ...stale }));
    expect(screen.queryByText(/sacrificed|from f4/)).not.toBeInTheDocument();
    expect(screen.getByText('P2: Recovery')).toBeVisible();
  }
  view.rerender(<MoveInfo move={row} moveNumber={12} recordedMove={strike} />);
  expect(screen.getByText('(-3,4,-1)')).toBeVisible();
});
