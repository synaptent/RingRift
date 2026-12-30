import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import { gameApi } from '../../../src/client/services/api';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';
import type { GameState, Move } from '../../../src/shared/types/game';
import { addMarker, addStack, createTestGameState, createTestMove } from '../../utils/fixtures';
import { SandboxBoardSection } from '../../../src/client/components/sandbox/SandboxBoardSection';
import { toBoardViewModel } from '../../../src/client/adapters/gameViewModels';
import hosted from '../../fixtures/hosted-recovery-712.json';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'p1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

// Show the scrubbed frame after the host has cleared any completed animation.
function frame(state: GameState, history = false) {
  const noop = () => {};
  return (
    <SandboxBoardSection
      boardState={state.board}
      boardViewModel={toBoardViewModel(state.board)}
      selectedPosition={undefined}
      validTargets={[]}
      isInReplayMode
      isViewingHistory={history}
      pendingAnimation={null}
      replayAnimation={null}
      replayMove={state.moveHistory.at(-1)}
      replayMoves={state.moveHistory}
      chainCapturePath={undefined}
      shakingCellKey={null}
      overlays={{ showMovementGrid: false, showLineOverlays: false, showTerritoryOverlays: false }}
      onCellClick={noop}
      onCellDoubleClick={noop}
      onCellContextMenu={noop}
      onAnimationComplete={noop}
      onReplayAnimationComplete={noop}
      onShowBoardControls={noop}
    />
  );
}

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
  const recording = await screen.findByText(game.id.slice(0, 8));
  // Flush the mocked history and details together with the 164-move render.
  await act(async () => {
    fireEvent.click(recording);
  });
  expect(screen.getByTitle(/^Move 164:/)).toBeInTheDocument();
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
  const seek = (step: number) => {
    fireEvent.click(screen.getByTitle(new RegExp('^Move ' + step + ':')));
    const state = show.mock.calls.at(-1)?.[0];
    if (!state) throw new Error('Expected the selected position');
    return state;
  };
  const pass = seek(138);
  expect(pass.board.markers.get('2,2')?.player).toBe(2);
  expect(pass.moveHistory.at(-1)?.type).toBe('no_line_action');
  const board = render(frame(pass));
  const mark = (x: number, y: number) =>
    board.container.querySelector('[data-x="' + x + '"][data-y="' + y + '"]');
  expect(mark(3, 2)).toHaveAttribute(
    'aria-label',
    expect.stringContaining('Last marker slide started here')
  );
  expect(mark(2, 2)).toHaveAttribute(
    'aria-label',
    expect.stringContaining('Last marker slide ended here')
  );
  expect(board.queryByLabelText(/Buried ring taken here/)).toBeNull();
  expect(board.queryByTestId('moving-stack')).toBeNull();
  board.rerender(frame(seek(148)));
  expect(mark(2, 3)).toHaveAttribute(
    'aria-label',
    expect.stringContaining('Last marker slide ended here')
  );
  expect(mark(2, 2)).not.toHaveAttribute(
    'aria-label',
    expect.stringContaining('Last marker slide')
  );
  for (const step of [154, 142, 136]) {
    board.rerender(frame(seek(step)));
    expect(board.queryByLabelText(/Last marker slide/)).toBeNull();
  }
  board.rerender(frame(pass, true));
  expect(board.queryByLabelText(/Last marker slide/)).toBeNull();
  board.rerender(frame(seek(17)));
  expect(mark(1, 4)).toHaveAttribute(
    'aria-label',
    expect.stringContaining('Jumped over this cell')
  );
  for (const step of [18, 19]) {
    board.rerender(frame(seek(step)));
    expect(board.getByLabelText(/Last jump crossed this cell/)).toBe(mark(1, 4));
    expect(board.queryByTestId('moving-stack')).toBeNull();
  }
  board.rerender(frame(seek(27)));
  expect(board.getByLabelText(/Last jump crossed this cell/)).toBe(mark(0, 3));
  for (const step of [22, 20, 15]) {
    board.rerender(frame(seek(step)));
    expect(board.queryByLabelText(/Last jump/)).toBeNull();
  }
  board.rerender(frame(seek(18), true));
  expect(board.queryByLabelText(/Last jump/)).toBeNull();
  board.unmount();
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

it('shows a settled Hex8 slide only while that player still has the marker', () => {
  const slide: Move = { ...strike, recoveryMode: 'fallback' };
  const pass: Move = { ...createTestMove(2), type: 'no_line_action' };
  const atPass = (player: number) => {
    const state = createTestGameState({ boardType: 'hex8', moveHistory: [slide, pass] });
    addMarker(state.board, slide.to, player);
    return frame(state);
  };
  const view = render(atPass(2));
  expect(screen.getByLabelText(/Last marker slide ended here/)).toHaveAttribute('data-x', '-4');
  expect(screen.getByLabelText(/Last marker slide started here/)).toHaveAttribute('data-x', '-3');
  view.rerender(atPass(1));
  expect(screen.queryByLabelText(/Last marker slide/)).toBeNull();
});

it('retains only the last recorded Hex8 jump through passes, even after the stack is gone', () => {
  const jump: Move = {
    ...createTestMove(1),
    type: 'overtaking_capture',
    from: { x: -3, y: 0, z: 3 },
    captureTarget: { x: -2, y: 0, z: 2 },
    to: { x: -1, y: 0, z: 1 },
  };
  const last: Move = {
    ...jump,
    type: 'continue_capture_segment',
    from: jump.to,
    captureTarget: { x: 2, y: 0, z: -2 },
    to: { x: 3, y: 0, z: -3 },
  };
  const pass: Move = { ...createTestMove(1), type: 'no_line_action' };
  const show = (...moves: Move[]) => {
    const state = createTestGameState({ boardType: 'hex8', moveHistory: [jump, ...moves, pass] });
    addStack(state.board, last.to, 1);
    return frame(state);
  };
  const view = render(show(last));
  expect(screen.getByLabelText(/Last jump crossed this cell/)).toHaveAttribute('data-x', '2');
  expect(screen.queryByLabelText(/Jumped over this cell/)).toBeNull();
  const { captureTarget: target, ...missing } = last;
  expect(target).toBeDefined();
  for (const stop of [
    missing,
    { ...last, captureTarget: jump.to },
    { ...last, captureTarget: last.to },
    { ...last, captureTarget: { x: 1, y: 0, z: 1 } },
    { ...pass, type: 'swap_sides' as const },
    { ...last, type: 'move_stack' as const },
  ]) {
    view.rerender(show(stop));
    expect(screen.queryByLabelText(/Last jump/)).toBeNull();
  }
});

it.each(['hex8', 'hexagonal'] as const)(
  'keeps a mixed axial recording through a pass on %s',
  (boardType) => {
    const jump: Move = {
      ...createTestMove(1),
      type: 'continue_capture_segment',
      from: { x: -1, y: 0 },
      captureTarget: { x: 2, y: 0 },
      to: { x: 3, y: 0, z: -3 },
    };
    const pass: Move = { ...createTestMove(2), type: 'no_line_action' };
    const show = (move: Move) =>
      frame(createTestGameState({ boardType, moveHistory: [move, pass] }));
    const view = render(show(jump));
    expect(screen.getByLabelText(/Last jump crossed this cell/)).toHaveAttribute('data-x', '2');
    for (const captureTarget of [jump.to, { x: -1, y: 0, z: 1 }, { x: 2, y: 0, z: 2 }]) {
      view.rerender(show({ ...jump, captureTarget }));
      expect(screen.queryByLabelText(/Last jump/)).toBeNull();
    }
  }
);
