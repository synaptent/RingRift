import { useState } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { SandboxBoardSection } from '../../../src/client/components/sandbox/SandboxBoardSection';
import { addStack, createTestBoard } from '../../utils/fixtures';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { toBoardViewModel } from '../../../src/client/adapters/gameViewModels';
import { positionToString, type GameState } from '../../../src/shared/types/game';

const mockDetails = jest.fn();
const mockHistory = jest.fn();
const mockGames = jest.fn();
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'p1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: {
    getUserGames: async () => ({
      games: mockGames(),
      pagination: { limit: 100, offset: 0, total: 1, hasMore: false },
    }),
    getGameDetails: () => mockDetails(),
    getGameHistory: () => mockHistory(),
  },
}));
const mockGameList = jest.fn<null, [{ onSelectGame: (id: string) => void }]>(() => null);
jest.mock('../../../src/client/components/ReplayPanel/GameList', () => ({
  GameList: (props: { onSelectGame: (id: string) => void }) => mockGameList(props),
}));

const noop = () => {};
function Viewer({ cell }: { cell: string }) {
  const [animation, animate] = useState<MoveAnimationData | null>(null);
  const [state, show] = useState<GameState | null>(null);
  const [watching, watch] = useState(false);
  return (
    <>
      <ReplayPanel
        defaultCollapsed={false}
        onStateChange={show}
        onReplayModeChange={watch}
        onAnimationChange={animate}
        onForkFromPosition={noop}
      />
      {state && watching && (
        <>
          <output data-testid="occupant">{state.board.stacks.get(cell)?.controllingPlayer}</output>
          <SandboxBoardSection
            boardState={state.board}
            boardViewModel={toBoardViewModel(state.board)}
            selectedPosition={undefined}
            validTargets={[]}
            isInReplayMode={true}
            pendingAnimation={null}
            replayAnimation={animation}
            chainCapturePath={undefined}
            shakingCellKey={null}
            overlays={{
              showMovementGrid: false,
              showLineOverlays: false,
              showTerritoryOverlays: false,
            }}
            onCellClick={noop}
            onCellContextMenu={noop}
            onCellDoubleClick={noop}
            onShowBoardControls={noop}
            onAnimationComplete={noop}
            onReplayAnimationComplete={() => animate(null)}
          />
        </>
      )}
    </>
  );
}

describe.each(['square8', 'hex8'] as const)('%s recording', (boardType) => {
  const seeks = ['complete', 'in flight', 'reduced motion', 'last step'] as const;
  it.each([...seeks, 'forward', 'autoplay', '2x', '4x'] as const)(
    'shows only the last spatial move at the displayed step (%s)',
    async (timing) => {
      const at = (x: number, y: number) =>
        boardType === 'hex8' ? { x, y, z: -x - y } : { x: x + 3, y: y + 3 };
      const center = at(0, 0);
      const finish = [{ type: 'no_line_action' }, { type: 'no_territory_action' }];
      const time = '2026-01-01T00:00:00Z';
      // P1 passes on placement, leaves the center, then P2 moves back onto its marker.
      const moves = [
        { type: 'place_ring', to: at(-2, 0), placementCount: 1 },
        { type: 'move_stack', from: at(-2, 0), to: center },
        ...finish,
        { type: 'place_ring', to: at(1, 2), placementCount: 1 },
        { type: 'move_stack', from: at(1, 2), to: at(2, 1) },
        ...finish,
        { type: 'skip_placement' },
        { type: 'move_stack', from: center, to: at(0, -2) },
        ...finish,
        { type: 'place_ring', to: at(-2, 2), placementCount: 2 },
        { type: 'move_stack', from: at(-2, 2), to: center },
        // P2 has an optional capture from the center. Record the decline,
        // followed by both forced no-ops, before the resignation.
        ...(timing === 'last step' ? [{ type: 'skip_capture' }, ...finish] : []),
      ].map((move, i) => {
        const player = i < 4 || (i >= 8 && i < 12) ? 1 : 2;
        return {
          moveType: move.type,
          playerId: 'p' + player,
          playerName: 'P' + player,
          moveNumber: i + 1,
          timestamp: time,
          moveData: { ...move, player, moveNumber: i + 1 },
        };
      });
      // Only a listed game can be opened, and only on its own board.
      const game = {
        id: 'record',
        maxPlayers: 2,
        boardType,
        status: 'completed',
        moveCount: moves.length,
      };
      mockGames.mockReturnValue([
        {
          ...game,
          playerCount: 2,
          createdAt: time,
        },
      ]);
      mockDetails.mockResolvedValue({
        ...game,
        players: [
          { id: 'p1', username: 'P1' },
          { id: 'p2', username: 'P2' },
        ],
        isRated: false,
        startedAt: time,
        endedAt: time,
      });
      mockHistory.mockResolvedValue({
        gameId: 'record',
        moves,
        totalMoves: moves.length,
        result: { reason: 'resignation', winner: 2 },
      });
      jest.useFakeTimers();
      try {
        await act(async () => {
          if (timing === 'reduced motion') {
            localStorage.setItem(
              'ringrift-accessibility-preferences',
              JSON.stringify({ reducedMotion: true })
            );
          }
          render(
            <AccessibilityProvider>
              <Viewer cell={positionToString(center)} />
            </AccessibilityProvider>
          );
        });
        await act(async () => {
          mockGameList.mock.calls[mockGameList.mock.calls.length - 1][0].onSelectGame('record');
        });
        const path = () =>
          screen
            .queryByTestId('last-move-trace')
            ?.querySelector('polyline')
            ?.getAttribute('points');
        const position = screen.getByLabelText('Playback position', { selector: 'input' });
        const seek = (step: number) =>
          fireEvent.change(position, { target: { value: String(step) } });
        const settle = () => act(() => jest.advanceTimersByTimeAsync(1800));
        if (timing === 'complete') await settle();
        if (timing === 'in flight') expect(screen.getByTestId('moving-stack')).toBeInTheDocument();
        if (timing === 'reduced motion' || timing === 'last step') {
          expect(screen.queryByTestId('moving-stack')).toBeNull();
        }
        expect(screen.getByTestId('occupant')).toHaveTextContent('2');
        const last = path();
        if (timing === '2x' || timing === '4x') {
          const interval = timing === '4x' ? 250 : 500;
          seek(1);
          fireEvent.click(screen.getByText(timing));
          fireEvent.keyDown(window, { key: ' ' });
          const advance = (ms: number) => act(() => jest.advanceTimersByTimeAsync(ms));
          await advance(interval);
          expect(position).toHaveValue('2');
          expect(screen.getByTestId('moving-stack')).toBeInTheDocument();
          const trace = path();
          expect(trace).toBeTruthy();
          // The stack must finish its own slide before the next recorded pass.
          await advance(120);
          expect(screen.getByTestId('moving-stack')).toBeInTheDocument();
          await advance(129);
          if (timing === '2x') {
            expect(screen.getByTestId('moving-stack')).toBeInTheDocument();
            await advance(250);
          }
          expect(position).toHaveValue('2');
          expect(screen.queryByTestId('moving-stack')).toBeNull();
          expect(path()).toEqual(trace);
          await advance(1);
          expect(position).toHaveValue('3');
          expect(path()).toEqual(trace);
          expect(screen.queryByTestId('moving-stack')).toBeNull();
          return;
        }
        if (timing === 'forward' || timing === 'autoplay') {
          seek(2);
          await settle();
          const first = path();
          expect(first).toBeTruthy();
          if (timing === 'autoplay') fireEvent.keyDown(window, { key: ' ' });
          for (const step of [3, 4]) {
            if (timing === 'autoplay') await act(() => jest.advanceTimersByTimeAsync(1000));
            else fireEvent.keyDown(window, { key: 'ArrowRight' });
            expect(position).toHaveValue(String(step));
            expect(path()).toEqual(first);
            expect(screen.queryByTestId('moving-stack')).toBeNull();
          }
          return;
        }
        expect(last).toBeTruthy();
        if (timing === 'last step') {
          expect(position).toHaveValue('17');
          fireEvent.keyDown(window, { key: 'Home' });
          expect(position).toHaveValue('0');
          expect(screen.queryByTestId('last-move-trace')).toBeNull();
          seek(14);
          await settle();
          expect(path()).toEqual(last);
          return;
        }
        // At 3 and 4 the center belongs to P1, who slid onto it at 2.
        // At 9 P1 skips placement after P2 moved elsewhere at 6.
        for (const [pass, slide] of [
          [3, 2],
          [4, 2],
          [9, 6],
        ]) {
          seek(pass);
          expect(screen.getByTestId('occupant')).toHaveTextContent('1');
          expect(screen.queryByTestId('moving-stack')).toBeNull();
          const previous = path();
          expect(previous).toBeTruthy();
          expect(previous).not.toEqual(last);
          seek(slide);
          await settle();
          expect(path()).toEqual(previous);
          seek(14);
          if (timing === 'complete') await settle();
          expect(path()).toEqual(last);
        }
      } finally {
        localStorage.removeItem('ringrift-accessibility-preferences');
        jest.useRealTimers();
      }
    }
  );

  it('clears the trace on a fork starting with an occupied destination', () => {
    const to = boardType === 'square8' ? { x: 3, y: 3 } : { x: 0, y: 0, z: 0 };
    const from = boardType === 'square8' ? { x: 2, y: 3 } : { x: -1, y: 0, z: 1 };
    const board = createTestBoard(boardType);
    addStack(board, to, 1);
    const start = createTestBoard(boardType);
    addStack(start, to, 2);
    const slide = { type: 'move' as const, id: 'later', from, to, playerNumber: 1, settled: true };
    const view = render(
      <BoardView boardType={boardType} traceMode="replay" board={board} pendingAnimation={slide} />
    );
    view.rerender(<BoardView boardType={boardType} traceMode="replay" board={board} />);
    expect(screen.getByTestId('last-move-trace')).toBeInTheDocument();
    view.rerender(<BoardView boardType={boardType} traceMode="replay" board={start} />);
    expect(screen.queryByTestId('last-move-trace')).toBeNull();
  });
});
