import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MoveAnimationData } from '../../../src/client/components/BoardView';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import type { GameState, MoveType } from '../../../src/shared/types/game';

const mockHistory = jest.fn();
const mockDetails = jest.fn();
const mockAdapt = jest.fn();
const mockReconstruct = jest.fn();

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'viewer' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: {
    getUserGames: async () => ({
      games: [
        {
          id: 'recorded',
          boardType: 'square8',
          status: 'completed',
          playerCount: 2,
          maxPlayers: 2,
          moveCount: 0,
          createdAt: '2026-01-01T00:00:00Z',
        },
      ],
      pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
    }),
    getGameHistory: () => mockHistory(),
    getGameDetails: () => mockDetails(),
  },
}));
jest.mock('../../../src/client/services/ReplayService', () => ({
  adaptHistoryToGameRecord: () => mockAdapt(),
}));
jest.mock('../../../src/shared/engine/replayHelpers', () => ({
  reconstructStateAtMove: (_record: unknown, index: number) => mockReconstruct(index),
  reconstructStateAtMoveWithOptions: (_record: unknown, index: number) => mockReconstruct(index),
}));

interface RecordedMove {
  type: MoveType;
  to?: { x: number; y: number };
}

const placements = (count: number): RecordedMove[] =>
  Array.from({ length: count }, (_, x) => ({ type: 'place_ring', to: { x, y: 0 } }));

describe('ReplayPanel playback of a longer recording', () => {
  const show = jest.fn<void, [GameState | null]>();
  const animate = jest.fn<void, [MoveAnimationData | null]>();

  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
    mockReconstruct.mockImplementation((index: number) => ({ gameStatus: 'active', index }));
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  async function openAtStart(recorded: RecordedMove[]) {
    const moves = recorded.map((move, i) => ({
      ...move,
      id: `m${i + 1}`,
      player: (i % 2) + 1,
      moveNumber: i + 1,
      timestamp: new Date('2026-01-01T00:00:00Z'),
      thinkTime: 0,
    }));
    mockHistory.mockResolvedValue({ gameId: 'recorded', moves: [], totalMoves: 0 });
    mockDetails.mockResolvedValue({
      id: 'recorded',
      boardType: 'square8',
      status: 'completed',
      maxPlayers: 2,
      moveCount: 0,
      players: [],
    });
    mockAdapt.mockReturnValue({
      record: { boardType: 'square8', numPlayers: 2, players: [], moves },
      movesForDisplay: moves,
    });
    const page = render(
      <ReplayPanel
        defaultCollapsed={false}
        onStateChange={show}
        onReplayModeChange={jest.fn()}
        onForkFromPosition={jest.fn()}
        onAnimationChange={animate}
      />
    );
    await act(async () => {});
    await act(async () => {
      fireEvent.click(screen.getByText('recorded'));
    });
    fireEvent.keyDown(window, { key: 'Home' });
    expect(position()).toHaveValue('0');
    mockReconstruct.mockClear();
    return page;
  }

  const position = () => screen.getByRole('slider', { name: 'Playback position' });
  const advance = (ms: number) => act(() => jest.advanceTimersByTime(ms));
  const visited = () => mockReconstruct.mock.calls.map(([index]) => index);

  it('shows every move once in order, then stops without reading the game again', async () => {
    await openAtStart(placements(6));
    fireEvent.click(screen.getByLabelText('Play'));
    for (let move = 1; move <= 6; move++) {
      advance(999);
      expect(position()).toHaveValue(String(move - 1));
      advance(1);
      expect(position()).toHaveValue(String(move));
      expect(show).toHaveBeenLastCalledWith(expect.objectContaining({ index: move }));
    }
    expect(screen.getByLabelText('Play')).toBeEnabled();
    advance(5000);
    expect(visited()).toEqual([1, 2, 3, 4, 5, 6]);
    expect(mockHistory).toHaveBeenCalledTimes(1);
    expect(mockDetails).toHaveBeenCalledTimes(1);
  });

  it('waits a full step after a pause without repeating or skipping a move', async () => {
    await openAtStart(placements(6));
    fireEvent.click(screen.getByLabelText('Play'));
    advance(1000);
    advance(1000);
    advance(600);
    fireEvent.click(screen.getByLabelText('Pause'));
    advance(5000);
    expect(position()).toHaveValue('2');

    fireEvent.click(screen.getByLabelText('Play'));
    advance(999);
    expect(position()).toHaveValue('2');
    advance(1);
    advance(1000);
    expect(visited()).toEqual([1, 2, 3, 4]);
  });

  it('replaces the running step when the speed changes', async () => {
    await openAtStart(placements(6));
    fireEvent.click(screen.getByText('0.5x'));
    fireEvent.click(screen.getByLabelText('Play'));
    advance(1999);
    expect(position()).toHaveValue('0');
    advance(1);
    expect(position()).toHaveValue('1');

    advance(1700);
    fireEvent.click(screen.getByText('2x'));
    // The step started at 0.5x would have been due after another 300 ms.
    advance(499);
    expect(position()).toHaveValue('1');
    advance(1);
    expect(position()).toHaveValue('2');
    advance(500);
    expect(visited()).toEqual([1, 2, 3]);
  });

  it('cancels the next step when the panel closes for good', async () => {
    const page = await openAtStart(placements(6));
    fireEvent.click(screen.getByLabelText('Play'));
    advance(1000);
    expect(visited()).toEqual([1]);
    show.mockClear();
    animate.mockClear();
    page.unmount();
    advance(5000);
    expect(visited()).toEqual([1]);
    expect(show).not.toHaveBeenCalled();
    expect(animate).not.toHaveBeenCalled();
  });

  it.each(['Exit Replay', 'Escape'])(
    'stops when the player leaves with %s and opens the next game paused',
    async (exit) => {
      await openAtStart(placements(6));
      fireEvent.click(screen.getByText('4x'));
      fireEvent.click(screen.getByLabelText('Play'));
      advance(250);
      expect(visited()).toEqual([1]);
      if (exit === 'Escape') fireEvent.keyDown(window, { key: exit });
      else fireEvent.click(screen.getByText(exit));
      expect(show).toHaveBeenLastCalledWith(null);
      show.mockClear();
      advance(5000);
      expect(visited()).toEqual([1]);
      expect(show).not.toHaveBeenCalled();

      await act(async () => {
        fireEvent.click(screen.getByText('recorded'));
      });
      expect(position()).toHaveValue('6');
      expect(screen.getByLabelText('Play')).toBeEnabled();
      fireEvent.keyDown(window, { key: 'Home' });
      advance(5000);
      expect(position()).toHaveValue('0');
      fireEvent.click(screen.getByLabelText('Play'));
      advance(999);
      expect(position()).toHaveValue('0');
      advance(1);
      expect(position()).toHaveValue('1');
    }
  );

  it.each(['input', 'textarea'] as const)('leaves keys typed in a text %s alone', async (Field) => {
    await openAtStart(placements(3));
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    mockReconstruct.mockClear();
    render(<Field aria-label="Note" />);
    const note = screen.getByRole('textbox', { name: 'Note' });
    note.focus();
    for (const key of ['ArrowLeft', 'ArrowRight', 'Home', 'End', ' ', 'Escape']) {
      expect(fireEvent.keyDown(note, { key })).toBe(true);
    }
    expect(mockReconstruct).not.toHaveBeenCalled();
    expect(position()).toHaveValue('1');
    expect(screen.getByLabelText('Play')).toBeEnabled();
  });

  it.each([
    'no_placement_action',
    'skip_placement',
    'no_movement_action',
    'skip_capture',
    'skip_recovery',
    'no_line_action',
    'no_territory_action',
    'skip_territory_processing',
    'swap_sides',
    'resign',
    'timeout',
  ] as const)('never animates the placeholder square of %s', async (type) => {
    const placeholder = { x: 0, y: 0 };
    const target = { x: 3, y: 4 };
    await openAtStart([
      { type, to: placeholder },
      { type: 'place_ring', to: target },
      { type, to: placeholder },
    ]);
    const step = () => {
      fireEvent.keyDown(window, { key: 'ArrowRight' });
      return animate.mock.calls.at(-1)?.[0];
    };
    expect(step()).toBeNull();
    const placed = step();
    expect(placed).toMatchObject({ type: 'place', to: target, playerNumber: 2 });
    expect(placed).not.toHaveProperty('settled');
    expect(step()).toMatchObject({ type: 'place', to: target, playerNumber: 2, settled: true });
  });
});
