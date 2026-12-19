/**
 * Unit tests for useBoardViewProps and useBoardOverlays.
 *
 * The accessibility context and the view-model adapter are mocked: the context
 * returns a fixed colour-vision mode and the adapter functions are jest.fn()s
 * that return sentinel objects, so the tests pin what the hook passes in and
 * what it returns. The hooks themselves are real.
 *
 * NOTE(owner): `showValidTargets` is accepted in `overlays` and merged into
 * `overlayConfig` (src/client/hooks/useBoardViewProps.ts:144) but the result
 * object built at :203-219 never reads `overlayConfig.showValidTargets`. The
 * test "result has exactly the fifteen listed keys" shows the result has no
 * such key, and "showValidTargets false changes none of the five flags" shows
 * the five overlay flags are unaffected by it.
 *
 * NOTE(owner): the default `overlays = {}` (src/client/hooks/useBoardViewProps.ts:138)
 * is a new object on every render in which `overlays` is omitted, and the
 * merge at :144 is keyed on that object. The test "omitted overlays keep the
 * same flags across re-renders" shows only that the returned flags are equal
 * across re-renders; whether the merge is recomputed was not observed.
 *
 * NOTE(owner): with two consecutive `overtaking_capture` moves by the current
 * player in `chain_capture` phase, the path contains the `from` and `to` of
 * both (see the test "two consecutive overtaking_capture moves each contribute
 * from and to"). That is what the code at
 * src/client/hooks/useBoardViewProps.ts:246-267 returns; no judgement made.
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import type { BoardState, GameState, PlayerChoice, Position } from '../../src/shared/types/game';
import {
  useBoardOverlays,
  useBoardViewProps,
  type BoardOverlayConfig,
  type UseBoardViewPropsOptions,
} from '../../src/client/hooks/useBoardViewProps';
import {
  deriveBoardDecisionHighlights,
  toBoardViewModel,
} from '../../src/client/adapters/gameViewModels';
import type { MoveAnimationData } from '../../src/client/components/BoardView';

// Read lazily by the mock below (jest allows `mock`-prefixed names); reset in beforeEach.
let mockColorVisionMode = 'protanopia';

jest.mock('../../src/client/contexts/AccessibilityContext', () => ({
  useAccessibility: () => ({ colorVisionMode: mockColorVisionMode }),
}));

jest.mock('../../src/client/adapters/gameViewModels', () => ({
  toBoardViewModel: jest.fn(),
  deriveBoardDecisionHighlights: jest.fn(),
}));

// Cast: the import is typed as the real function; the module is mocked, so it is a jest.fn() at runtime.
const toBoardViewModelMock = toBoardViewModel as jest.Mock;
// Cast: same reason as above (mocked module, jest.fn() at runtime).
const deriveHighlightsMock = deriveBoardDecisionHighlights as jest.Mock;

// Sentinel return values (distinct identities).
const VIEW_MODEL = { sentinel: 'view-model' };
const HIGHLIGHTS = { sentinel: 'highlights' };

// Sentinel inputs. The casts below stand in for full domain objects: the hook
// only passes them through, so only identity matters.
const BOARD = { sentinel: 'board' } as unknown as BoardState; // opaque pass-through object
const PENDING_CHOICE = { sentinel: 'choice' } as unknown as PlayerChoice; // opaque pass-through
const ANIMATION = { sentinel: 'animation' } as unknown as MoveAnimationData; // opaque pass-through

const P_A: Position = { x: 1, y: 2 };
const P_B: Position = { x: 3, y: 4 };
const P_C: Position = { x: 5, y: 6 };
const P_D: Position = { x: 7, y: 0 };
const P_E: Position = { x: 2, y: 7 };
const P_F: Position = { x: 6, y: 1 };

type BoardTypeName = GameState['boardType'];
type StateOverrides = {
  board?: BoardState | undefined;
  boardType?: BoardTypeName;
  currentPhase?: string;
  currentPlayer?: number;
  moveHistory?: unknown[] | undefined;
};

/**
 * Minimal state with only the five fields the hook reads. The cast is narrow
 * on purpose: the hook reads board, boardType, currentPhase, currentPlayer and
 * moveHistory (src/client/hooks/useBoardViewProps.ts:155-267) and nothing else.
 */
function makeState(overrides: StateOverrides = {}): GameState {
  return {
    board: BOARD,
    boardType: 'square8',
    currentPhase: 'movement',
    currentPlayer: 1,
    moveHistory: [],
    ...overrides,
  } as unknown as GameState; // partial state: only the fields read by the hook
}

interface FakeMove {
  player: number;
  type: string;
  from?: Position;
  to?: Position;
}

function mv(player: number, type: string, from?: Position, to?: Position): FakeMove {
  const move: FakeMove = { player, type };
  if (from) move.from = from;
  if (to) move.to = to;
  return move;
}

function chainState(history: unknown[] | undefined, extra: StateOverrides = {}): GameState {
  return makeState({
    currentPhase: 'chain_capture',
    currentPlayer: 1,
    moveHistory: history,
    ...extra,
  });
}

const VALID_TARGETS: Position[] = [P_E, P_F];
const ON_ANIMATION_COMPLETE = jest.fn();

function makeOptions(overrides: Partial<UseBoardViewPropsOptions> = {}): UseBoardViewPropsOptions {
  return {
    gameState: makeState(),
    selectedPosition: undefined,
    validTargets: VALID_TARGETS,
    pendingAnimation: null,
    onAnimationComplete: ON_ANIMATION_COMPLETE,
    pendingChoice: null,
    shakingCellKey: null,
    ...overrides,
  };
}

function renderBoardProps(initial: UseBoardViewPropsOptions) {
  return renderHook((props: UseBoardViewPropsOptions) => useBoardViewProps(props), {
    initialProps: initial,
  });
}

function pathFor(history: unknown[] | undefined, extra: StateOverrides = {}) {
  const { result } = renderBoardProps(makeOptions({ gameState: chainState(history, extra) }));
  return result.current?.chainCapturePath;
}

beforeEach(() => {
  mockColorVisionMode = 'protanopia';
  toBoardViewModelMock.mockReset();
  deriveHighlightsMock.mockReset();
  toBoardViewModelMock.mockReturnValue(VIEW_MODEL);
  deriveHighlightsMock.mockReturnValue(HIGHLIGHTS);
});

describe('useBoardViewProps: null results', () => {
  it('returns null and does not build a view model when gameState is null', () => {
    const { result } = renderBoardProps(makeOptions({ gameState: null }));
    expect(result.current).toBeNull();
    expect(toBoardViewModelMock).not.toHaveBeenCalled();
  });

  it('returns null and does not build a view model when the state has no board', () => {
    const { result } = renderBoardProps(
      makeOptions({ gameState: makeState({ board: undefined }) })
    );
    expect(result.current).toBeNull();
    expect(toBoardViewModelMock).not.toHaveBeenCalled();
  });
});

describe('useBoardViewProps: field mapping', () => {
  it('maps each field from the state and options', () => {
    const onDone = jest.fn();
    const { result } = renderBoardProps(
      makeOptions({
        gameState: makeState({ boardType: 'hex8' }),
        validTargets: VALID_TARGETS,
        shakingCellKey: '4,5',
        onAnimationComplete: onDone,
      })
    );
    const r = result.current;
    expect(r?.boardType).toBe('hex8');
    expect(r?.board).toBe(BOARD);
    expect(r?.viewModel).toBe(VIEW_MODEL);
    expect(r?.validTargets).toBe(VALID_TARGETS);
    expect(r?.shakingCellKey).toBe('4,5');
    expect(r?.onAnimationComplete).toBe(onDone);
  });

  it('passes a null shakingCellKey through as null', () => {
    const { result } = renderBoardProps(makeOptions({ shakingCellKey: null }));
    expect(result.current?.shakingCellKey).toBeNull();
  });

  it('defaults isSpectator to false', () => {
    const { result } = renderBoardProps(makeOptions());
    expect(result.current?.isSpectator).toBe(false);
  });

  it('passes isSpectator true through', () => {
    const { result } = renderBoardProps(makeOptions({ isSpectator: true }));
    expect(result.current?.isSpectator).toBe(true);
  });

  it('passes isSpectator false through', () => {
    const { result } = renderBoardProps(makeOptions({ isSpectator: false }));
    expect(result.current?.isSpectator).toBe(false);
  });

  it('turns a null pendingAnimation into undefined', () => {
    const { result } = renderBoardProps(makeOptions({ pendingAnimation: null }));
    expect(result.current?.pendingAnimation).toBeUndefined();
  });

  it('passes a pendingAnimation object through as the same object', () => {
    const { result } = renderBoardProps(makeOptions({ pendingAnimation: ANIMATION }));
    expect(result.current?.pendingAnimation).toBe(ANIMATION);
  });

  it('result has exactly the fifteen listed keys, and showValidTargets is not one of them', () => {
    const { result } = renderBoardProps(makeOptions({ overlays: { showValidTargets: false } }));
    expect(Object.keys(result.current ?? {}).sort()).toEqual(
      [
        'board',
        'boardType',
        'chainCapturePath',
        'onAnimationComplete',
        'pendingAnimation',
        'selectedPosition',
        'shakingCellKey',
        'showCoordinateLabels',
        'showLineOverlays',
        'showMovementGrid',
        'showTerritoryRegionOverlays',
        'squareRankFromBottom',
        'validTargets',
        'viewModel',
        'isSpectator',
      ].sort()
    );
  });
});

describe('useBoardViewProps: selected position', () => {
  it('uses selectedPosition when given, in the result and in the view-model call', () => {
    const { result } = renderBoardProps(makeOptions({ selectedPosition: P_A }));
    expect(result.current?.selectedPosition).toBe(P_A);
    expect(toBoardViewModelMock.mock.calls[0]?.[1].selectedPosition).toBe(P_A);
  });

  it('falls back to mustMoveFrom for both the result and the view-model call', () => {
    const { result } = renderBoardProps(makeOptions({ mustMoveFrom: P_B }));
    expect(result.current?.selectedPosition).toBe(P_B);
    expect(toBoardViewModelMock.mock.calls[0]?.[1].selectedPosition).toBe(P_B);
  });

  it('prefers selectedPosition when both are given', () => {
    const { result } = renderBoardProps(makeOptions({ selectedPosition: P_A, mustMoveFrom: P_B }));
    expect(result.current?.selectedPosition).toBe(P_A);
    expect(toBoardViewModelMock.mock.calls[0]?.[1].selectedPosition).toBe(P_A);
  });

  it('is undefined when neither is given', () => {
    const { result } = renderBoardProps(makeOptions());
    expect(result.current?.selectedPosition).toBeUndefined();
    expect(toBoardViewModelMock.mock.calls[0]?.[1].selectedPosition).toBeUndefined();
  });
});

describe('useBoardViewProps: toBoardViewModel call', () => {
  it('is called once with the board and the whole options object', () => {
    renderBoardProps(
      makeOptions({
        selectedPosition: P_A,
        pendingChoice: PENDING_CHOICE,
      })
    );
    expect(toBoardViewModelMock).toHaveBeenCalledTimes(1);
    expect(toBoardViewModelMock).toHaveBeenCalledWith(BOARD, {
      selectedPosition: P_A,
      validTargets: VALID_TARGETS,
      decisionHighlights: HIGHLIGHTS,
      colorVisionMode: 'protanopia',
    });
    const options = toBoardViewModelMock.mock.calls[0]?.[1];
    expect(options.validTargets).toBe(VALID_TARGETS);
    expect(options.decisionHighlights).toBe(HIGHLIGHTS);
    expect(Object.keys(options).sort()).toEqual([
      'colorVisionMode',
      'decisionHighlights',
      'selectedPosition',
      'validTargets',
    ]);
  });
});

describe('useBoardViewProps: decision highlights', () => {
  it('does not derive highlights when pendingChoice is null', () => {
    renderBoardProps(makeOptions({ pendingChoice: null }));
    expect(deriveHighlightsMock).not.toHaveBeenCalled();
    expect(toBoardViewModelMock.mock.calls[0]?.[1].decisionHighlights).toBeUndefined();
  });

  it('derives highlights once from the state and the choice, and passes them on', () => {
    const state = makeState();
    renderBoardProps(makeOptions({ gameState: state, pendingChoice: PENDING_CHOICE }));
    expect(deriveHighlightsMock).toHaveBeenCalledTimes(1);
    expect(deriveHighlightsMock.mock.calls[0]?.[0]).toBe(state);
    expect(deriveHighlightsMock.mock.calls[0]?.[1]).toBe(PENDING_CHOICE);
    expect(deriveHighlightsMock.mock.calls[0]).toHaveLength(2);
    expect(toBoardViewModelMock.mock.calls[0]?.[1].decisionHighlights).toBe(HIGHLIGHTS);
  });

  it('does not derive highlights when there is a choice but no state', () => {
    renderBoardProps(makeOptions({ gameState: null, pendingChoice: PENDING_CHOICE }));
    expect(deriveHighlightsMock).not.toHaveBeenCalled();
  });
});

describe('useBoardViewProps: overlay flags', () => {
  function flags(options: UseBoardViewPropsOptions) {
    const { result } = renderBoardProps(options);
    const r = result.current;
    return {
      showMovementGrid: r?.showMovementGrid,
      showCoordinateLabels: r?.showCoordinateLabels,
      squareRankFromBottom: r?.squareRankFromBottom,
      showLineOverlays: r?.showLineOverlays,
      showTerritoryRegionOverlays: r?.showTerritoryRegionOverlays,
    };
  }

  const ALL_FALSE = {
    showMovementGrid: false,
    showCoordinateLabels: false,
    squareRankFromBottom: false,
    showLineOverlays: false,
    showTerritoryRegionOverlays: false,
  };

  it('all five flags are false when overlays is absent', () => {
    expect(flags(makeOptions())).toEqual(ALL_FALSE);
  });

  it('showMovementGrid follows its own option only', () => {
    expect(flags(makeOptions({ overlays: { showMovementGrid: true } }))).toEqual({
      ...ALL_FALSE,
      showMovementGrid: true,
    });
  });

  it('showLineOverlays follows its own option only', () => {
    expect(flags(makeOptions({ overlays: { showLineOverlays: true } }))).toEqual({
      ...ALL_FALSE,
      showLineOverlays: true,
    });
  });

  it('showTerritoryOverlays (option) becomes showTerritoryRegionOverlays (result), others unchanged', () => {
    expect(flags(makeOptions({ overlays: { showTerritoryOverlays: true } }))).toEqual({
      ...ALL_FALSE,
      showTerritoryRegionOverlays: true,
    });
  });

  it('showCoordinateLabels follows its own option only on a square board', () => {
    expect(flags(makeOptions({ overlays: { showCoordinateLabels: true } }))).toEqual({
      ...ALL_FALSE,
      showCoordinateLabels: true,
    });
  });

  it('squareRankFromBottom follows its own option only on a square board', () => {
    expect(flags(makeOptions({ overlays: { squareRankFromBottom: true } }))).toEqual({
      ...ALL_FALSE,
      squareRankFromBottom: true,
    });
  });

  it('showValidTargets false changes none of the five flags', () => {
    expect(flags(makeOptions({ overlays: { showValidTargets: false } }))).toEqual(ALL_FALSE);
  });

  // BoardType has four members: 'square8' | 'square19' | 'hex8' | 'hexagonal'
  // (src/shared/types/game.ts:1). Every member is a row below.
  it.each<[BoardTypeName, boolean]>([
    ['square8', true],
    ['square19', true],
    ['hex8', false],
    ['hexagonal', false],
  ])('on %s with both options on, labels and rank-from-bottom are %s', (boardType, expected) => {
    const result = flags(
      makeOptions({
        gameState: makeState({ boardType }),
        overlays: { showCoordinateLabels: true, squareRankFromBottom: true },
      })
    );
    expect(result.showCoordinateLabels).toBe(expected);
    expect(result.squareRankFromBottom).toBe(expected);
  });

  it('labels and rank stay false on a square board when their options are off', () => {
    const result = flags(
      makeOptions({
        gameState: makeState({ boardType: 'square19' }),
        overlays: { showCoordinateLabels: false, squareRankFromBottom: false },
      })
    );
    expect(result.showCoordinateLabels).toBe(false);
    expect(result.squareRankFromBottom).toBe(false);
  });

  it('labels option alone does not turn on rank-from-bottom, and the reverse', () => {
    const labelsOnly = flags(
      makeOptions({
        gameState: makeState({ boardType: 'square8' }),
        overlays: { showCoordinateLabels: true, squareRankFromBottom: false },
      })
    );
    expect(labelsOnly.showCoordinateLabels).toBe(true);
    expect(labelsOnly.squareRankFromBottom).toBe(false);
    const rankOnly = flags(
      makeOptions({
        gameState: makeState({ boardType: 'square8' }),
        overlays: { showCoordinateLabels: false, squareRankFromBottom: true },
      })
    );
    expect(rankOnly.showCoordinateLabels).toBe(false);
    expect(rankOnly.squareRankFromBottom).toBe(true);
  });
});

describe('useBoardViewProps: chain capture path', () => {
  it.each(['movement', 'capture', 'line_processing'])(
    'is undefined in phase %s even with a capture in the history',
    (phase) => {
      const history = [mv(1, 'overtaking_capture', P_A, P_B)];
      expect(pathFor(history, { currentPhase: phase })).toBeUndefined();
    }
  );

  it('is undefined for an empty history', () => {
    expect(pathFor([])).toBeUndefined();
  });

  it('is undefined for a missing history', () => {
    expect(pathFor(undefined)).toBeUndefined();
  });

  it('is [from, to] (same objects) for one overtaking_capture by the current player', () => {
    const path = pathFor([mv(1, 'overtaking_capture', P_A, P_B)]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
    expect(path?.[0]).toBe(P_A);
    expect(path?.[1]).toBe(P_B);
  });

  it('appends the landing of each continue_capture_segment in order', () => {
    const path = pathFor([
      mv(1, 'overtaking_capture', P_A, P_B),
      mv(1, 'continue_capture_segment', P_B, P_C),
      mv(1, 'continue_capture_segment', P_C, P_D),
    ]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
      { x: 5, y: 6 },
      { x: 7, y: 0 },
    ]);
  });

  it('ignores moves before an opponent move, including an earlier chain by the same player', () => {
    const path = pathFor([
      mv(1, 'overtaking_capture', P_E, P_F),
      mv(1, 'continue_capture_segment', P_F, P_D),
      mv(2, 'move_stack', P_D, P_E),
      mv(1, 'overtaking_capture', P_A, P_B),
      mv(1, 'continue_capture_segment', P_B, P_C),
    ]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
      { x: 5, y: 6 },
    ]);
  });

  it('stops at a non-capture move by the same player; earlier moves are ignored', () => {
    const path = pathFor([
      mv(1, 'overtaking_capture', P_E, P_F),
      mv(1, 'move_stack', P_D, P_E),
      mv(1, 'overtaking_capture', P_A, P_B),
    ]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
  });

  it('is undefined when the latest move is by another player', () => {
    expect(pathFor([mv(2, 'overtaking_capture', P_A, P_B)])).toBeUndefined();
  });

  it('uses the current player from the state, not player 1, to pick the chain', () => {
    const path = pathFor([mv(2, 'overtaking_capture', P_A, P_B)], { currentPlayer: 2 });
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
  });

  it('a chain of only continue_capture_segment moves gives the two landings, no start', () => {
    const path = pathFor([
      mv(1, 'continue_capture_segment', P_A, P_B),
      mv(1, 'continue_capture_segment', P_B, P_C),
    ]);
    expect(path).toEqual([
      { x: 3, y: 4 },
      { x: 5, y: 6 },
    ]);
  });

  it('a single continue_capture_segment gives undefined (fewer than two positions)', () => {
    expect(pathFor([mv(1, 'continue_capture_segment', P_A, P_B)])).toBeUndefined();
  });

  it('an overtaking_capture without from contributes only its landing, so alone gives undefined', () => {
    expect(pathFor([mv(1, 'overtaking_capture', undefined, P_B)])).toBeUndefined();
  });

  it('an overtaking_capture without from followed by a segment gives the two landings', () => {
    const path = pathFor([
      mv(1, 'overtaking_capture', undefined, P_B),
      mv(1, 'continue_capture_segment', P_B, P_C),
    ]);
    expect(path).toEqual([
      { x: 3, y: 4 },
      { x: 5, y: 6 },
    ]);
  });

  it('an overtaking_capture without to contributes only its from, so alone gives undefined', () => {
    expect(pathFor([mv(1, 'overtaking_capture', P_A, undefined)])).toBeUndefined();
  });

  it('a segment without to adds nothing and does not end the walk', () => {
    const path = pathFor([
      mv(1, 'overtaking_capture', P_A, P_B),
      mv(1, 'continue_capture_segment', P_B, undefined),
    ]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
  });

  it('a missing (undefined) history entry is skipped without ending the walk', () => {
    const path = pathFor([mv(1, 'overtaking_capture', P_A, P_B), undefined]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
  });

  it('two consecutive overtaking_capture moves each contribute from and to', () => {
    const path = pathFor([
      mv(1, 'overtaking_capture', P_A, P_B),
      mv(1, 'overtaking_capture', P_C, P_D),
    ]);
    expect(path).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
      { x: 5, y: 6 },
      { x: 7, y: 0 },
    ]);
  });
});

describe('useBoardViewProps: memoisation', () => {
  it('re-render with identical option identities does not rebuild the view model or path', () => {
    const options = makeOptions({
      gameState: chainState([mv(1, 'overtaking_capture', P_A, P_B)]),
    });
    const { result, rerender } = renderBoardProps(options);
    const first = result.current;
    expect(toBoardViewModelMock).toHaveBeenCalledTimes(1);

    rerender({ ...options });

    expect(toBoardViewModelMock).toHaveBeenCalledTimes(1);
    expect(result.current?.viewModel).toBe(first?.viewModel);
    expect(result.current?.chainCapturePath).toBe(first?.chainCapturePath);
    expect(result.current?.chainCapturePath).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
  });

  it('a new validTargets identity alone rebuilds the view model with the new array', () => {
    const options = makeOptions();
    const { rerender } = renderBoardProps(options);
    const newTargets: Position[] = [P_E, P_F];

    rerender({ ...options, validTargets: newTargets });

    expect(toBoardViewModelMock).toHaveBeenCalledTimes(2);
    expect(toBoardViewModelMock.mock.calls[1]?.[1].validTargets).toBe(newTargets);
  });

  it('an equal-content but new overlays object does not rebuild the view model', () => {
    const options = makeOptions({ overlays: { showMovementGrid: true } });
    const { result, rerender } = renderBoardProps(options);

    rerender({ ...options, overlays: { showMovementGrid: true } });

    expect(toBoardViewModelMock).toHaveBeenCalledTimes(1);
    expect(result.current?.showMovementGrid).toBe(true);
  });

  it('omitted overlays keep the same flags across re-renders', () => {
    const options = makeOptions();
    const { result, rerender } = renderBoardProps(options);
    rerender({ ...options });
    rerender({ ...options });
    expect(result.current?.showMovementGrid).toBe(false);
    expect(result.current?.showLineOverlays).toBe(false);
    expect(result.current?.showTerritoryRegionOverlays).toBe(false);
    expect(result.current?.showCoordinateLabels).toBe(false);
    expect(result.current?.squareRankFromBottom).toBe(false);
    expect(toBoardViewModelMock).toHaveBeenCalledTimes(1);
  });

  it('a new gameState identity with the same board does not rebuild the view model', () => {
    const options = makeOptions();
    const { rerender } = renderBoardProps(options);
    rerender({ ...options, gameState: makeState() });
    expect(toBoardViewModelMock).toHaveBeenCalledTimes(1);
  });

  it('a new board rebuilds the view model with that board', () => {
    const options = makeOptions();
    const { rerender } = renderBoardProps(options);
    const otherBoard = { sentinel: 'other-board' } as unknown as BoardState; // opaque pass-through
    rerender({ ...options, gameState: makeState({ board: otherBoard }) });
    expect(toBoardViewModelMock).toHaveBeenCalledTimes(2);
    expect(toBoardViewModelMock.mock.calls[1]?.[0]).toBe(otherBoard);
  });
});

describe('useBoardViewProps: reacting to changed inputs', () => {
  it('a changed overlays object updates the returned flags', () => {
    const options = makeOptions({ overlays: { showMovementGrid: true } });
    const { result, rerender } = renderBoardProps(options);
    expect(result.current?.showMovementGrid).toBe(true);
    expect(result.current?.showLineOverlays).toBe(false);

    rerender({ ...options, overlays: { showMovementGrid: false, showLineOverlays: true } });

    expect(result.current?.showMovementGrid).toBe(false);
    expect(result.current?.showLineOverlays).toBe(true);
  });

  it('a changed colour-vision mode rebuilds the view model with the new mode', () => {
    const options = makeOptions();
    const { rerender } = renderBoardProps(options);
    expect(toBoardViewModelMock.mock.calls[0]?.[1].colorVisionMode).toBe('protanopia');

    mockColorVisionMode = 'tritanopia';
    rerender({ ...options });

    expect(toBoardViewModelMock).toHaveBeenCalledTimes(2);
    expect(toBoardViewModelMock.mock.calls[1]?.[1].colorVisionMode).toBe('tritanopia');
  });

  it('a changed coordinate-label option updates the flag on the same board type', () => {
    const options = makeOptions({ overlays: { showCoordinateLabels: false } });
    const { result, rerender } = renderBoardProps(options);
    expect(result.current?.showCoordinateLabels).toBe(false);

    rerender({ ...options, overlays: { showCoordinateLabels: true } });

    expect(result.current?.showCoordinateLabels).toBe(true);
  });

  it('a changed rank-from-bottom option updates the flag on the same board type', () => {
    const options = makeOptions({ overlays: { squareRankFromBottom: false } });
    const { result, rerender } = renderBoardProps(options);
    expect(result.current?.squareRankFromBottom).toBe(false);

    rerender({ ...options, overlays: { squareRankFromBottom: true } });

    expect(result.current?.squareRankFromBottom).toBe(true);
  });

  it('a pendingChoice that appears on the same state derives highlights and rebuilds the view model', () => {
    const options = makeOptions();
    const { rerender } = renderBoardProps(options);
    expect(deriveHighlightsMock).not.toHaveBeenCalled();

    rerender({ ...options, pendingChoice: PENDING_CHOICE });

    expect(deriveHighlightsMock).toHaveBeenCalledTimes(1);
    expect(toBoardViewModelMock).toHaveBeenCalledTimes(2);
    expect(toBoardViewModelMock.mock.calls[1]?.[1].decisionHighlights).toBe(HIGHLIGHTS);
  });

  it('a changed board type updates the coordinate-label flag', () => {
    const overlays = { showCoordinateLabels: true, squareRankFromBottom: true };
    const options = makeOptions({ gameState: makeState({ boardType: 'hex8' }), overlays });
    const { result, rerender } = renderBoardProps(options);
    expect(result.current?.showCoordinateLabels).toBe(false);
    expect(result.current?.squareRankFromBottom).toBe(false);

    rerender({ ...options, gameState: makeState({ boardType: 'square8' }) });

    expect(result.current?.showCoordinateLabels).toBe(true);
    expect(result.current?.squareRankFromBottom).toBe(true);
  });

  it('a new state object with a different currentPlayer recomputes the chain path, and back', () => {
    const history = [mv(2, 'overtaking_capture', P_E, P_F), mv(1, 'overtaking_capture', P_A, P_B)];
    const options = makeOptions({ gameState: chainState(history, { currentPlayer: 1 }) });
    const { result, rerender } = renderBoardProps(options);
    expect(result.current?.chainCapturePath).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);

    rerender({ ...options, gameState: chainState(history, { currentPlayer: 2 }) });
    expect(result.current?.chainCapturePath).toBeUndefined();

    rerender({ ...options, gameState: chainState(history, { currentPlayer: 1 }) });
    expect(result.current?.chainCapturePath).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);
  });

  it('mutating currentPlayer in place on the same state object is not seen by the chain path', () => {
    const history = [mv(2, 'overtaking_capture', P_E, P_F), mv(1, 'overtaking_capture', P_A, P_B)];
    const state = chainState(history, { currentPlayer: 1 });
    const options = makeOptions({ gameState: state });
    const { result, rerender } = renderBoardProps(options);
    const first = result.current?.chainCapturePath;
    expect(first).toEqual([
      { x: 1, y: 2 },
      { x: 3, y: 4 },
    ]);

    // Deliberate in-place mutation of the test's own object (the cast drops readonly-ness, if any).
    (state as unknown as { currentPlayer: number }).currentPlayer = 2;
    rerender({ ...options });

    expect(result.current?.chainCapturePath).toBe(first);
  });

  it('a new state outside chain_capture clears the chain path', () => {
    const options = makeOptions({
      gameState: chainState([mv(1, 'overtaking_capture', P_A, P_B)]),
    });
    const { result, rerender } = renderBoardProps(options);
    expect(result.current?.chainCapturePath).toHaveLength(2);

    rerender({ ...options, gameState: makeState() });

    expect(result.current?.chainCapturePath).toBeUndefined();
  });
});

describe('useBoardOverlays', () => {
  const DEFAULTS: BoardOverlayConfig = {
    showMovementGrid: false,
    showValidTargets: true,
    showCoordinateLabels: false,
    squareRankFromBottom: false,
    showLineOverlays: false,
    showTerritoryOverlays: false,
  };

  interface HookProps {
    d?: Partial<BoardOverlayConfig>;
  }

  function renderOverlays(props: HookProps = {}) {
    return renderHook((p: HookProps) => useBoardOverlays(p.d), { initialProps: props });
  }

  it('starts with the six defaults', () => {
    const { result } = renderOverlays();
    expect(result.current.overlays).toEqual({
      showMovementGrid: false,
      showValidTargets: true,
      showCoordinateLabels: false,
      squareRankFromBottom: false,
      showLineOverlays: false,
      showTerritoryOverlays: false,
    });
  });

  it('defaults override only the keys given', () => {
    const { result } = renderOverlays({
      d: { showValidTargets: false, showLineOverlays: true },
    });
    expect(result.current.overlays).toEqual({
      showMovementGrid: false,
      showValidTargets: false,
      showCoordinateLabels: false,
      squareRankFromBottom: false,
      showLineOverlays: true,
      showTerritoryOverlays: false,
    });
  });

  it('setShowMovementGrid changes only showMovementGrid', () => {
    const { result } = renderOverlays();
    act(() => result.current.setShowMovementGrid(true));
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showMovementGrid: true });
  });

  it('setShowValidTargets changes only showValidTargets', () => {
    const { result } = renderOverlays();
    act(() => result.current.setShowValidTargets(false));
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showValidTargets: false });
  });

  it('setShowCoordinateLabels changes only showCoordinateLabels', () => {
    const { result } = renderOverlays();
    act(() => result.current.setShowCoordinateLabels(true));
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showCoordinateLabels: true });
  });

  it('setSquareRankFromBottom changes only squareRankFromBottom', () => {
    const { result } = renderOverlays();
    act(() => result.current.setSquareRankFromBottom(true));
    expect(result.current.overlays).toEqual({ ...DEFAULTS, squareRankFromBottom: true });
  });

  it('setShowLineOverlays changes only showLineOverlays', () => {
    const { result } = renderOverlays();
    act(() => result.current.setShowLineOverlays(true));
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showLineOverlays: true });
  });

  it('setShowTerritoryOverlays changes only showTerritoryOverlays', () => {
    const { result } = renderOverlays();
    act(() => result.current.setShowTerritoryOverlays(true));
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showTerritoryOverlays: true });
  });

  it('a setter can turn a flag back off', () => {
    const { result } = renderOverlays();
    act(() => result.current.setShowMovementGrid(true));
    act(() => result.current.setShowMovementGrid(false));
    expect(result.current.overlays).toEqual(DEFAULTS);
  });

  it('setters keep their identity across re-renders', () => {
    const { result, rerender } = renderOverlays();
    const before = result.current;
    act(() => result.current.setShowLineOverlays(true));
    rerender({});
    const after = result.current;
    expect(after.setShowMovementGrid).toBe(before.setShowMovementGrid);
    expect(after.setShowValidTargets).toBe(before.setShowValidTargets);
    expect(after.setShowCoordinateLabels).toBe(before.setShowCoordinateLabels);
    expect(after.setSquareRankFromBottom).toBe(before.setSquareRankFromBottom);
    expect(after.setShowLineOverlays).toBe(before.setShowLineOverlays);
    expect(after.setShowTerritoryOverlays).toBe(before.setShowTerritoryOverlays);
  });

  // Rows: setter name, the flag it writes, the flag's default.
  const SETTER_ROWS: ReadonlyArray<
    [
      (
        | 'setShowMovementGrid'
        | 'setShowValidTargets'
        | 'setShowCoordinateLabels'
        | 'setSquareRankFromBottom'
        | 'setShowLineOverlays'
        | 'setShowTerritoryOverlays'
      ),
      keyof BoardOverlayConfig,
      boolean,
    ]
  > = [
    ['setShowMovementGrid', 'showMovementGrid', false],
    ['setShowValidTargets', 'showValidTargets', true],
    ['setShowCoordinateLabels', 'showCoordinateLabels', false],
    ['setSquareRankFromBottom', 'squareRankFromBottom', false],
    ['setShowLineOverlays', 'showLineOverlays', false],
    ['setShowTerritoryOverlays', 'showTerritoryOverlays', false],
  ];

  it.each(SETTER_ROWS)(
    '%s with the value its flag already has leaves the overlays unchanged',
    (setter, _key, current) => {
      const { result } = renderOverlays();
      act(() => result.current[setter](current));
      expect(result.current.overlays).toEqual(DEFAULTS);
    }
  );

  it.each(SETTER_ROWS)(
    '%s called twice with the value its flag already has leaves the overlays unchanged',
    (setter, _key, current) => {
      const { result } = renderOverlays();
      act(() => result.current[setter](current));
      act(() => result.current[setter](current));
      expect(result.current.overlays).toEqual(DEFAULTS);
    }
  );

  it.each(SETTER_ROWS)(
    '%s called twice with the opposite value sets it once, not toggles',
    (setter, key, current) => {
      const { result } = renderOverlays();
      act(() => result.current[setter](!current));
      act(() => result.current[setter](!current));
      expect(result.current.overlays).toEqual({ ...DEFAULTS, [key]: !current });
    }
  );

  it.each(SETTER_ROWS)(
    '%s called twice with the opposite value in one act sets it once',
    (setter, key, current) => {
      const { result } = renderOverlays();
      act(() => {
        result.current[setter](!current);
        result.current[setter](!current);
      });
      expect(result.current.overlays).toEqual({ ...DEFAULTS, [key]: !current });
    }
  );

  it('two setters called in one act both apply', () => {
    const { result } = renderOverlays();
    act(() => {
      result.current.setShowMovementGrid(true);
      result.current.setShowTerritoryOverlays(true);
    });
    expect(result.current.overlays).toEqual({
      ...DEFAULTS,
      showMovementGrid: true,
      showTerritoryOverlays: true,
    });
  });

  it('resetOverlays restores the defaults', () => {
    const { result } = renderOverlays();
    act(() => {
      result.current.setShowMovementGrid(true);
      result.current.setShowValidTargets(false);
    });
    act(() => result.current.resetOverlays());
    expect(result.current.overlays).toEqual(DEFAULTS);
  });

  it('resetOverlays restores the defaults merged with the defaults argument', () => {
    const { result } = renderOverlays({ d: { showCoordinateLabels: true } });
    act(() => {
      result.current.setShowCoordinateLabels(false);
      result.current.setShowLineOverlays(true);
    });
    act(() => result.current.resetOverlays());
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showCoordinateLabels: true });
  });

  it('changing defaults on re-render leaves the overlays alone until reset, then reset uses the latest defaults', () => {
    const { result, rerender } = renderOverlays({ d: { showMovementGrid: true } });
    act(() => result.current.setShowLineOverlays(true));
    const beforeChange = {
      ...DEFAULTS,
      showMovementGrid: true,
      showLineOverlays: true,
    };
    expect(result.current.overlays).toEqual(beforeChange);

    rerender({ d: { showCoordinateLabels: true } });
    expect(result.current.overlays).toEqual(beforeChange);

    act(() => result.current.resetOverlays());
    expect(result.current.overlays).toEqual({ ...DEFAULTS, showCoordinateLabels: true });
  });

  it('resetOverlays identity is stable when defaults is omitted', () => {
    const { result, rerender } = renderOverlays();
    const first = result.current.resetOverlays;
    rerender({});
    expect(result.current.resetOverlays).toBe(first);
  });

  it('resetOverlays identity is stable while the defaults object is the same', () => {
    const d = { showMovementGrid: true };
    const { result, rerender } = renderOverlays({ d });
    const first = result.current.resetOverlays;
    rerender({ d });
    expect(result.current.resetOverlays).toBe(first);
  });

  it('resetOverlays identity changes when the defaults object identity changes', () => {
    const { result, rerender } = renderOverlays({ d: { showMovementGrid: true } });
    const first = result.current.resetOverlays;
    rerender({ d: { showMovementGrid: true } });
    expect(result.current.resetOverlays).not.toBe(first);
  });
});
