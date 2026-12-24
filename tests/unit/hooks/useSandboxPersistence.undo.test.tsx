import { act, renderHook } from '@testing-library/react';
import {
  continueRecording,
  useSandboxPersistence,
} from '../../../src/client/hooks/useSandboxPersistence';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { storeGameLocally } from '../../../src/client/services/LocalGameStorage';

const mockUpload = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ storeGame: mockUpload }),
}));
jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  storeGameLocally: jest.fn(async () => ({ success: true, id: 'copy' })),
  getPendingCount: jest.fn(async () => 0),
}));
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: {
    start: jest.fn(),
    stop: jest.fn(),
    subscribe: () => jest.fn(),
    refreshPendingCount: jest.fn(),
  },
}));
jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));

const interactionHandler = { requestChoice: jest.fn() };
function board() {
  return new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler,
  });
}

function watch(engine: ClientSandboxEngine, accountId: string | undefined) {
  return renderHook(
    (props: { engine: ClientSandboxEngine; accountId: string | undefined }) =>
      useSandboxPersistence({
        engine: props.engine,
        ...(props.accountId !== undefined && { accountId: props.accountId }),
        serverPersistenceEnabled: !!props.accountId,
        numPlayers: 2,
        playerTypes: ['human', 'human'],
      }),
    { initialProps: { engine, accountId } }
  );
}

async function takeBackMovement(engine: ClientSandboxEngine) {
  await engine.handleHumanCellClick({ x: 3, y: 4 });
  await engine.handleHumanCellClick({ x: 3, y: 2 });
  const id = engine.getGameState().id;
  const index = engine.getUndoIndex();
  expect(index).toBe(1);
  const earlier = index === null ? null : engine.getPlaybackUntil(index, id);
  if (!earlier) throw new Error('Missing position after placement');
  const next = board();
  next.resumeFrom(engine, earlier, interactionHandler);
  continueRecording(engine, next, id);
  expect(next.getGameState().moveHistory).toHaveLength(1);
  return next;
}

describe('recording a sandbox game after Undo', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockUpload.mockResolvedValue({ success: true, totalMoves: 4 });
  });

  it.each([false, true])(
    'saves the replacement move once from the original opening (remount %s)',
    async (remount) => {
      const engine = board();
      const id = engine.getGameState().id;
      const first = watch(engine, 'owner');
      const next = await takeBackMovement(engine);
      if (remount) first.unmount();
      const view = remount ? watch(next, 'owner') : first;
      view.rerender({ engine: next, accountId: 'owner' });
      await next.handleHumanCellClick({ x: 5, y: 4 });
      expect(next.forfeitOnTime(2)).toBe(true);
      await act(async () => view.rerender({ engine: next, accountId: 'owner' }));
      view.rerender({ engine: next, accountId: 'owner' });
      expect(mockUpload).toHaveBeenCalledTimes(1);
      expect(mockUpload).toHaveBeenCalledWith(
        expect.objectContaining({
          gameId: id,
          initialState: expect.objectContaining({
            id,
            moveHistory: [],
            board: expect.objectContaining({ stacks: new Map() }),
          }),
          finalState: expect.objectContaining({ id, gameStatus: 'completed', winner: 1 }),
          moves: [
            expect.objectContaining({ type: 'place_ring' }),
            expect.objectContaining({ type: 'move_stack', to: { x: 5, y: 4 } }),
            expect.objectContaining({ type: 'no_line_action' }),
            expect.objectContaining({ type: 'no_territory_action' }),
          ],
        })
      );
      expect(view.result.current.gameSaveStatus).toBe('saved');
    }
  );

  it.each([undefined, 'another'])(
    'keeps a signed-in opening in its original queue after switching to %s',
    async (accountId) => {
      const engine = board();
      const view = watch(engine, 'owner');
      const next = await takeBackMovement(engine);
      view.rerender({ engine: next, accountId });
      await next.handleHumanCellClick({ x: 5, y: 4 });
      expect(next.forfeitOnTime(2)).toBe(true);
      await act(async () => view.rerender({ engine: next, accountId }));
      expect(mockUpload).not.toHaveBeenCalled();
      expect(storeGameLocally).toHaveBeenCalledTimes(1);
      expect(jest.mocked(storeGameLocally).mock.calls[0][4]).toMatchObject({ accountId: 'owner' });
    }
  );

  it('keeps an opening attached to the same account when the active board remounts', async () => {
    const engine = board();
    const first = watch(engine, 'owner');
    await engine.handleHumanCellClick({ x: 3, y: 4 });
    first.unmount();
    const back = watch(engine, 'owner');
    expect(engine.forfeitOnTime(1)).toBe(true);
    await act(async () => back.rerender({ engine, accountId: 'owner' }));
    expect(mockUpload).toHaveBeenCalledTimes(1);
    expect(mockUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        initialState: expect.objectContaining({ moveHistory: [] }),
        moves: [expect.objectContaining({ type: 'place_ring' })],
      })
    );
  });

  it('does not promote a guest opening when Undo is followed by sign-in', async () => {
    const engine = board();
    const view = watch(engine, undefined);
    const next = await takeBackMovement(engine);
    view.rerender({ engine: next, accountId: 'owner' });
    expect(next.forfeitOnTime(1)).toBe(true);
    await act(async () => view.rerender({ engine: next, accountId: 'owner' }));
    expect(mockUpload).not.toHaveBeenCalled();
    expect(storeGameLocally).toHaveBeenCalledTimes(1);
    expect(jest.mocked(storeGameLocally).mock.calls[0][3]).toMatchObject({
      syncPolicy: 'local_only',
    });
  });

  it.each([false, true])('honors recording disabled before Undo (remount %s)', async (remount) => {
    const engine = board();
    const first = watch(engine, 'owner');
    act(() => first.result.current.setAutoSaveGames(false));
    const next = await takeBackMovement(engine);
    if (remount) first.unmount();
    const view = remount ? watch(next, 'owner') : first;
    view.rerender({ engine: next, accountId: 'owner' });
    expect(view.result.current.autoSaveGames).toBe(false);
    expect(next.forfeitOnTime(1)).toBe(true);
    await act(async () => view.rerender({ engine: next, accountId: 'owner' }));
    expect(mockUpload).not.toHaveBeenCalled();
    expect(storeGameLocally).not.toHaveBeenCalled();
  });

  it.each(['another', undefined])(
    'gives a board its first account never played on to whoever plays it (%s)',
    async (accountId) => {
      const engine = board();
      watch(engine, 'owner').unmount();
      const view = watch(engine, accountId);
      await engine.handleHumanCellClick({ x: 3, y: 4 });
      await engine.handleHumanCellClick({ x: 3, y: 2 });
      expect(engine.forfeitOnTime(2)).toBe(true);
      await act(async () => view.rerender({ engine, accountId }));
      expect(mockUpload).toHaveBeenCalledTimes(accountId ? 1 : 0);
      expect(storeGameLocally).toHaveBeenCalledTimes(accountId ? 0 : 1);
      if (!accountId) {
        expect(jest.mocked(storeGameLocally).mock.calls[0][3]).toMatchObject({
          syncPolicy: 'local_only',
        });
      }
    }
  );

  it('keeps the opening when only the computer had moved before the account changed', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['ai', 'human'] },
      interactionHandler,
    });
    const first = watch(engine, 'owner');
    while (engine.getGameState().currentPlayer === 1) await engine.maybeRunAITurn();
    expect(engine.getGameState().moveHistory.length).toBeGreaterThan(0);
    expect(engine.getUndoIndex()).toBeNull();
    first.unmount();
    const view = watch(engine, 'another');
    expect(engine.forfeitOnTime(2)).toBe(true);
    await act(async () => view.rerender({ engine, accountId: 'another' }));
    expect(storeGameLocally).not.toHaveBeenCalled();
    expect(mockUpload).toHaveBeenCalledTimes(1);
    expect(mockUpload.mock.calls[0][0].initialState.moveHistory).toEqual([]);
  });

  it('gives a game that went on after Undo its own save once the first was saved', async () => {
    const engine = board();
    const first = watch(engine, 'owner');
    await engine.handleHumanCellClick({ x: 3, y: 4 });
    await engine.handleHumanCellClick({ x: 3, y: 2 });
    expect(engine.forfeitOnTime(2)).toBe(true);
    await act(async () => first.rerender({ engine, accountId: 'owner' }));
    const index = engine.getUndoIndex();
    const earlier = index === null ? null : engine.getPlaybackUntil(index, 'second');
    if (!earlier) throw new Error('Missing earlier position');
    const next = board();
    next.resumeFrom(engine, earlier, interactionHandler);
    continueRecording(engine, next, 'second');
    first.rerender({ engine: next, accountId: 'owner' });
    await next.handleHumanCellClick({ x: 5, y: 4 });
    expect(next.forfeitOnTime(2)).toBe(true);
    await act(async () => first.rerender({ engine: next, accountId: 'owner' }));
    expect(mockUpload.mock.calls.map(([game]) => game.gameId)).toEqual([
      engine.getGameState().id,
      'second',
    ]);
  });

  describe('when the account changes on the open page', () => {
    const finish = async (engine: ClientSandboxEngine) => {
      await engine.handleHumanCellClick({ x: 3, y: 4 });
      await engine.handleHumanCellClick({ x: 3, y: 2 });
      expect(engine.forfeitOnTime(2)).toBe(true);
    };
    const savedFor = () => ({
      uploads: mockUpload.mock.calls.length,
      queued: jest
        .mocked(storeGameLocally)
        .mock.calls.map((call) => call[4]?.accountId ?? call[3].syncPolicy),
    });

    it.each([
      ['signs out', [undefined], { uploads: 0, queued: ['local_only'] }],
      ['is replaced by another account', ['another'], { uploads: 1, queued: [] }],
      ['signs out before another signs in', [undefined, 'another'], { uploads: 1, queued: [] }],
      ['is briefly missing', [undefined, 'owner'], { uploads: 1, queued: [] }],
    ])('saves an untouched board for its player when the owner %s', async (_, accounts, saved) => {
      const engine = board();
      const view = watch(engine, 'owner');
      for (const accountId of accounts) view.rerender({ engine, accountId });
      const accountId = accounts[accounts.length - 1];
      await finish(engine);
      await act(async () => view.rerender({ engine, accountId }));
      expect(savedFor()).toEqual(saved);
    });

    it('leaves a game with its player once they have moved', async () => {
      const engine = board();
      const view = watch(engine, 'owner');
      await engine.handleHumanCellClick({ x: 3, y: 4 });
      view.rerender({ engine, accountId: undefined });
      await engine.handleHumanCellClick({ x: 3, y: 2 });
      expect(engine.forfeitOnTime(2)).toBe(true);
      await act(async () => view.rerender({ engine, accountId: undefined }));
      expect(savedFor()).toEqual({ uploads: 0, queued: ['owner'] });
    });

    it('never uploads the game of a guest who played on a signed-out board', async () => {
      const engine = board();
      const view = watch(engine, 'owner');
      view.rerender({ engine, accountId: undefined });
      await finish(engine);
      await act(async () => view.rerender({ engine, accountId: 'another' }));
      expect(savedFor()).toEqual({ uploads: 0, queued: ['local_only'] });
    });

    it('keeps a game between computers with the account that started it', async () => {
      const engine = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 2, playerKinds: ['ai', 'ai'] },
        interactionHandler,
      });
      const view = watch(engine, 'owner');
      await engine.maybeRunAITurn();
      expect(engine.getGameState().moveHistory.length).toBeGreaterThan(0);
      view.rerender({ engine, accountId: undefined });
      jest
        .spyOn(engine, 'getVictoryResult')
        .mockReturnValue({ winner: 1 } as ReturnType<typeof engine.getVictoryResult>);
      await act(async () => view.rerender({ engine, accountId: undefined }));
      expect(savedFor()).toEqual({ uploads: 0, queued: ['owner'] });
    });
  });
});
