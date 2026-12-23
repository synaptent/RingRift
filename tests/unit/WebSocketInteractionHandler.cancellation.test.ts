import type { Server } from 'socket.io';
import { WebSocketInteractionHandler } from '../../src/server/game/WebSocketInteractionHandler';
import type { LineOrderChoice } from '../../src/shared/types/game';

const gameId = 'game:choice';
function choice(playerNumber = 1): LineOrderChoice {
  return {
    id: 'line:1',
    gameId,
    playerNumber,
    type: 'line_order',
    prompt: 'Pick a line',
    options: [{ lineId: 'first', markerPositions: [{ x: 1, y: 2 }], moveId: 'move-1' }],
  };
}

function deferred() {
  let release!: () => void;
  let fail!: (error: Error) => void;
  const work = new Promise<void>((resolve, reject) => {
    release = resolve;
    fail = reject;
  });
  return { work, release, fail };
}

function setup(policy: 'expire' | 'announced' = 'announced') {
  const emit = jest.fn();
  const io = { to: () => ({ emit }) } as unknown as Server;
  const handler = new WebSocketInteractionHandler(io, gameId, (p) => 'socket-' + p, 100, policy);
  const hook = deferred();
  handler.onBeforeChoice = () => hook.work;
  return { handler, emit, hook };
}

function accept(handler: WebSocketInteractionHandler, playerNumber = 1) {
  const request = choice(playerNumber);
  expect(
    handler.handleChoiceResponse(
      {
        choiceId: request.id,
        playerNumber,
        choiceType: request.type,
        selectedOption: request.options[0],
      },
      'socket-' + playerNumber
    )
  ).toBe(true);
}

describe('cancellation during the intermediate board broadcast', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it.each(['choice', 'player', 'game'] as const)(
    'releases an unresolved hook on %s cancellation without a late prompt',
    async (scope) => {
      const { handler, emit, hook } = setup();
      const rejected = jest.fn();
      const fulfilled = jest.fn();
      const request = choice();
      const result = handler.requestChoice(request).then(fulfilled, rejected);
      expect(handler.getPendingCount()).toBe(0);
      if (scope === 'choice') handler.cancelChoice(gameId, request.id, 1);
      if (scope === 'player') handler.cancelAllChoicesForPlayer(1);
      if (scope === 'game') handler.cancelAllChoices();
      await jest.advanceTimersByTimeAsync(0);
      expect(rejected).toHaveBeenCalledWith(
        new Error(
          'Choice line:1 was cancelled ' +
            (scope === 'player' ? 'due to player disconnect' : 'by server')
        )
      );
      expect(handler.getLastChoiceStatusSnapshotForTesting(request.id, 1)).toMatchObject({
        kind: 'canceled',
        reason: scope === 'player' ? 'DISCONNECT' : 'SERVER_CANCEL',
      });
      hook.release();
      await jest.advanceTimersByTimeAsync(0);
      expect(handler.getPendingCount()).toBe(0);
      expect(handler.pendingForPlayer(1)).toBeUndefined();
      expect(handler.resumeChoice(1, request.id, 'other')).toBe(false);
      expect(jest.getTimerCount()).toBe(0);
      await jest.advanceTimersByTimeAsync(150);
      await result;
      expect(emit).not.toHaveBeenCalled();
      expect(fulfilled).not.toHaveBeenCalled();
      expect(rejected).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['synchronous', 'resolved', 'queued', 'inside'] as const)(
    'does not publish a prompt after session close (%s broadcast)',
    async (phase) => {
      const { handler, emit, hook } = setup('expire');
      if (phase === 'synchronous') handler.onBeforeChoice = () => Promise.resolve();
      if (phase === 'inside') {
        handler.onBeforeChoice = () => {
          handler.cancelAllChoices();
          return Promise.resolve();
        };
      }
      const result = handler.requestChoice(choice()).catch((error: unknown) => error);
      hook.release();
      // Also cover cancellation after the hook has delivered its resolution
      // but before the request resumes to register the choice.
      if (phase === 'queued') await Promise.resolve();
      if (phase !== 'inside') handler.cancelAllChoices();
      await jest.advanceTimersByTimeAsync(0);
      expect(emit).not.toHaveBeenCalled();
      expect(jest.getTimerCount()).toBe(0);
      await expect(result).resolves.toEqual(new Error('Choice line:1 was cancelled by server'));
    }
  );

  it('does not cancel another player, game or choice', async () => {
    const { handler, emit, hook } = setup();
    const first = handler.requestChoice(choice()).catch((error: unknown) => error);
    const other = handler.requestChoice(choice(2));
    handler.cancelChoice('other', choice().id, 2);
    handler.cancelChoice(gameId, 'other', 2);
    handler.cancelAllChoicesForPlayer(1);
    hook.release();
    await jest.advanceTimersByTimeAsync(0);
    expect(emit).toHaveBeenCalledTimes(1);
    expect(emit).toHaveBeenCalledWith(
      'player_choice_required',
      expect.objectContaining({ playerNumber: 2 })
    );
    accept(handler, 2);
    await expect(other).resolves.toMatchObject({ playerNumber: 2 });
    await expect(first).resolves.toEqual(
      new Error('Choice line:1 was cancelled due to player disconnect')
    );
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps a same-ID replacement when the canceled broadcast fails late', async () => {
    const { handler, emit, hook } = setup();
    const old = handler.requestChoice(choice()).catch((error: unknown) => error);
    handler.cancelAllChoices();
    const next = deferred();
    handler.onBeforeChoice = () => next.work;
    const current = handler.requestChoice(choice());
    const failed = jest.fn();
    void current.catch(failed);
    hook.fail(new Error('late broadcast failure'));
    await jest.advanceTimersByTimeAsync(0);
    await expect(old).resolves.toEqual(new Error('Choice line:1 was cancelled by server'));
    expect(failed).not.toHaveBeenCalled();
    expect(emit).not.toHaveBeenCalled();
    const duplicate = handler.requestChoice(choice()).catch((error: unknown) => error);
    next.release();
    await jest.advanceTimersByTimeAsync(0);
    expect(emit).toHaveBeenCalledTimes(1);
    accept(handler);
    await expect(current).resolves.toMatchObject({ playerNumber: 1 });
    await expect(duplicate).resolves.toMatchObject({
      message: expect.stringContaining('already pending'),
    });
    expect(jest.getTimerCount()).toBe(0);
  });

  it('propagates a broadcast failure and allows a retry', async () => {
    const { handler, emit, hook } = setup();
    const error = new Error('cannot broadcast');
    const result = handler.requestChoice(choice());
    hook.fail(error);
    await expect(result).rejects.toBe(error);
    expect(emit).not.toHaveBeenCalled();
    handler.onBeforeChoice = () => Promise.resolve();
    const retry = handler.requestChoice(choice());
    await jest.advanceTimersByTimeAsync(0);
    accept(handler);
    await expect(retry).resolves.toMatchObject({ playerNumber: 1 });
    expect(jest.getTimerCount()).toBe(0);
  });
});
