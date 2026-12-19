import { GameSaveError } from '../../src/server/game/GameSaveError';

// NOTE(owner): src/server/websocket/server.ts:726 and :797 each read
// `if (error instanceof GameSaveError) return;` (comment there: "The session notified the entire
// room."), and src/server/game/GameSession.ts:226 (inside failSave) and :991, :1119, :1156, :1187
// throw `new GameSaveError()`. These tests pin the properties that check relies on.

const MESSAGE =
  'The server could not confirm the save. Rejoin the game to resume from the last saved position.';

describe('GameSaveError', () => {
  it('is an instance of GameSaveError', () => {
    expect(new GameSaveError() instanceof GameSaveError).toBe(true);
  });

  it('is an instance of Error', () => {
    expect(new GameSaveError() instanceof Error).toBe(true);
  });

  it('extends Error directly, not another error class', () => {
    expect(Object.getPrototypeOf(GameSaveError.prototype)).toBe(Error.prototype);
    expect(new GameSaveError() instanceof TypeError).toBe(false);
  });

  it('has the name GameSaveError', () => {
    expect(new GameSaveError().name).toBe('GameSaveError');
  });

  it('has the exact save-failure message', () => {
    expect(new GameSaveError().message).toBe(MESSAGE);
  });

  it('turns into a string as name, colon, message', () => {
    expect(String(new GameSaveError())).toBe(`GameSaveError: ${MESSAGE}`);
  });

  it('makes two distinct objects with equal messages', () => {
    const a = new GameSaveError();
    const b = new GameSaveError();
    expect(a).not.toBe(b);
    expect(a.message).toBe(b.message);
  });

  it('is not matched by a plain Error that has the same message', () => {
    expect(new Error(MESSAGE) instanceof GameSaveError).toBe(false);
  });

  it('stays an instance of GameSaveError after being thrown and caught', () => {
    const thrown = new GameSaveError();
    let caught: unknown;
    try {
      throw thrown;
    } catch (e) {
      caught = e;
    }
    expect(caught).toBe(thrown);
    expect(caught instanceof GameSaveError).toBe(true);
  });

  it('stays an instance of GameSaveError when it is the reason of a rejected promise', async () => {
    const thrown = new GameSaveError();
    let caught: unknown;
    try {
      await Promise.reject(thrown);
    } catch (e) {
      caught = e;
    }
    expect(caught).toBe(thrown);
    expect(caught instanceof GameSaveError).toBe(true);
  });
});
