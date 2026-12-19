import { DelegatingInteractionHandler } from '../../src/server/game/DelegatingInteractionHandler';
import type { PlayerInteractionHandler } from '../../src/server/game/PlayerInteractionManager';
import type { PlayerChoice, PlayerChoiceResponse, PlayerType } from '../../src/shared/types/game';

// NOTE(owner): GameSession.ts:511-520 constructs the class with `this.wsHandler` (assigned at
// GameSession.ts:444 as a `new WebSocketInteractionHandler(...)`, declared `private wsHandler!:`
// at :193) as the human handler, `new AIInteractionHandler(...)` (:510) as the AI handler, and a
// lookup that returns `player?.type ?? 'human'`. Both handlers are non-null at that call site, so
// the human-null fallback (DelegatingInteractionHandler.ts:42-44) and the "no handlers" throw
// were not seen to be reachable from there; that is all that was read, other callers were not
// searched.

// The class reads only `choice.playerNumber`, and passes the choice object on untouched, so a
// literal with just the fields below, cast to PlayerChoice, behaves the same as a full choice.
function choiceFor(playerNumber: number): PlayerChoice {
  return { playerNumber, id: 'choice-1', type: 'line_order' } as unknown as PlayerChoice;
}

type Mocked = { requestChoice: jest.Mock };

function handlerReturning(value: unknown): Mocked & PlayerInteractionHandler {
  return {
    requestChoice: jest.fn().mockResolvedValue(value),
  } as Mocked & PlayerInteractionHandler;
}

const HUMAN_RESPONSE = { choiceId: 'choice-1', playerNumber: 1, selectedOption: 'human-pick' };
const AI_RESPONSE = { choiceId: 'choice-1', playerNumber: 2, selectedOption: 'ai-pick' };

describe('DelegatingInteractionHandler', () => {
  let human: Mocked & PlayerInteractionHandler;
  let ai: Mocked & PlayerInteractionHandler;

  beforeEach(() => {
    human = handlerReturning(HUMAN_RESPONSE);
    ai = handlerReturning(AI_RESPONSE);
  });

  describe('AI player', () => {
    it('sends the very same choice to the AI handler and returns its response object', async () => {
      const getType = jest.fn<PlayerType, [number]>().mockReturnValue('ai');
      const choice = choiceFor(2);
      const handler = new DelegatingInteractionHandler(human, ai, getType);

      const response = await handler.requestChoice(choice);

      expect(response).toBe(AI_RESPONSE);
      expect(ai.requestChoice).toHaveBeenCalledTimes(1);
      expect(ai.requestChoice.mock.calls[0][0]).toBe(choice);
      expect(ai.requestChoice.mock.calls[0]).toHaveLength(1);
    });

    it('does not call the human handler', async () => {
      const handler = new DelegatingInteractionHandler(human, ai, () => 'ai');
      await handler.requestChoice(choiceFor(2));
      expect(human.requestChoice).not.toHaveBeenCalled();
    });

    it('asks for the player type once, with the choice playerNumber', async () => {
      const getType = jest.fn<PlayerType, [number]>().mockReturnValue('ai');
      const handler = new DelegatingInteractionHandler(human, ai, getType);

      await handler.requestChoice(choiceFor(3));

      expect(getType.mock.calls).toStrictEqual([[3]]);
    });

    it('rejects with the AI-not-configured message naming player 2 when the AI handler is null', async () => {
      const handler = new DelegatingInteractionHandler(human, null, () => 'ai');

      await expect(handler.requestChoice(choiceFor(2))).rejects.toThrow(
        new Error('DelegatingInteractionHandler: AI handler not configured for AI player 2')
      );
    });

    it('reports the AI-not-configured failure as a rejected promise, not a synchronous throw', () => {
      const handler = new DelegatingInteractionHandler(human, null, () => 'ai');

      let returned: Promise<unknown> | undefined;
      expect(() => {
        returned = handler.requestChoice(choiceFor(2));
      }).not.toThrow();
      expect(returned).toBeInstanceOf(Promise);
      return expect(returned).rejects.toHaveProperty('message');
    });

    it('does not fall back to the human handler when the AI handler is null', async () => {
      const handler = new DelegatingInteractionHandler(human, null, () => 'ai');

      await expect(handler.requestChoice(choiceFor(2))).rejects.toThrow();

      expect(human.requestChoice).not.toHaveBeenCalled();
    });

    it('gives the AI-handler message, not the no-handlers one, when both handlers are null', async () => {
      const handler = new DelegatingInteractionHandler(null, null, () => 'ai');

      await expect(handler.requestChoice(choiceFor(4))).rejects.toThrow(
        new Error('DelegatingInteractionHandler: AI handler not configured for AI player 4')
      );
    });
  });

  describe('human player', () => {
    it('sends the very same choice to the human handler and returns its response object', async () => {
      const getType = jest.fn<PlayerType, [number]>().mockReturnValue('human');
      const choice = choiceFor(1);
      const handler = new DelegatingInteractionHandler(human, ai, getType);

      const response = await handler.requestChoice(choice);

      expect(response).toBe(HUMAN_RESPONSE);
      expect(human.requestChoice).toHaveBeenCalledTimes(1);
      expect(human.requestChoice.mock.calls[0][0]).toBe(choice);
      expect(getType.mock.calls).toStrictEqual([[1]]);
    });

    it('does not call the AI handler when a human handler exists', async () => {
      const handler = new DelegatingInteractionHandler(human, ai, () => 'human');
      await handler.requestChoice(choiceFor(1));
      expect(ai.requestChoice).not.toHaveBeenCalled();
    });

    it('falls back to the AI handler with the same choice when the human handler is null', async () => {
      const choice = choiceFor(1);
      const handler = new DelegatingInteractionHandler(null, ai, () => 'human');

      const response = await handler.requestChoice(choice);

      expect(response).toBe(AI_RESPONSE);
      expect(ai.requestChoice).toHaveBeenCalledTimes(1);
      expect(ai.requestChoice.mock.calls[0][0]).toBe(choice);
    });

    it('rejects with the no-handlers message when both handlers are null', async () => {
      const handler = new DelegatingInteractionHandler(null, null, () => 'human');

      await expect(handler.requestChoice(choiceFor(1))).rejects.toThrow(
        new Error('DelegatingInteractionHandler: no handlers configured for choices')
      );
    });
  });

  describe('other inputs', () => {
    it('treats a player type that is not "ai" as human, even when it is not "human" either', async () => {
      // The cast is deliberate: PlayerType only allows 'human' | 'ai', but the class compares
      // only against 'ai', so any other runtime value must take the human path.
      const handler = new DelegatingInteractionHandler(human, ai, () => 'spectator' as PlayerType);

      const response = await handler.requestChoice(choiceFor(1));

      expect(response).toBe(HUMAN_RESPONSE);
      expect(ai.requestChoice).not.toHaveBeenCalled();
    });

    it('rejects with the very error object that getPlayerType threw', async () => {
      const boom = new Error('lookup failed');
      const handler = new DelegatingInteractionHandler(human, ai, () => {
        throw boom;
      });

      let caught: unknown;
      try {
        await handler.requestChoice(choiceFor(1));
      } catch (e) {
        caught = e;
      }

      expect(caught).toBe(boom);
      expect(human.requestChoice).not.toHaveBeenCalled();
      expect(ai.requestChoice).not.toHaveBeenCalled();
    });

    it('passes through the very error object when the AI handler rejects', async () => {
      const boom = new Error('ai failed');
      ai.requestChoice.mockRejectedValue(boom);
      const handler = new DelegatingInteractionHandler(human, ai, () => 'ai');

      let caught: unknown;
      try {
        await handler.requestChoice(choiceFor(2));
      } catch (e) {
        caught = e;
      }

      expect(caught).toBe(boom);
    });

    it('passes through the very error object when the human handler rejects', async () => {
      const boom = new Error('human failed');
      human.requestChoice.mockRejectedValue(boom);
      const handler = new DelegatingInteractionHandler(human, ai, () => 'human');

      let caught: unknown;
      try {
        await handler.requestChoice(choiceFor(1));
      } catch (e) {
        caught = e;
      }

      expect(caught).toBe(boom);
      expect(ai.requestChoice).not.toHaveBeenCalled();
    });

    it('returns a non-promise value from the handler through the promise', async () => {
      // The interface promises a Promise, but a handler may return a plain value; the mock here
      // returns one synchronously (mockReturnValue, not mockResolvedValue). No cast is needed
      // because the mock is untyped.
      const plain = { choiceId: 'c', playerNumber: 2, selectedOption: 'plain' };
      ai.requestChoice.mockReturnValue(plain);
      const handler = new DelegatingInteractionHandler(human, ai, () => 'ai');

      const result: PlayerChoiceResponse<unknown> = await handler.requestChoice(choiceFor(2));

      expect(result).toBe(plain);
    });

    it('routes two consecutive choices for different players independently', async () => {
      const getType = (n: number): PlayerType => (n === 2 ? 'ai' : 'human');
      const handler = new DelegatingInteractionHandler(human, ai, getType);

      const first = await handler.requestChoice(choiceFor(2));
      const second = await handler.requestChoice(choiceFor(1));
      const third = await handler.requestChoice(choiceFor(2));

      expect([first, second, third]).toStrictEqual([AI_RESPONSE, HUMAN_RESPONSE, AI_RESPONSE]);
      expect(ai.requestChoice).toHaveBeenCalledTimes(2);
      expect(human.requestChoice).toHaveBeenCalledTimes(1);
    });
  });
});
