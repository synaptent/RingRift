import { PlayerChoice, PlayerChoiceResponse, Position } from '../../src/shared/types/game';
import {
  PlayerInteractionHandler,
  PlayerInteractionManager,
} from '../../src/server/game/PlayerInteractionManager';

describe('PlayerInteractionManager choice response validation', () => {
  const samplePositions: Position[] = [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ];

  const lineOrderChoice: PlayerChoice = {
    id: 'choice-current',
    gameId: 'game-1',
    playerNumber: 1,
    prompt: 'Select line order',
    type: 'line_order',
    options: [
      { lineId: '0', markerPositions: samplePositions },
      { lineId: '1', markerPositions: samplePositions },
    ],
  };

  it('rejects a stale response whose choiceId does not match the pending choice', async () => {
    const handler: PlayerInteractionHandler = {
      requestChoice: async () => ({
        choiceId: 'choice-stale',
        playerNumber: 1,
        choiceType: 'line_order',
        selectedOption: lineOrderChoice.options[0],
      }),
    };

    const manager = new PlayerInteractionManager(handler);

    await expect(manager.requestChoice(lineOrderChoice)).rejects.toThrow(
      /response\.choiceId .* does not match choice\.id/
    );
  });

  it('rejects a response whose explicit choiceType disagrees with choice.type', async () => {
    const handler: PlayerInteractionHandler = {
      requestChoice: async (incoming) => ({
        choiceId: incoming.id,
        playerNumber: incoming.playerNumber,
        choiceType: 'capture_direction',
        selectedOption: lineOrderChoice.options[0],
      }),
    };

    const manager = new PlayerInteractionManager(handler);

    await expect(manager.requestChoice(lineOrderChoice)).rejects.toThrow(
      /response\.choiceType .* does not match choice\.type/
    );
  });

  it('rejects a null or non-object response with a clear diagnostic error', async () => {
    const handler: PlayerInteractionHandler = {
      requestChoice: async () => null as unknown as PlayerChoiceResponse<unknown>,
    };

    const manager = new PlayerInteractionManager(handler);

    await expect(manager.requestChoice(lineOrderChoice)).rejects.toThrow(
      /PlayerInteractionManager: invalid response/
    );
  });

  it('still accepts a valid response that omits choiceType and populates choiceType', async () => {
    const handler: PlayerInteractionHandler = {
      requestChoice: async (incoming) => ({
        choiceId: incoming.id,
        playerNumber: incoming.playerNumber,
        selectedOption: lineOrderChoice.options[1],
      }),
    };

    const manager = new PlayerInteractionManager(handler);
    const response = await manager.requestChoice(lineOrderChoice);

    expect(response.choiceId).toBe('choice-current');
    expect(response.choiceType).toBe('line_order');
    expect(response.selectedOption.lineId).toBe('1');
  });
});
