/**
 * A sandbox clock reaching zero ends a game for two as a timeout. With three or
 * four the others play on, as online (RR-CANON-R185).
 */
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type {
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';

function createEngine(numPlayers: number): ClientSandboxEngine {
  const config: SandboxConfig = {
    boardType: 'square8',
    numPlayers,
    playerKinds: Array(numPlayers).fill('human'),
  };
  const handler: SandboxInteractionHandler = {
    async requestChoice(choice: any) {
      return {
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption: choice.options[0],
      } as any;
    },
  };
  return new ClientSandboxEngine({ config, interactionHandler: handler });
}

describe('ClientSandboxEngine.forfeitOnTime', () => {
  it('two players: the opponent wins by timeout', () => {
    const engine = createEngine(2);
    expect(engine.forfeitOnTime(1)).toBe(true);
    const state = engine.getGameState();
    expect(state.gameStatus).toBe('completed');
    expect(state.winner).toBe(2);
    expect(state.currentPhase).toBe('game_over');
    expect(engine.getVictoryResult()?.reason).toBe('timeout');
    expect(engine.getVictoryResult()?.winner).toBe(2);
    // A finished game cannot be forfeited again.
    expect(engine.forfeitOnTime(2)).toBe(false);
  });

  it('three players: the others play on', () => {
    const engine = createEngine(3);
    expect(engine.forfeitOnTime(1)).toBe(true);
    expect(engine.getGameState()).toMatchObject({ gameStatus: 'active', currentPlayer: 2 });
    expect(engine.getGameState().players[0].ringsInHand).toBe(0);
    expect(engine.getVictoryResult()).toBeNull();
  });

  it('ignores an old timer for a different player', () => {
    const engine = createEngine(2);
    expect(engine.forfeitOnTime(2)).toBe(false);
    expect(engine.getGameState().gameStatus).toBe('active');
  });

  it('ignores an unknown player', () => {
    const engine = createEngine(2);
    expect(engine.forfeitOnTime(5)).toBe(false);
    expect(engine.getGameState().gameStatus).toBe('active');
  });
});
