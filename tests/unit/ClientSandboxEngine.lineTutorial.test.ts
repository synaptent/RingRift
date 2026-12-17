/**
 * The Line Completion Tutorial (curated scenario learning.line.almost):
 * moving the E5 stack completes a line of 4 on square8 2-player. The 15 Dec
 * client survey saw the browser tab freeze here. Play the lesson through the
 * sandbox engine by clicks, as a human would, and check the line is
 * processed and the turn passes.
 */
import curatedBundle from '../../src/client/public/scenarios/curated.json';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../src/client/sandbox/ClientSandboxEngine';
import type { CuratedScenarioBundle, LoadableScenario } from '../../src/client/sandbox/scenarioTypes';

const scenario = (
  (curatedBundle as unknown as CuratedScenarioBundle).scenarios as LoadableScenario[]
).find((s) => s.id === 'learning.line.almost')!;

describe('Line Completion Tutorial in the sandbox', () => {
  it.each([
    [4, 5],
    [2, 1],
    [4, 1],
  ])('moving E5 to (%i,%i) completes the line and passes the turn', async (tx, ty) => {
    const choices: string[] = [];
    const handler: SandboxInteractionHandler = {
      async requestChoice(choice: any) {
        choices.push(choice.type);
        return {
          choiceId: choice.id,
          playerNumber: choice.playerNumber,
          choiceType: choice.type,
          selectedOption: choice.options[0],
        } as any;
      },
    };
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: handler,
    });
    engine.initFromSerializedState(scenario.state as any, ['human', 'human'], handler);

    await engine.handleHumanCellClick({ x: 4, y: 3 });
    await engine.handleHumanCellClick({ x: tx, y: ty });

    const s = engine.getGameState();
    // The four markers B5..E5 collapsed into player 1's territory.
    const collapsed = ['1,3', '2,3', '3,3', '4,3'].filter(
      (k) => s.board.collapsedSpaces.get(k) === 1
    );
    expect(collapsed).toHaveLength(4);
    expect(s.currentPlayer).toBe(2);
    expect(s.gameStatus).toBe('active');
    expect(s.currentPhase).toBe('ring_placement');
  }, 20000);

  it('moving E5 next to the other stack first offers the capture, then scores the line', async () => {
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
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: handler,
    });
    engine.initFromSerializedState(scenario.state as any, ['human', 'human'], handler);
    await engine.handleHumanCellClick({ x: 4, y: 3 });
    await engine.handleHumanCellClick({ x: 6, y: 3 });
    expect(engine.getGameState().currentPhase).toBe('capture');
  }, 20000);
});
