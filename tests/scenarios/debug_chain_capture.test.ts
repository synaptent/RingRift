/**
 * Debug test for chain capture - temporary
 */
import { GameEngine } from '../../src/server/game/GameEngine';
import {
  Position,
  Player,
  TimeControl,
  RingStack,
  GameState,
  positionToString,
} from '../../src/shared/types/game';
import { createChainCapture4Fixture } from '../fixtures/chainCaptureExtendedFixture';

describe('Debug chain capture', () => {
  beforeAll(() => {
    jest.useFakeTimers();
  });

  afterAll(() => {
    jest.useRealTimers();
  });

  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

  const basePlayers: Player[] = [
    {
      id: 'p1',
      username: 'Player1',
      type: 'human',
      playerNumber: 1,
      isReady: true,
      timeRemaining: timeControl.initialTime * 1000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'Player2',
      type: 'human',
      playerNumber: 2,
      isReady: true,
      timeRemaining: timeControl.initialTime * 1000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];

  test('4-target chain capture ends with one player-1 stack of height 5 at (3,7)', async () => {
    const fixture = createChainCapture4Fixture();
    const engine = new GameEngine('debug-test', 'square8', basePlayers, timeControl, false);

    const engineAny: any = engine;
    const boardManager = engineAny.boardManager;
    const gameState = engineAny.gameState;

    // Clear existing stacks
    gameState.board.stacks.clear();

    // Set up stacks from fixture
    for (const [, stack] of fixture.gameState.board.stacks) {
      boardManager.setStack(stack.position, stack, gameState.board);
    }

    // Force movement phase
    gameState.currentPhase = 'movement';
    gameState.currentPlayer = 1;

    console.log('Initial stacks:');
    for (const [key, stack] of gameState.board.stacks as Map<string, RingStack>) {
      console.log(`  ${key}: player=${stack.controllingPlayer}, height=${stack.stackHeight}`);
    }

    // After the initial makeMove, engineAny.gameState is a different object from the
    // `gameState` captured above (checked by identity; cause not established), so read
    // the state through the engine each time instead of reusing that reference.
    const current = (): GameState => engineAny.gameState;

    // Start the chain with the initial overtaking_capture
    const initialMove = fixture.initialMove;
    const step1 = await engine.makeMove({
      player: initialMove.player,
      type: 'overtaking_capture',
      from: initialMove.from,
      captureTarget: initialMove.captureTarget,
      to: initialMove.to,
    } as any);

    console.log('\nInitial move result:', step1.success);
    console.log('Phase after initial:', current().currentPhase);
    console.log('Stacks after initial:');
    for (const [key, stack] of current().board.stacks as Map<string, RingStack>) {
      console.log(`  ${key}: player=${stack.controllingPlayer}, height=${stack.stackHeight}`);
    }

    // Resolve chain
    let step = 0;
    let stoppedForNoChainMoves = false;
    while (current().currentPhase === 'chain_capture' && step < 10) {
      step++;
      const moves = engine
        .getValidMoves(1)
        .filter((m: any) => m.type === 'continue_capture_segment');
      console.log(`\nStep ${step}: ${moves.length} chain moves available`);

      if (moves.length === 0) {
        console.log('No chain moves, breaking');
        stoppedForNoChainMoves = true;
        break;
      }

      const next = moves[0];
      console.log(
        `  Executing: from=${positionToString(next.from!)} target=${positionToString(next.captureTarget!)} to=${positionToString(next.to!)}`
      );

      await engine.makeMove({
        player: next.player,
        type: 'continue_capture_segment',
        from: next.from,
        captureTarget: next.captureTarget,
        to: next.to,
      } as any);

      console.log(`  Phase after: ${current().currentPhase}`);
      console.log('  Stacks:');
      for (const [key, stack] of current().board.stacks as Map<string, RingStack>) {
        console.log(`    ${key}: player=${stack.controllingPlayer}, height=${stack.stackHeight}`);
      }
    }

    console.log('\n=== FINAL STATE ===');
    console.log('Final phase:', current().currentPhase);
    console.log('Final stacks:');
    for (const [key, stack] of current().board.stacks as Map<string, RingStack>) {
      console.log(`  ${key}: player=${stack.controllingPlayer}, height=${stack.stackHeight}`);
    }

    console.log('\nExpected final position:', positionToString(fixture.expectedFinalPosition));
    console.log('Expected final height:', fixture.expectedFinalHeight);

    // Outcome: the chain ended because the phase left 'chain_capture', not because
    // of the 10-step cap or the "no chain moves" break.
    expect(step1.success).toBe(true);
    expect(stoppedForNoChainMoves).toBe(false);
    expect(step).toBe(3);
    expect(current().currentPhase).toBe('ring_placement');
    expect(current().currentPlayer).toBe(2);

    // Only the capturing stack is left, at the fixture's expected position and height.
    expect(fixture.expectedFinalPosition).toEqual({ x: 3, y: 7 });
    expect(fixture.expectedFinalHeight).toBe(5);
    expect(current().board.stacks.size).toBe(1);
    const finalStack = current().board.stacks.get(positionToString(fixture.expectedFinalPosition));
    expect(finalStack?.controllingPlayer).toBe(1);
    expect(finalStack?.stackHeight).toBe(5);
    expect(finalStack?.position).toEqual({ x: 3, y: 7 });
  });
});
