import { RuleEngine } from '../../src/server/game/RuleEngine';
import { BoardManager } from '../../src/server/game/BoardManager';
import { GameEngine } from '../../src/server/game/GameEngine';
import type { Player, GameState } from '../../src/shared/types/game';

it('re-enumerates recovery IDs and charges only the selected stack', async () => {
  const players = [1, 2].map(
    (n) =>
      ({
        id: 'p' + n,
        type: 'human',
        username: 'P' + n,
        playerNumber: n,
        timeRemaining: 600000,
        isReady: true,
        ringsInHand: 0,
        eliminatedRings: 0,
        territorySpaces: 0,
      }) as Player
  );
  const engine = new GameEngine(
    'recovery-payment',
    'square8',
    players,
    { initialTime: 600, increment: 0, type: 'blitz' },
    false
  );
  engine.startGame();
  const s = (engine as any).gameState as GameState;
  s.currentPhase = 'movement';
  s.players[0].ringsInHand = 0;
  for (const n of [0, 7]) {
    s.board.stacks.set([n, n].join(','), {
      position: { x: n, y: n },
      rings: [2, 1],
      controllingPlayer: 2,
      capHeight: 1,
      stackHeight: 2,
    });
  }
  for (const [x, y] of [
    [3, 2],
    [1, 3],
    [2, 3],
    [4, 3],
    [5, 3],
  ])
    s.board.markers.set([x, y].join(','), { player: 1, position: { x, y }, type: 'regular' });
  const choices = engine
    .getValidMoves(1)
    .filter(
      (m) =>
        m.type === 'recovery_slide' &&
        m.from?.x === 3 &&
        m.from.y === 2 &&
        m.to.x === 3 &&
        m.to.y === 3
    );
  expect(choices).toHaveLength(4);
  const rules = new RuleEngine(new BoardManager('square8'), 'square8');
  const reported = rules.getValidMoves(s);
  expect(reported.map((m) => m.id).sort()).toEqual(
    engine
      .getValidMoves(1)
      .map((m) => m.id)
      .sort()
  );
  for (const move of reported)
    expect({ id: move.id, valid: rules.validateMove(move, s) }).toEqual({
      id: move.id,
      valid: true,
    });
  const pick = choices.find((m) => m.extractionStacks?.[0] === '7,7')!;
  expect((await engine.makeMoveById(1, pick.id + '-wrong')).success).toBe(false);
  const applied = await engine.makeMoveById(1, pick.id);
  expect(applied.error).toBeUndefined();
  expect(applied.success).toBe(true);
  const after = engine.getGameState();
  expect(after.board.stacks.get('7,7')?.rings).toEqual([2]);
  expect(after.board.stacks.get('0,0')?.rings).toEqual([2, 1]);
  expect(after.moveHistory[0]).toMatchObject({ type: 'recovery_slide', extractionStacks: ['7,7'] });
});
