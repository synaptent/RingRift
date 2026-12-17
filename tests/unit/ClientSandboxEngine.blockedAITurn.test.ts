import { getProcessableTerritoryRegions } from '../../src/shared/engine/aggregates/TerritoryAggregate';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';

describe('sandbox AI with no placement or movement (RR-CANON-R075)', () => {
  it.each([
    { blocked: false, seed: 2, territory: 'no_territory_action', payment: null },
    {
      blocked: true,
      seed: 2,
      territory: 'skip_territory_processing',
      payment: 'forced_elimination',
    },
    {
      blocked: true,
      seed: 1,
      territory: 'choose_territory_option',
      payment: 'eliminate_rings_from_stack',
    },
  ])(
    'records the whole blocked turn including $territory',
    async ({ blocked, seed, territory, payment }) => {
      const handler = { requestChoice: jest.fn() };
      const game = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'ai'] },
        interactionHandler: handler,
      });
      const start = game.getSerializedState();
      start.currentPlayer = 2;
      start.players[1].ringsInHand = 0;
      // All other P2 rings are buried or eliminated. P1 can still place.
      start.players[0].ringsInHand = 17;
      start.players[0].eliminatedRings = 14;
      start.totalRingsEliminated = 14;
      start.board.eliminatedRings = { 1: 0, 2: 14 };
      const rings = blocked ? [1, 2, 2] : [1, 2, 2, 2, 2];
      start.board.stacks['7,7'] = {
        position: { x: 7, y: 7 },
        rings,
        controllingPlayer: 1,
        stackHeight: rings.length,
        capHeight: 1,
      };
      if (blocked) {
        start.board.stacks['0,0'] = {
          position: { x: 0, y: 0 },
          rings: [2, 2],
          controllingPlayer: 2,
          stackHeight: 2,
          capHeight: 2,
        };
        start.board.collapsedSpaces = { '0,1': 0, '1,1': 0, '1,0': 0 };
      }
      // The restored game seed also controls choices resolved within a turn.
      start.rngSeed = seed;
      game.initFromSerializedState(start, ['human', 'ai'], handler, [1, 2]);
      expect(game.getGameState().rngSeed).toBe(seed);
      // The blocked corner leaves a 60-cell region and a cap outside.
      // The AI may decline that region. With no controlled stack there is
      // no eligible payment and the territory action must be a forced no-op.
      const eligible = getProcessableTerritoryRegions(game.getGameState().board, {
        player: 2,
        eliminationContext: 'territory',
      });
      expect(eligible.map((r) => r.spaces.length)).toEqual(blocked ? [60] : []);
      game.configureOpponents(true);
      for (
        let step = 0;
        step < 5 &&
        game.getGameState().currentPlayer === 2 &&
        game.getGameState().gameStatus === 'active';
        step++
      ) {
        await game.maybeRunAITurn(() => 0);
      }
      const end = game.getGameState();
      const actions = [
        'no_placement_action',
        'no_movement_action',
        'no_line_action',
        territory,
        ...(payment ? [payment] : []),
      ];
      expect(end.moveHistory.map((m) => [m.moveNumber, m.player, m.type])).toEqual(
        actions.map((type, i) => [i + 1, 2, type])
      );
      if (territory === 'choose_territory_option') {
        expect(end.currentPhase).toBe('game_over');
        expect(end.winner).toBe(2);
        expect(end.totalRingsEliminated).toBe(19);
      } else {
        expect(end.currentPlayer).toBe(1);
        expect(end.currentPhase).toBe('ring_placement');
        expect(end.totalRingsEliminated).toBe(blocked ? 16 : 14);
      }
      expect(end.board.stacks.has('0,0')).toBe(false);
      expect(handler.requestChoice).not.toHaveBeenCalled();
    }
  );

  it.each([1, 2])('records an explicit recovery decision with seed %i', async (seed) => {
    const handler = { requestChoice: jest.fn() };
    const game = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'ai'] },
      interactionHandler: handler,
    });
    const start = game.getSerializedState();
    start.currentPlayer = 2;
    start.players[1].ringsInHand = 0;
    start.players[0].ringsInHand = 17;
    start.players[0].eliminatedRings = 14;
    start.totalRingsEliminated = 14;
    start.board.eliminatedRings = { 1: 0, 2: 14 };
    start.board.stacks['7,7'] = {
      position: { x: 7, y: 7 },
      rings: [1, 2, 2, 2, 2],
      controllingPlayer: 1,
      stackHeight: 5,
      capHeight: 1,
    };
    start.board.markers['2,3'] = { position: { x: 2, y: 3 }, player: 2, type: 'regular' };
    // The restored game seed also controls choices resolved within a turn.
    start.rngSeed = seed;
    game.initFromSerializedState(start, ['human', 'ai'], handler, [1, 2]);
    expect(game.getGameState().rngSeed).toBe(seed);
    game.configureOpponents(true);
    await game.maybeRunAITurn(() => 0);
    const legal = game.getValidMoves(2);
    expect(legal.some((m) => m.type === 'recovery_slide')).toBe(true);
    expect(legal.some((m) => m.type === 'skip_recovery')).toBe(true);
    await game.maybeRunAITurn(() => (seed === 1 ? 0 : 0.5));
    const end = game.getGameState();
    const [forced, response] = end.moveHistory;
    expect(forced.type).toBe('no_placement_action');
    expect(response).toMatchObject({ moveNumber: 2, player: 2 });
    expect(response.type).toBe(seed === 1 ? 'skip_recovery' : 'recovery_slide');
    expect(
      legal.some(
        (m) => m.type === response.type && m.to.x === response.to.x && m.to.y === response.to.y
      )
    ).toBe(true);
    expect(end.moveHistory.some((m) => m.type === 'forced_elimination')).toBe(false);
    expect(end.board.markers.has('2,3')).toBe(response.type === 'skip_recovery');
    const review = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'ai'] },
      interactionHandler: handler,
      traceMode: true,
    });
    review.initFromSerializedState(start, ['human', 'ai'], handler, [1, 2]);
    for (const move of end.moveHistory) await review.applyCanonicalMoveForReplay(move);
    expect(review.getGameState().board.markers).toEqual(end.board.markers);
    expect(review.getGameState().moveHistory.map((m) => m.type)).toEqual(
      end.moveHistory.map((m) => m.type)
    );
    expect(handler.requestChoice).not.toHaveBeenCalled();
  });
});
