/**
 * A person at the seat chooses line rewards. An overlength line used to be
 * collapsed whole (costing a ring) without asking, because line_order
 * decisions were auto-resolved to their first option and the decision only
 * listed process_line. The rules say the overlength choice must never
 * default silently (RULES_CANONICAL_SPEC, line processing).
 */
import type {
  GameState,
  Player,
  PlayerChoice,
  PlayerChoiceResponse,
  Position,
  TimeControl,
} from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { PlayerInteractionManager } from '../../src/server/game/PlayerInteractionManager';
import { GameEngine } from '../../src/server/game/GameEngine';

const tc: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

function players(): Player[] {
  return [1, 2].map((n) => ({
    id: `p${n}`,
    username: `P${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 0,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];
}

function setStack(s: GameState, p: Position, rings: number[]) {
  let cap = 1;
  while (cap < rings.length && rings[cap] === rings[0]) cap++;
  s.board.stacks.set(positionToString(p), {
    position: p,
    rings,
    stackHeight: rings.length,
    capHeight: cap,
    controllingPlayer: rings[0],
  } as never);
}

/**
 * Player 1 has markers on (0,0)..(len-2,0) and a stack at (len-1,0); moving
 * the stack down one row leaves a marker and completes a line of `len`.
 */
async function playLine(len: number, pick: (c: PlayerChoice) => unknown, ai = false) {
  const choices: PlayerChoice[] = [];
  const im = new PlayerInteractionManager({
    requestChoice: async (c: PlayerChoice): Promise<PlayerChoiceResponse<unknown>> => {
      choices.push(c);
      return {
        choiceId: c.id,
        playerNumber: c.playerNumber,
        choiceType: c.type,
        selectedOption: pick(c),
      } as PlayerChoiceResponse<unknown>;
    },
  });
  const seats = players();
  if (ai) seats[0].type = 'ai';
  const engine = new GameEngine('line-choice', 'square8', seats, tc, false, im);
  engine.startGame();
  const s = (engine as any).gameState as GameState;
  s.board.stacks.clear();
  s.board.markers.clear();
  s.board.collapsedSpaces.clear();
  s.currentPlayer = 1;
  s.currentPhase = 'movement';
  s.moveHistory = [];
  s.history = [];
  for (let x = 0; x < len - 1; x++) {
    s.board.markers.set(`${x},0`, { position: { x, y: 0 }, player: 1, type: 'regular' } as any);
  }
  setStack(s, { x: len - 1, y: 0 }, [1]);
  setStack(s, { x: 7, y: 7 }, [1]);
  setStack(s, { x: 5, y: 5 }, [1, 1]);
  setStack(s, { x: 7, y: 3 }, [2]);
  const move = engine
    .getValidMoves(1)
    .find(
      (m) =>
        m.type === 'move_stack' &&
        m.from?.x === len - 1 &&
        m.from?.y === 0 &&
        m.to.x === len - 1 &&
        m.to.y === 1
    )!;
  const { id: _id, timestamp: _ts, moveNumber: _n, ...rest } = move as any;
  const result = await engine.makeMove(rest);
  const end = engine.getGameState();
  return {
    ok: result.success,
    choices,
    engine,
    phase: end.currentPhase,
    legal: engine.getValidMoves(1),
    collapsed: end.board.collapsedSpaces.size,
    eliminated: end.players[0].eliminatedRings,
    history: end.moveHistory.map((m) => m.type),
  };
}

describe('GameEngine asks a person about overlength lines', () => {
  beforeEach(() => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it('leaves a real AI decision for the configured service after recording the triggering action', async () => {
    const r = await playLine(
      5,
      () => {
        throw new Error('unexpected human prompt');
      },
      true
    );
    expect(r.ok).toBe(true);
    expect(r.choices).toHaveLength(0);
    expect(r.phase).toBe('line_processing');
    expect(r.history).toEqual(['move_stack']);
    expect(r.collapsed).toBe(0);
    expect(r.legal.map((m) => m.type)).toEqual(Array(3).fill('choose_line_option'));
  });

  it('offers each line payment stack to the AI on the next explicit action', async () => {
    const r = await playLine(
      5,
      () => {
        throw new Error('unexpected human prompt');
      },
      true
    );
    const {
      id: _id,
      timestamp: _ts,
      moveNumber: _n,
      ...reward
    } = r.legal.find((m) => m.collapsedMarkers?.length === 5)!;
    const result = await r.engine.makeMove(reward);
    expect(result.success).toBe(true);
    expect(r.engine.getGameState().moveHistory.map((m) => m.type)).toEqual([
      'move_stack',
      'choose_line_option',
    ]);
    const costs = r.engine.getValidMoves(1);
    expect(costs).toHaveLength(3);
    expect(
      costs.every((m) => m.type === 'eliminate_rings_from_stack' && m.eliminationContext === 'line')
    ).toBe(true);
  });

  it('offers the whole line or a free segment, and a segment keeps the rings', async () => {
    const r = await playLine(5, (c) => {
      if (c.type === 'line_reward_option') {
        // Click the first free segment, the way the board panel answers.
        return c.segments!.find((seg) => !seg.isCollapseAll)!.optionId;
      }
      return (c as any).options[0];
    });
    expect(r.ok).toBe(true);
    const reward = r.choices.find((c) => c.type === 'line_reward_option') as any;
    expect(reward).toBeDefined();
    expect(reward.options).toContain('option_1_collapse_all_and_eliminate');
    expect(reward.options).toContain('option_2_min_collapse_no_elimination');
    // Square8 2p lines are 4 long: a segment collapses 4 of the 5 markers and
    // costs no ring, so no ring_elimination prompt follows.
    expect(r.collapsed).toBe(4);
    expect(r.eliminated).toBe(0);
    expect(r.choices.some((c) => c.type === 'ring_elimination')).toBe(false);
    expect(r.history).toContain('choose_line_option');
  });

  it('collapsing the whole line still costs one ring', async () => {
    const r = await playLine(5, (c) =>
      c.type === 'line_reward_option'
        ? 'option_1_collapse_all_and_eliminate'
        : (c as any).options[0]
    );
    expect(r.ok).toBe(true);
    expect(r.collapsed).toBe(5);
    expect(r.eliminated).toBe(1);
  });

  it('an exact-length line needs no reward choice', async () => {
    const r = await playLine(4, (c) => (c as any).options[0]);
    expect(r.ok).toBe(true);
    expect(r.choices.some((c) => c.type === 'line_reward_option')).toBe(false);
    expect(r.collapsed).toBe(4);
    expect(r.eliminated).toBe(1);
  });
});

describe('GameEngine lets a person decline territory', () => {
  it('a territory prompt includes the skip option and answering it skips', async () => {
    const seen: PlayerChoice[] = [];
    const im = new PlayerInteractionManager({
      requestChoice: async (c: PlayerChoice): Promise<PlayerChoiceResponse<unknown>> => {
        seen.push(c);
        const skip = (c as any).options.find((o: any) => o.regionId === 'skip');
        return {
          choiceId: c.id,
          playerNumber: c.playerNumber,
          choiceType: c.type,
          selectedOption: skip ?? (c as any).options[0],
        } as PlayerChoiceResponse<unknown>;
      },
    });
    const engine = new GameEngine('territory-skip', 'square8', players(), tc, false, im);
    engine.startGame();
    const region = { spaces: [{ x: 0, y: 0 }], controllingPlayer: 1, isDisconnected: true };
    const claim = {
      id: 'claim-0',
      type: 'choose_territory_option',
      player: 1,
      to: { x: 0, y: 0 },
      disconnectedRegions: [region],
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    };
    const skip = { ...claim, id: 'skip-0', type: 'skip_territory_processing' };
    delete (skip as any).disconnectedRegions;
    const adapter = (engine as any).createAdapterForCurrentGame();
    const chosen = await adapter.deps.decisionHandler.requestDecision({
      type: 'region_order',
      player: 1,
      options: [claim, skip],
      context: { description: 'test' },
    });
    const prompt = seen.find((c) => c.type === 'region_order') as any;
    expect(prompt.options.map((o: any) => o.regionId)).toContain('skip');
    expect(chosen.type).toBe('skip_territory_processing');
  });
});
