import { createHash } from 'node:crypto';
import axios, { type AxiosInstance } from 'axios';
import { AIServiceClient } from '../../../src/server/services/AIServiceClient';
import { PythonRulesClient } from '../../../src/server/services/PythonRulesClient';
import {
  deserializeGameState,
  serializeGameState,
  type SerializedGameState,
} from '../../../src/shared/engine/contracts/serialization';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import position from '../../fixtures/hex8-mixed-110.json';

const target = '-4,4,0';

afterEach(() => {
  jest.restoreAllMocks();
});

it.each(['hosted', 'sandbox'])(
  'sends the exact mixed stacks once at move 110 (%s)',
  async (route) => {
    const original = deserializeGameState(position as SerializedGameState);
    const state =
      route === 'hosted'
        ? original
        : deserializeGameState(JSON.parse(JSON.stringify(serializeGameState(original))));
    const before = serializeGameState(state);
    const legal = getValidMoves(state);
    const actions = legal
      .map((m) =>
        m.type === 'place_ring'
          ? [m.type, [m.to?.x, m.to?.y, m.to?.z].join(','), m.placementCount].join(':')
          : m.type
      )
      .sort();
    expect(actions).toHaveLength(85);
    expect(actions).toContain('skip_placement');
    expect(actions).not.toContain('place_ring:-4,4,0:1');
    expect(createHash('sha256').update(actions.join('\n')).digest('hex')).toBe(
      '5734803767ac5bd98550b8c6c2fc67f9f291fbc35f75bd3278833020f276e4fc'
    );
    const post = jest.fn().mockImplementation(async (url, request) => ({
      data:
        url === '/rules/evaluate_move'
          ? { valid: true, next_state: JSON.parse(JSON.stringify(request.game_state)) }
          : {},
    }));
    jest
      .spyOn(axios, 'create')
      .mockReturnValue({
        post,
        interceptors: { request: { use: jest.fn() }, response: { use: jest.fn() } },
      } as unknown as AxiosInstance);
    const ai = new AIServiceClient('http://ai.test');
    await ai.getAIMove(state, 4, 4);
    await ai.evaluatePosition(state, 4);
    await ai.evaluatePositionMulti(state);
    await ai.getLineRewardChoice(state, 4, 4, undefined, ['option_2_min_collapse_no_elimination']);
    const result = await new PythonRulesClient('http://ai.test').evaluateMove(state, legal[0]);
    expect(post.mock.calls.map(([url]) => url)).toEqual([
      '/ai/move',
      '/ai/evaluate',
      '/ai/evaluate_position',
      '/ai/choice/line_reward_option',
      '/rules/evaluate_move',
    ]);
    for (const [, request] of post.mock.calls) {
      const { board } = JSON.parse(JSON.stringify(request.game_state));
      expect(board.stacks[target].rings).toEqual([4, 4, 3]);
      for (const [key, stack] of state.board.stacks) {
        expect(board.stacks[key].rings).toEqual([...stack.rings].reverse());
      }
    }
    expect(serializeGameState(state)).toEqual(before);
    expect(result.nextState?.board.stacks).toEqual(state.board.stacks);
  }
);
