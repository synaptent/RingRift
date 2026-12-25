/**
 * Some levels have a time limit for the whole turn. Its steps can reach different
 * processes of the AI service, so the game server returns what the last answer
 * said the turn has used.
 */
import { AxiosError, AxiosHeaders, type InternalAxiosRequestConfig } from 'axios';
import express from 'express';
import request from 'supertest';
import { AIEngine } from '../../../src/server/game/ai/AIEngine';
import { sandboxHelperRoutes } from '../../../src/server/routes/game';
import { initAIServiceClient } from '../../../src/server/services/AIServiceClient';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { CanonicalReplayEngine } from '../../../src/shared/replay/CanonicalReplayEngine';

type Steps = Record<string, number> | null | undefined;

const game = (gameId: string) =>
  new CanonicalReplayEngine({
    gameId,
    boardType: 'square8',
    numPlayers: 2,
    strictReplay: true,
  }).getState();

/** A client whose service gives these answers in turn; a number is an error status. */
function service(...answers: (Steps | number)[]) {
  const client = initAIServiceClient('http://ai.test');
  const sent: Steps[] = [];
  (client as any).client.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
    const answer = answers[sent.length];
    sent.push(JSON.parse(config.data).turn_steps_ms);
    const busy = answer === 503;
    const response = {
      status: typeof answer === 'number' ? answer : 200,
      data: busy
        ? { detail: 'ai_turn_in_progress' }
        : {
            move: { type: 'place_ring', player: 1, to: { x: 3, y: 3 }, placementCount: 1 },
            ai_type: 'minimax',
            turn_steps_ms: answer,
          },
      statusText: '',
      headers: new AxiosHeaders(busy ? { 'retry-after': '0.01' } : {}),
      config,
    };
    if (response.status === 200) return response;
    throw new AxiosError('Request failed', undefined, config, null, response);
  };
  return { client, sent };
}

describe('time used by the steps of a turn', () => {
  const a = game('a');

  it('sends the last answer back unchanged, for the same game and player only', async () => {
    const { client, sent } = service({ 4: 5400 }, null, null, { 4: 5400, 5: 900 }, null);
    await client.getAIMove(a, 1, 5);
    await client.getAIMove(a, 2, 5);
    await client.getAIMove(game('b'), 1, 5);
    await client.getAIMove(a, 1, 5);
    await client.getAIMove(a, 1, 5);
    expect(sent).toEqual([undefined, undefined, undefined, { 4: 5400 }, { 4: 5400, 5: 900 }]);
  });

  it.each([null, undefined])('forgets the times when an answer has %s', async (nothing) => {
    const { client, sent } = service({ 4: 5400 }, nothing, null);
    for (let i = 0; i < 3; i++) await client.getAIMove(a, 1, 5);
    expect(sent).toEqual([undefined, { 4: 5400 }, undefined]);
  });

  it('sends the same times again when a request is repeated or failed', async () => {
    const { client, sent } = service({ 4: 5400 }, 503, { 4: 5400, 5: 900 }, 500, null);
    await client.getAIMove(a, 1, 5);
    await client.getAIMove(a, 1, 5);
    await expect(client.getAIMove(a, 1, 5)).rejects.toThrow();
    await client.getAIMove(a, 1, 5);
    const both = { 4: 5400, 5: 900 };
    expect(sent).toEqual([undefined, { 4: 5400 }, { 4: 5400 }, both, both]);
  });

  it('does not pass the times on to the game or to the players', async () => {
    const { sent } = service({ 0: 4321 }, { 0: 4321 }, null);
    const engine = new AIEngine();
    engine.createAI(1, 5, undefined, a.id);
    const before = JSON.stringify(serializeGameState(a));
    const result = await engine.getAIMoveWithTelemetry(1, a);
    expect(result.telemetry.source).toBe('python_service');
    expect(JSON.stringify(result)).not.toMatch(/turn_?steps|4321/i);
    expect(JSON.stringify(serializeGameState(a))).toBe(before);

    const app = express().use(express.json()).use(sandboxHelperRoutes);
    const reply = await request(app)
      .post('/sandbox/ai/move')
      .send({ state: serializeGameState(a), playerNumber: 1, difficulty: 5 });
    expect(reply.status).toBe(200);
    expect(reply.text).not.toMatch(/turn_?steps|4321/i);
    expect(sent).toEqual([undefined, { 0: 4321 }]);
  });

  it('remembers the latest 4096 seats', () => {
    const { client } = service();
    const inside = client as any;
    for (let i = 0; i < 4100; i++) inside.rememberTurnSteps(`${i}:1`, { 0: i });
    inside.rememberTurnSteps('5:1', { 0: 1 });
    inside.rememberTurnSteps('new:1', { 0: 1 });
    expect(inside.turnSteps.size).toBe(4096);
    expect(['4:1', '5:1', '6:1'].map((seat) => inside.turnSteps.has(seat))).toEqual([
      false,
      true,
      true,
    ]);
  });
});
