/**
 * Which fields of a rules help event reach the metrics, and in what form.
 * Anything can be sent to this public address, so a wrong value must be left out.
 */
import type { Request, Response } from 'express';
import { handleRulesUxTelemetry } from '../../src/server/routes/rulesUxTelemetry';

const mockRecord = jest.fn();
jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({ recordRulesUxEvent: mockRecord }),
}));

const EVENT = { type: 'help_open', boardType: 'square8', numPlayers: 2 };

function recorded(more: object): Record<string, unknown> {
  mockRecord.mockReset();
  const res = { status: jest.fn().mockReturnThis(), send: jest.fn() };
  handleRulesUxTelemetry(
    { get: () => undefined, body: { ...EVENT, ...more } } as unknown as Request,
    res as unknown as Response
  );
  expect(res.status).toHaveBeenCalledWith(204);
  return mockRecord.mock.calls[0][0];
}

const TEXTS = [
  'difficulty',
  'rulesContext',
  'source',
  'gameId',
  'aiProfile',
  'ts',
  'clientBuild',
  'clientPlatform',
  'locale',
  'sessionId',
  'helpSessionId',
  'overlaySessionId',
  'teachingFlowId',
  'topic',
  'rulesConcept',
  'scenarioId',
  'weirdStateType',
  'reasonCode',
];
const FLAGS = ['isRanked', 'isCalibrationGame', 'isSandbox'];

it.each(TEXTS)('takes %s as text of at most 256 characters', (field) => {
  expect(recorded({ [field]: ' as sent ' })).toEqual({ ...EVENT, [field]: ' as sent ' });
  expect(recorded({ [field]: 'x'.repeat(300) })).toEqual({ ...EVENT, [field]: 'x'.repeat(256) });
  for (const wrong of ['', 7, true, null, ['a'], { a: 1 }]) {
    expect(recorded({ [field]: wrong })).toEqual(EVENT);
  }
});

it.each(FLAGS)('takes %s only as true or false', (field) => {
  expect(recorded({ [field]: true })).toEqual({ ...EVENT, [field]: true });
  expect(recorded({ [field]: false })).toEqual({ ...EVENT, [field]: false });
  for (const wrong of ['true', 1, 0, null, {}]) expect(recorded({ [field]: wrong })).toEqual(EVENT);
});

it.each([
  ['aiDifficulty', [-3, 0, 2.5, 99], []],
  ['seatIndex', [1, 4], [0, 5, 1.5, -1]],
  ['perspectivePlayerCount', [1, 4], [0, 5, 1.5, -1]],
  ['undoStreak', [0.5, 1, 40], [0, -1]],
  ['repeatCount', [0.5, 1, 40], [0, -1]],
  ['secondsSinceWeirdState', [0, 0.5, 4000], [-1]],
])('takes %s only as a number in its range', (field, good, bad) => {
  for (const value of good)
    expect(recorded({ [field]: value })).toEqual({ ...EVENT, [field]: value });
  for (const wrong of [...bad, NaN, Infinity, '2', true, null]) {
    expect(recorded({ [field]: wrong })).toEqual(EVENT);
  }
});

it('keeps the order of the fields and leaves out what it does not know', () => {
  const all = {
    aiDifficulty: 3,
    ...Object.fromEntries(['difficulty', 'rulesContext', 'source', 'gameId'].map((f) => [f, f])),
    ...Object.fromEntries(FLAGS.map((f) => [f, true])),
    aiProfile: 'aiProfile',
    seatIndex: 1,
    perspectivePlayerCount: 1,
    ...Object.fromEntries(TEXTS.slice(5).map((f) => [f, f])),
    undoStreak: 2,
    repeatCount: 2,
    secondsSinceWeirdState: 2,
    payload: { step: 1 },
  };
  const sent = {
    ...Object.fromEntries(Object.entries(all).reverse()),
    fsmPhase: 'movement',
    email: 'x',
  };
  const result = recorded(sent);
  expect(result).toEqual({ ...EVENT, ...all });
  expect(Object.keys(result)).toEqual([...Object.keys(EVENT), ...Object.keys(all)]);
});

it('cleans the nested payload', () => {
  const nested = JSON.parse('{"__proto__":{"a":1},"constructor":1,"ok":{"deep":"d"}}');
  expect(
    recorded({
      payload: { ...nested, constructor: 1, long: 'x'.repeat(300), list: [1], bad: NaN, n: 0 },
    })
  ).toEqual({ ...EVENT, payload: { ok: { deep: 'd' }, long: 'x'.repeat(256), n: 0 } });
  const many = Object.fromEntries(Array.from({ length: 21 }, (_, i) => [`k${i}`, i]));
  const tooDeep = { a: { b: { c: { d: { e: 1 } } } } };
  expect(recorded({ payload: tooDeep })).toEqual({ ...EVENT, payload: { a: { b: { c: {} } } } });
  for (const wrong of [many, { text: 'x'.repeat(4100) }, [1], 'text', null]) {
    expect(recorded({ payload: wrong })).toEqual(EVENT);
  }
});
