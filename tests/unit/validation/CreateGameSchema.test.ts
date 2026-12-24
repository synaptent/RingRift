import fs from 'fs';
import path from 'path';
import { z } from 'zod';
import { CreateGameSchema, UNAVAILABLE_AI_TYPES } from '../../../src/shared/validation/schemas';

describe('CreateGameSchema', () => {
  it.each([{ aiType: 'heuristic' }, { aiTypes: ['random'] }, { aiTypes: ['descent', 'random'] }])(
    'keeps engine overrides out of ladder calibration while allowing custom games (%j)',
    (override) => {
      const input = {
        boardType: 'square8',
        maxPlayers: 3,
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
        isRated: false,
        isCalibrationGame: true,
        calibrationDifficulty: 6,
        aiOpponents: { count: 2, difficulty: [2, 6], mode: 'service' },
      };
      expect(CreateGameSchema.safeParse(input).success).toBe(true);
      const custom = { ...input, aiOpponents: { ...input.aiOpponents, ...override } };
      expect(CreateGameSchema.safeParse(custom).success).toBe(false);
      expect(CreateGameSchema.safeParse({ ...custom, isCalibrationGame: false }).success).toBe(
        true
      );
    }
  );

  describe('AI types that the AI service refuses to play', () => {
    const settings = CreateGameSchema.shape.aiOpponents.unwrap();
    const known = settings.shape.aiType.unwrap().options;
    const create = (override: object) =>
      CreateGameSchema.safeParse({
        boardType: 'square8',
        maxPlayers: 3,
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
        isRated: false,
        aiOpponents: { count: 2, difficulty: [2, 6], mode: 'service', ...override },
      });

    it("are the same as in the service's own list", () => {
      const service = path.join(__dirname, '../../../ai-service/app');
      const read = (file: string) => fs.readFileSync(path.join(service, file), 'utf8');
      const list = read('main.py').match(/^_UNAVAILABLE_AI_TYPES = frozenset\(\{([^}]*)\}\)/m)![1];
      const names = [...list.matchAll(/AIType\.(\w+)/g)].map(([, name]) => name);
      const models = read('models/core.py');
      const refused = names.map(
        (name) => models.match(new RegExp(`^    ${name} = "(\\w+)"`, 'm'))![1]
      );
      expect(refused.length).toBeGreaterThan(0);
      expect([...UNAVAILABLE_AI_TYPES].sort()).toEqual(
        known.filter((type) => refused.includes(type)).sort()
      );
    });

    it.each(known)('%s: a new game may ask for it only if it can be played', (type) => {
      const playable = !UNAVAILABLE_AI_TYPES.has(type);
      for (const result of [create({ aiType: type }), create({ aiTypes: ['random', type] })]) {
        expect(result.success).toBe(playable);
        if (!playable)
          expect(result.error!.issues[0].message).toContain(`${type} is not available`);
      }
      // Settings that were saved earlier stay readable.
      expect(settings.safeParse({ count: 1, difficulty: [5], aiType: type }).success).toBe(true);
    });
  });

  it('accepts a minimal valid payload and applies defaults', () => {
    const input = {
      boardType: 'square8',
      timeControl: {
        type: 'blitz',
        initialTime: 600,
        increment: 5,
      },
      isRated: true,
      isPrivate: false,
      maxPlayers: 2,
    };

    const parsed = CreateGameSchema.parse(input);

    expect(parsed.boardType).toBe('square8');
    expect(parsed.timeControl).toEqual({ type: 'blitz', initialTime: 600, increment: 5 });
    expect(parsed.isRated).toBe(true);
    expect(parsed.isPrivate).toBe(false);
    expect(parsed.maxPlayers).toBe(2);
    expect(parsed.aiOpponents).toBeUndefined();
  });

  it('applies defaults when optional fields are omitted', () => {
    const input = {
      boardType: 'square19',
      timeControl: {
        type: 'rapid',
        initialTime: 300,
        increment: 0,
      },
    } as any;

    const parsed = CreateGameSchema.parse(input);

    expect(parsed.boardType).toBe('square19');
    expect(parsed.isRated).toBe(true);
    expect(parsed.isPrivate).toBe(false);
    expect(parsed.maxPlayers).toBe(2);
  });

  it('validates aiOpponents structure and values', () => {
    const input = {
      boardType: 'hexagonal',
      timeControl: {
        type: 'classical',
        initialTime: 900,
        increment: 10,
      },
      isRated: false,
      isPrivate: true,
      maxPlayers: 4,
      aiOpponents: {
        count: 2,
        difficulty: [5, 7],
        mode: 'service',
        aiType: 'heuristic',
      },
    };

    const parsed = CreateGameSchema.parse(input);

    expect(parsed.aiOpponents).toEqual({
      count: 2,
      difficulty: [5, 7],
      mode: 'service',
      aiType: 'heuristic',
    });
  });

  it('rejects invalid payloads with clear errors', () => {
    const badInput = {
      boardType: 'invalid-board',
      timeControl: {
        type: 'invalid-type',
        initialTime: 10,
        increment: -1,
      },
      maxPlayers: 10,
      aiOpponents: {
        count: -1,
        difficulty: [0],
      },
    } as any;

    const result = CreateGameSchema.safeParse(badInput);
    expect(result.success).toBe(false);
    if (!result.success) {
      const issueCodes = result.error.issues.map((i) => i.code);
      // Zod uses 'invalid_value' for enum validation failures (not 'invalid_enum_value')
      expect(issueCodes).toContain('invalid_value');
      expect(issueCodes).toContain('too_small');
      expect(issueCodes).toContain('too_big');
    }
  });
});
