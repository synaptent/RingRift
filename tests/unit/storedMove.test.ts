import { readStoredMove } from '../../src/shared/replay/storedMove';

// readStoredMove is a parsing gate, not the rules engine: the real zod schemas are used. Every
// refusal below changes ONE thing from a row first shown accepted and compares the full message.
// `expected` is 7 everywhere so the interpolated number is visible. Expectations are literals.

// NOTE(owner): callers found with `grep -rn "readStoredMove\|matchesCheckpoint" src` (before
// this file existed): src/server/services/hostedHistory.ts:120, src/server/services/
// GameRecordRepository.ts:414 (passes a legacy seat), src/shared/replay/recordedActions.ts:94,
// src/client/services/ReplayService.ts:488 (legacy seat) and src/client/services/gameReview.ts:137.
// The only other test importing it
// is tests/unit/replayHelpers.recordReplay.test.ts (import at :1, one call at :94).

const SEQUENCE = 'Cannot replay move 7. The sequence, action or player is invalid.';
const DESTINATION = 'Cannot replay move 7. Missing destination.';

type Row = { moveNumber: number; moveType: string; moveData: unknown };

function data(extra: Record<string, unknown> = {}): Record<string, unknown> {
  const base = {
    type: 'place_ring',
    player: 1,
    moveNumber: 7,
    to: { x: 1, y: 2 },
    placementCount: 1,
  };
  // An override of undefined removes the key (an explicit undefined key would be passed through).
  return Object.fromEntries(
    Object.entries({ ...base, ...extra }).filter(([, v]) => v !== undefined)
  );
}

function rowWith(extra: Record<string, unknown> = {}, rowOverrides: Partial<Row> = {}): Row {
  return { moveNumber: 7, moveType: 'place_ring', moveData: data(extra), ...rowOverrides };
}

function messageOf(fn: () => unknown): string | undefined {
  try {
    fn();
  } catch (e) {
    return (e as Error).message;
  }
  return undefined;
}

function expectSequenceRefusal(row: Row, numPlayers = 2, legacySeat?: number) {
  expect(() => readStoredMove(row, 7, numPlayers, legacySeat)).toThrow(new Error(SEQUENCE));
  expect(messageOf(() => readStoredMove(row, 7, numPlayers, legacySeat))).toBe(SEQUENCE);
}

describe('readStoredMove: accepted rows', () => {
  it('reads a place_ring with a destination and one ring', () => {
    expect(readStoredMove(rowWith(), 7, 2)).toStrictEqual({
      type: 'place_ring',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      placementCount: 1,
      thinkTimeMs: 0,
    });
  });

  it('reads a move_stack with from and to', () => {
    const row = rowWith(
      { type: 'move_stack', from: { x: 0, y: 0 }, placementCount: undefined },
      { moveType: 'move_stack' }
    );
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'move_stack',
      player: 1,
      moveNumber: 7,
      from: { x: 0, y: 0 },
      to: { x: 1, y: 2 },
      thinkTimeMs: 0,
    });
  });

  it('reads skip_placement (not in the destination list) without any destination', () => {
    const row = rowWith(
      { type: 'skip_placement', to: undefined, placementCount: undefined },
      { moveType: 'skip_placement' }
    );
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'skip_placement',
      player: 1,
      moveNumber: 7,
      thinkTimeMs: 0,
    });
  });

  it('reads a forced_elimination with placementCount 0 and a destination', () => {
    const row = rowWith(
      { type: 'forced_elimination', placementCount: 0 },
      { moveType: 'forced_elimination' }
    );
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'forced_elimination',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      placementCount: 0,
      thinkTimeMs: 0,
    });
  });

  it('accepts a player equal to numPlayers and the placementCount bounds 1..3', () => {
    expect(readStoredMove(rowWith({ player: 2 }), 7, 2).player).toBe(2);
    expect(readStoredMove(rowWith({ placementCount: 3 }), 7, 2).placementCount).toBe(3);
    expect(readStoredMove(rowWith({ placementCount: 2 }), 7, 2).placementCount).toBe(2);
  });

  it('fills an absent type and moveNumber in the payload from the row', () => {
    const row: Row = {
      moveNumber: 7,
      moveType: 'place_ring',
      moveData: { player: 2, to: { x: 1, y: 2 } },
    };
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'place_ring',
      player: 2,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      thinkTimeMs: 0,
    });
  });
});

describe('readStoredMove: sequence and player refusals', () => {
  it('refuses when the row moveNumber differs from expected', () => {
    expectSequenceRefusal(rowWith({}, { moveNumber: 8 }));
    expectSequenceRefusal(rowWith({}, { moveNumber: 6 }));
  });

  it('refuses when the payload moveNumber differs although the row matches', () => {
    expectSequenceRefusal(rowWith({ moveNumber: 8 }));
    expectSequenceRefusal(rowWith({ moveNumber: 6 }));
  });

  it('refuses when the payload matches but the row moveNumber differs (payload does not win)', () => {
    expectSequenceRefusal(rowWith({ moveNumber: 7 }, { moveNumber: 8 }));
  });

  it('refuses move number 0 even when the row, the payload and expected all say 0', () => {
    const row = rowWith({ moveNumber: 0 }, { moveNumber: 0 });
    expect(() => readStoredMove(row, 0, 2)).toThrow(
      new Error('Cannot replay move 0. The sequence, action or player is invalid.')
    );
    expect(() => readStoredMove(rowWith({ moveNumber: -1 }, { moveNumber: -1 }), -1, 2)).toThrow(
      new Error('Cannot replay move -1. The sequence, action or player is invalid.')
    );
  });

  it('refuses placementCount 0 on every type except forced_elimination', () => {
    expectSequenceRefusal(rowWith({ placementCount: 0 }));
    expectSequenceRefusal(
      rowWith({ type: 'move_stack', placementCount: 0 }, { moveType: 'move_stack' })
    );
    expectSequenceRefusal(
      rowWith(
        { type: 'skip_placement', to: undefined, placementCount: 0 },
        { moveType: 'skip_placement' }
      )
    );
  });

  it('refuses a player above numPlayers', () => {
    expectSequenceRefusal(rowWith({ player: 3 }), 2);
    expect(readStoredMove(rowWith({ player: 3 }), 7, 3).player).toBe(3);
  });

  it.each([[0], [-1], [1.5], ['1'], [true], [{}]])('refuses player %p', (player) => {
    expectSequenceRefusal(rowWith({ player }));
  });

  it('refuses an unknown type', () => {
    expectSequenceRefusal(rowWith({ type: 'teleport' }, { moveType: 'teleport' }));
    expectSequenceRefusal(rowWith({ type: 'teleport' }));
    expectSequenceRefusal(rowWith({ type: '' }));
    expectSequenceRefusal(rowWith({ type: 5 }));
  });

  it('refuses an explicit null type, player or moveNumber instead of inheriting from the row', () => {
    expectSequenceRefusal(rowWith({ type: null }));
    expectSequenceRefusal(rowWith({ player: null }), 2, 1);
    expectSequenceRefusal(rowWith({ moveNumber: null }));
  });

  it.each([[4], [-1], [1.5], ['1'], [NaN]])('refuses placementCount %p', (placementCount) => {
    expectSequenceRefusal(rowWith({ placementCount }));
  });

  it.each([[{ x: 1 }], [{ x: 1.5, y: 2 }], [{ x: 1, y: 2, z: 'a' }], ['1,2'], [5], [[]]])(
    'refuses a malformed destination %p',
    (to) => {
      expectSequenceRefusal(rowWith({ to }));
    }
  );

  it('refuses a malformed from and captureTarget', () => {
    expectSequenceRefusal(rowWith({ from: { x: 1 } }));
    expectSequenceRefusal(rowWith({ captureTarget: { y: 1 } }));
  });

  it('puts the sequence refusal before the destination refusal when both faults exist', () => {
    const row = rowWith({ to: undefined, moveNumber: 8 });
    expectSequenceRefusal(row);
  });
});

describe('readStoredMove: serialized and malformed payloads', () => {
  const coarse = { moveNumber: 7, moveType: 'skip_placement' };

  it('uses the encoded action instead of inventing a pass by the uploader', () => {
    const action = data({ player: 2, to: { x: 1, y: 2, z: null }, thinkTime: 23, rrn: 'b6' });
    const row = { ...coarse, moveData: JSON.stringify(action) };
    const expected = {
      type: 'place_ring',
      player: 2,
      moveNumber: 7,
      placementCount: 1,
      to: { x: 1, y: 2 },
      thinkTimeMs: 23,
      rrn: 'b6',
    };
    expect(readStoredMove(row, 7, 2, 1)).toStrictEqual(expected);
    expect(readStoredMove(row, 7, 2)).toStrictEqual(expected);
    expect(row.moveData).toBe(JSON.stringify(action));
  });

  it.each([
    ['a string', 'abc'],
    ['a number', 5],
    ['an array', [1, 2]],
    ['a boolean', false],
    ['encoded null', 'null'],
    ['encoded array', '[]'],
    ['encoded scalar', '3'],
    ['a second layer of encoding', JSON.stringify(JSON.stringify(data()))],
    ['an invalid explicit seat', JSON.stringify(data({ player: null }))],
    ['a different sequence number', JSON.stringify(data({ moveNumber: 8 }))],
  ])('refuses %s even when the row supplies a fallback seat', (_name, moveData) => {
    expectSequenceRefusal({ ...coarse, moveData });
    expectSequenceRefusal({ ...coarse, moveData }, 2, 2);
  });

  it('still validates required coordinates after decoding', () => {
    const row = { ...coarse, moveData: JSON.stringify(data({ to: undefined })) };
    expect(messageOf(() => readStoredMove(row, 7, 2, 2))).toBe(DESTINATION);
  });
});

describe('readStoredMove: missing destination', () => {
  it.each([
    ['place_ring'],
    ['move_stack'],
    ['overtaking_capture'],
    ['continue_capture_segment'],
    ['forced_elimination'],
    ['eliminate_rings_from_stack'],
    ['recovery_slide'],
  ])('refuses %s without a destination', (type) => {
    const row = rowWith({ type, to: undefined, placementCount: undefined }, { moveType: type });
    expect(() => readStoredMove(row, 7, 2)).toThrow(new Error(DESTINATION));
    expect(messageOf(() => readStoredMove(row, 7, 2))).toBe(DESTINATION);
  });

  it('refuses a destination given as null (dropped before parsing) with the destination message', () => {
    const row = rowWith({ to: null });
    expect(messageOf(() => readStoredMove(row, 7, 2))).toBe(DESTINATION);
  });

  it('refuses forced_elimination with placementCount 0 and no destination for the destination', () => {
    const row = rowWith(
      { type: 'forced_elimination', to: undefined, placementCount: 0 },
      { moveType: 'forced_elimination' }
    );
    expect(messageOf(() => readStoredMove(row, 7, 2))).toBe(DESTINATION);
  });

  it.each([
    ['skip_placement'],
    ['no_placement_action'],
    ['skip_capture'],
    ['skip_recovery'],
    ['swap_sides'],
    ['no_movement_action'],
    ['process_line'],
    ['choose_line_option'],
    ['choose_territory_option'],
    ['no_territory_action'],
    ['no_line_action'],
    ['skip_territory_processing'],
    ['resign'],
    ['timeout'],
  ])('accepts %s without a destination', (type) => {
    const row = rowWith({ type, to: undefined, placementCount: undefined }, { moveType: type });
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type,
      player: 1,
      moveNumber: 7,
      thinkTimeMs: 0,
    });
  });
});

describe('readStoredMove: legacy rows without a payload', () => {
  it('takes type, seat and number from the row and the legacy seat', () => {
    const row: Row = { moveNumber: 7, moveType: 'skip_placement', moveData: null };
    expect(readStoredMove(row, 7, 2, 2)).toStrictEqual({
      type: 'skip_placement',
      player: 2,
      moveNumber: 7,
      thinkTimeMs: 0,
    });
  });

  it('treats an undefined moveData like null', () => {
    const row: Row = { moveNumber: 7, moveType: 'skip_placement', moveData: undefined };
    expect(readStoredMove(row, 7, 2, 1)).toStrictEqual({
      type: 'skip_placement',
      player: 1,
      moveNumber: 7,
      thinkTimeMs: 0,
    });
  });

  it('refuses a legacy row whose type needs a destination', () => {
    const row: Row = { moveNumber: 7, moveType: 'move_stack', moveData: null };
    expect(messageOf(() => readStoredMove(row, 7, 2, 2))).toBe(DESTINATION);
  });

  it('refuses a legacy row without a legacy seat', () => {
    expectSequenceRefusal({ moveNumber: 7, moveType: 'skip_placement', moveData: null });
  });

  it('refuses a legacy row whose seat is above numPlayers, and whose row type is unknown', () => {
    expectSequenceRefusal({ moveNumber: 7, moveType: 'skip_placement', moveData: null }, 2, 3);
    expectSequenceRefusal({ moveNumber: 7, moveType: 'bogus', moveData: null }, 2, 1);
  });

  it('refuses a legacy seat of 0 and a row number that is not expected', () => {
    expectSequenceRefusal({ moveNumber: 7, moveType: 'skip_placement', moveData: null }, 2, 0);
    expectSequenceRefusal({ moveNumber: 8, moveType: 'skip_placement', moveData: null }, 2, 1);
  });

  it('lets a payload player win over the legacy seat', () => {
    const row: Row = {
      moveNumber: 7,
      moveType: 'skip_placement',
      moveData: { player: 1 },
    };
    expect(readStoredMove(row, 7, 2, 2).player).toBe(1);
  });

  it('lets a payload type win over the row moveType', () => {
    const row: Row = {
      moveNumber: 7,
      moveType: 'move_stack',
      moveData: { type: 'skip_placement', player: 1 },
    };
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'skip_placement',
      player: 1,
      moveNumber: 7,
      thinkTimeMs: 0,
    });
  });
});

describe('readStoredMove: nulls from the Python service', () => {
  it('drops null optional fields so they are absent from the result', () => {
    const row = rowWith({ from: null, captureTarget: null, placementCount: null });
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'place_ring',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      thinkTimeMs: 0,
    });
  });

  it('drops a null z from to, from and captureTarget', () => {
    const row = rowWith({
      type: 'overtaking_capture',
      placementCount: undefined,
      from: { x: 0, y: 0, z: null },
      to: { x: 2, y: 2, z: null },
      captureTarget: { x: 1, y: 1, z: null },
    });
    row.moveType = 'overtaking_capture';
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'overtaking_capture',
      player: 1,
      moveNumber: 7,
      from: { x: 0, y: 0 },
      to: { x: 2, y: 2 },
      captureTarget: { x: 1, y: 1 },
      thinkTimeMs: 0,
    });
  });

  it('drops a null z inside collapsePositions and collapsedMarkers', () => {
    const row = rowWith({
      collapsePositions: [
        { x: 0, y: 0, z: null },
        { x: 1, y: 0 },
      ],
      collapsedMarkers: [{ x: 3, y: 3, z: null }],
    });
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'place_ring',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      placementCount: 1,
      collapsePositions: [
        { x: 0, y: 0 },
        { x: 1, y: 0 },
      ],
      collapsedMarkers: [{ x: 3, y: 3 }],
      thinkTimeMs: 0,
    });
  });

  it('drops a null z in formedLines positions and direction', () => {
    const row = rowWith({
      formedLines: [
        {
          positions: [
            { x: 0, y: 0, z: null },
            { x: 1, y: 0, z: null },
          ],
          player: 1,
          length: 2,
          direction: { x: 1, y: 0, z: null },
        },
      ],
    });
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'place_ring',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      placementCount: 1,
      formedLines: [
        {
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
          ],
          player: 1,
          length: 2,
          direction: { x: 1, y: 0 },
        },
      ],
      thinkTimeMs: 0,
    });
  });

  it('drops a null z in disconnectedRegions spaces', () => {
    const row = rowWith({
      disconnectedRegions: [
        { spaces: [{ x: 4, y: 4, z: null }], controllingPlayer: 2, isDisconnected: true },
      ],
    });
    expect(readStoredMove(row, 7, 2)).toStrictEqual({
      type: 'place_ring',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      placementCount: 1,
      disconnectedRegions: [
        { spaces: [{ x: 4, y: 4 }], controllingPlayer: 2, isDisconnected: true },
      ],
      thinkTimeMs: 0,
    });
  });

  it('keeps z 0 and other integer z values', () => {
    const row = rowWith({ to: { x: 0, y: -1, z: 0 }, from: { x: 1, y: 0, z: -1 } });
    const move = readStoredMove(row, 7, 2);
    expect(move.to).toStrictEqual({ x: 0, y: -1, z: 0 });
    expect(move.from).toStrictEqual({ x: 1, y: 0, z: -1 });
  });
});

describe('readStoredMove: thinkTimeMs', () => {
  it('uses thinkTimeMs when it is a finite number, including 0 even with a thinkTime', () => {
    expect(readStoredMove(rowWith({ thinkTimeMs: 120 }), 7, 2).thinkTimeMs).toBe(120);
    expect(readStoredMove(rowWith({ thinkTimeMs: 0, thinkTime: 250 }), 7, 2).thinkTimeMs).toBe(0);
    expect(readStoredMove(rowWith({ thinkTimeMs: 120, thinkTime: 250 }), 7, 2).thinkTimeMs).toBe(
      120
    );
  });

  it('falls back to thinkTime when thinkTimeMs is absent or null', () => {
    expect(readStoredMove(rowWith({ thinkTime: 250 }), 7, 2).thinkTimeMs).toBe(250);
    expect(readStoredMove(rowWith({ thinkTimeMs: null, thinkTime: 250 }), 7, 2).thinkTimeMs).toBe(
      250
    );
  });

  it('gives 0 for a string, NaN or an infinity, even when thinkTime is usable', () => {
    for (const bad of ['250', 'abc', NaN, Infinity, -Infinity, true, {}]) {
      expect(readStoredMove(rowWith({ thinkTimeMs: bad }), 7, 2).thinkTimeMs).toBe(0);
      expect(readStoredMove(rowWith({ thinkTimeMs: bad, thinkTime: 250 }), 7, 2).thinkTimeMs).toBe(
        0
      );
      expect(readStoredMove(rowWith({ thinkTime: bad }), 7, 2).thinkTimeMs).toBe(0);
    }
  });

  it('gives 0 when both are null or absent', () => {
    expect(readStoredMove(rowWith({ thinkTimeMs: null, thinkTime: null }), 7, 2).thinkTimeMs).toBe(
      0
    );
  });

  it('keeps a negative finite value as it is', () => {
    expect(readStoredMove(rowWith({ thinkTimeMs: -5 }), 7, 2).thinkTimeMs).toBe(-5);
  });

  it('does not copy the legacy thinkTime key or any unknown key into the result', () => {
    const move = readStoredMove(rowWith({ thinkTime: 250, foo: 'bar' }), 7, 2);
    expect(move).toStrictEqual({
      type: 'place_ring',
      player: 1,
      moveNumber: 7,
      to: { x: 1, y: 2 },
      placementCount: 1,
      thinkTimeMs: 250,
    });
    expect(move).not.toHaveProperty('thinkTime');
    expect(move).not.toHaveProperty('foo');
  });
});

function resultWith(extra: Record<string, unknown>) {
  return {
    type: 'place_ring',
    player: 1,
    moveNumber: 7,
    to: { x: 1, y: 2 },
    placementCount: 1,
    thinkTimeMs: 0,
    ...extra,
  };
}

describe('readStoredMove: enum and flag fields', () => {
  it.each([[1], [2]])('accepts recoveryOption %p and returns it', (recoveryOption) => {
    expect(readStoredMove(rowWith({ recoveryOption }), 7, 2)).toStrictEqual(
      resultWith({ recoveryOption })
    );
  });

  it.each([[3], [0], ['1'], [1.5], [-1]])('refuses recoveryOption %p', (recoveryOption) => {
    expectSequenceRefusal(rowWith({ recoveryOption }));
  });

  it.each([['line'], ['territory'], ['forced'], ['recovery']])(
    'accepts eliminationContext %s and returns it',
    (eliminationContext) => {
      expect(readStoredMove(rowWith({ eliminationContext }), 7, 2)).toStrictEqual(
        resultWith({ eliminationContext })
      );
    }
  );

  it.each([['other'], [''], ['Line'], [1]])(
    'refuses eliminationContext %p',
    (eliminationContext) => {
      expectSequenceRefusal(rowWith({ eliminationContext }));
    }
  );

  it.each([['line'], ['fallback'], ['stack_strike']])(
    'accepts recoveryMode %s and returns it',
    (recoveryMode) => {
      expect(readStoredMove(rowWith({ recoveryMode }), 7, 2)).toStrictEqual(
        resultWith({ recoveryMode })
      );
    }
  );

  it.each([['other'], [''], ['Line'], [1]])('refuses recoveryMode %p', (recoveryMode) => {
    expectSequenceRefusal(rowWith({ recoveryMode }));
  });

  it.each([[true], [false]])('accepts placedOnStack %p and returns it', (placedOnStack) => {
    expect(readStoredMove(rowWith({ placedOnStack }), 7, 2)).toStrictEqual(
      resultWith({ placedOnStack })
    );
  });

  it.each([['yes'], [1], [0]])('refuses placedOnStack %p', (placedOnStack) => {
    expectSequenceRefusal(rowWith({ placedOnStack }));
  });

  it('accepts extractionStacks and returns an equal array', () => {
    expect(readStoredMove(rowWith({ extractionStacks: ['3,3', '4,4'] }), 7, 2)).toStrictEqual(
      resultWith({ extractionStacks: ['3,3', '4,4'] })
    );
  });

  it.each([[[1]], ['3,3'], [[null]]])('refuses extractionStacks %p', (extractionStacks) => {
    expectSequenceRefusal(rowWith({ extractionStacks }));
  });

  it('accepts eliminatedRings and returns them', () => {
    expect(
      readStoredMove(rowWith({ eliminatedRings: [{ player: 1, count: 2 }] }), 7, 2)
    ).toStrictEqual(resultWith({ eliminatedRings: [{ player: 1, count: 2 }] }));
    expect(
      readStoredMove(rowWith({ eliminatedRings: [{ player: 2, count: 0 }] }), 7, 2)
    ).toStrictEqual(resultWith({ eliminatedRings: [{ player: 2, count: 0 }] }));
  });

  it.each([
    [[{ player: 0, count: 1 }]],
    [[{ player: 1, count: -1 }]],
    [[{ player: 1.5, count: 1 }]],
    [[{ player: 1 }]],
    [{ player: 1, count: 1 }],
  ])('refuses eliminatedRings %j', (eliminatedRings) => {
    expectSequenceRefusal(rowWith({ eliminatedRings }));
  });
});

describe('readStoredMove: rrn', () => {
  it('copies a non-empty string', () => {
    expect(readStoredMove(rowWith({ rrn: 'RR-1' }), 7, 2).rrn).toBe('RR-1');
  });

  it('copies rrn verbatim, without trimming', () => {
    expect(readStoredMove(rowWith({ rrn: ' RR-1 ' }), 7, 2).rrn).toBe(' RR-1 ');
  });

  it('copies a whitespace-only rrn, which is a non-empty string', () => {
    expect(readStoredMove(rowWith({ rrn: ' ' }), 7, 2).rrn).toBe(' ');
  });

  it.each([[''], [5], [null], [true], [{}]])('leaves rrn %p out', (rrn) => {
    expect(readStoredMove(rowWith({ rrn }), 7, 2)).not.toHaveProperty('rrn');
  });

  it('leaves rrn out when it is missing, also for a legacy row', () => {
    expect(readStoredMove(rowWith(), 7, 2)).not.toHaveProperty('rrn');
    expect(
      readStoredMove({ moveNumber: 7, moveType: 'skip_placement', moveData: null }, 7, 2, 1)
    ).not.toHaveProperty('rrn');
  });
});

describe('readStoredMove: inputs are not mutated', () => {
  it('leaves the row and its moveData equal to a pre-made literal copy', () => {
    const row = rowWith({
      from: null,
      thinkTime: 250,
      rrn: 'RR-1',
      foo: 'bar',
      collapsePositions: [{ x: 0, y: 0, z: null }],
    });
    readStoredMove(row, 7, 2);
    expect(row).toStrictEqual({
      moveNumber: 7,
      moveType: 'place_ring',
      moveData: {
        type: 'place_ring',
        player: 1,
        moveNumber: 7,
        to: { x: 1, y: 2 },
        placementCount: 1,
        from: null,
        thinkTime: 250,
        rrn: 'RR-1',
        foo: 'bar',
        collapsePositions: [{ x: 0, y: 0, z: null }],
      },
    });
  });

  it('leaves a null moveData row untouched', () => {
    const row: Row = { moveNumber: 7, moveType: 'skip_placement', moveData: null };
    readStoredMove(row, 7, 2, 1);
    expect(row).toStrictEqual({ moveNumber: 7, moveType: 'skip_placement', moveData: null });
  });
});
