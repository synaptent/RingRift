import { AIEngine } from '../../../src/server/game/ai/AIEngine';
import { moveMatchKey } from '../../../src/client/sandbox/sandboxAI';

/**
 * The Python service fills skip_placement's `to` with one of the player's
 * stacks; the TS rules use (0,0). Position-free moves must match by type, or
 * every service skip_placement is rejected and the AI drops to the local
 * heuristic (seen in hosted hexagonal games).
 */
describe('position-free moves match by type', () => {
  const base = { id: 'x', player: 2, timestamp: new Date(), thinkTime: 0, moveNumber: 5 } as any;
  const service = { ...base, id: 'simulated', type: 'skip_placement', to: { x: 10, y: -12, z: 2 } };
  const server = { ...base, id: 'skip-placement-5', type: 'skip_placement', to: { x: 0, y: 0 } };
  const place = { ...base, type: 'place_ring', to: { x: 1, y: 1 }, placementCount: 1 };

  it('server matcher', () => {
    const engine = new AIEngine() as any;
    expect(engine.findMatchingValidMove(service, [place, server])).toBe(server);
  });

  it('sandbox key', () => {
    expect(moveMatchKey(service)).toBe(moveMatchKey(server));
  });

  it('positioned moves still compare squares', () => {
    const other = { ...place, to: { x: 2, y: 2 } };
    const engine = new AIEngine() as any;
    expect(engine.findMatchingValidMove(other, [place])).toBeUndefined();
  });
});

describe('service decisions with identical endpoints', () => {
  const from = { x: 2, y: 1 },
    to = { x: 2, y: 2 };
  const first = {
    type: 'recovery_slide',
    player: 1,
    from,
    to,
    recoveryOption: 1,
    recoveryMode: 'line',
    extractionStacks: ['4,4'],
  } as const;
  const payments = [first, { ...first, extractionStacks: ['1,1'] }];
  const positions = [{ x: 0, y: 2 }, { x: 1, y: 2 }, to, { x: 3, y: 2 }, { x: 4, y: 2 }];
  const free = {
    ...first,
    extractionStacks: [],
    recoveryOption: 2,
    collapsePositions: positions.slice(0, 4),
  };
  const line = {
    type: 'choose_line_option',
    player: 1,
    to,
    formedLines: [{ player: 1, positions }],
    collapsedMarkers: positions.slice(0, 4),
  };
  const region = {
    type: 'choose_territory_option',
    player: 1,
    to,
    disconnectedRegions: [{ spaces: positions, controllingPlayer: 1, isDisconnected: true }],
  };

  it('resolves old full-line records without offering or accepting a different reward', () => {
    const process = { ...line, type: 'process_line', collapsedMarkers: undefined };
    const full = { ...line, collapsedMarkers: positions };
    expect(moveMatchKey(process as any)).toEqual(moveMatchKey(full as any));
    expect(moveMatchKey(line as any)).not.toEqual(moveMatchKey(process as any));
    expect(moveMatchKey({ ...line, collapsedMarkers: undefined } as any)).not.toEqual(
      moveMatchKey(process as any)
    );
  });
  it.each([
    [first, payments[1]],
    [free, { ...free, collapsePositions: positions.slice(1) }],
    [free, first],
    [line, { ...line, collapsedMarkers: positions.slice(1) }],
    [line, { ...line, collapsedMarkers: undefined }],
    [region, { ...region, disconnectedRegions: undefined }],
  ])('does not exchange a payment or segment %#', (a, b) => {
    const engine = new AIEngine() as any;
    expect(engine.findMatchingValidMove(b, [a, b])).toBe(b);
    expect(moveMatchKey(a as any)).not.toEqual(moveMatchKey(b as any));
  });
  it.each([
    [
      line,
      {
        ...line,
        to: positions[4],
        formedLines: [{ player: 1, positions: [...positions].reverse() }],
        collapsedMarkers: [...line.collapsedMarkers].reverse(),
      },
    ],
    [
      region,
      {
        ...region,
        to: positions[4],
        disconnectedRegions: [
          {
            ...region.disconnectedRegions[0],
            controllingPlayer: 2,
            spaces: [...positions].reverse(),
          },
        ],
      },
    ],
  ])('matches reordered geometry without relying on its first coordinate %#', (a, b) => {
    const engine = new AIEngine() as any;
    expect(engine.findMatchingValidMove(b, [a])).toBe(a);
    expect(moveMatchKey(a as any)).toBe(moveMatchKey(b as any));
  });
});
