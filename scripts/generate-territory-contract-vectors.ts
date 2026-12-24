/**
 * Run with node --import tsx scripts/generate-territory-contract-vectors.ts.
 * Keep each R145 payment as its own input, including the preceding claim in
 * history. The historic malformed cases live in rejected_territory.reference.json.
 */
import assert from 'node:assert/strict';
import { runGenerator, writeBundles, type BundleUpdates } from './contractVectorBundles';
import { createInitialGameState } from '../src/shared/engine/initialState';
import { createContractTestVector, type ContractTestVector } from '../src/shared/engine/contracts';
import { getValidMoves, processTurn } from '../src/shared/engine/orchestration/turnOrchestrator';
import {
  positionToString,
  type BoardType,
  type GameState,
  type Move,
  type Position,
} from '../src/shared/types/game';

function addStack(board: GameState['board'], position: Position, player: number, height = 1) {
  board.stacks.set(positionToString(position), {
    position,
    rings: Array(height).fill(player),
    controllingPlayer: player,
    stackHeight: height,
    capHeight: height,
  });
}

function addMarker(board: GameState['board'], position: Position, player: number) {
  board.markers.set(positionToString(position), { position, player, type: 'regular' });
}

const generated = '2026-12-16T06:15:00.000Z';

function position(board: BoardType, x: number, y: number): Position {
  return board.startsWith('hex') ? { x, y, z: -x - y } : { x, y };
}

function initial(id: string, board: BoardType, seats = 2): GameState {
  const state = createInitialGameState(
    id,
    board,
    Array.from({ length: seats }, (_, i) => i + 1).map((playerNumber) => ({
      id: 'player-' + playerNumber,
      username: 'Player ' + playerNumber,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: 600,
      ringsInHand: 0,
      eliminatedRings: 0,
      territorySpaces: 0,
    })),
    { initialTime: 600, increment: 0, type: 'blitz' },
    false,
    1
  );
  state.currentPhase = 'territory_processing';
  state.gameStatus = 'active';
  return state;
}

function advance(
  state: GameState,
  target: Position,
  type: Move['type'],
  id: string,
  description: string,
  sequence?: string
) {
  const choices = getValidMoves(state);
  const option =
    !choices.length &&
    ((type === 'no_line_action' && state.currentPhase === 'line_processing') ||
      (type === 'no_territory_action' && state.currentPhase === 'territory_processing'))
      ? { type, player: state.currentPlayer, to: target }
      : choices.find((m) => m.type === type && positionToString(m.to) === positionToString(target));
  assert(option, 'Missing legal option for ' + id);
  const move = {
    ...option,
    id,
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: state.moveHistory.length + 1,
  };
  const result = processTurn(state, move);
  const vector = createContractTestVector(state, move, result.nextState, {
    description,
    tags: ['territory', 'explicit_payment', ...(sequence ? ['sequence:' + sequence] : [])],
  });
  vector.id = id;
  vector.createdAt = generated;
  vector.category = 'territory';
  vector.expectedOutput.status = result.status;
  const next = { ...result.nextState, moveHistory: [...state.moveHistory, move] };
  return { vector, next };
}

/** One enemy ring per island. P1 pays a two-ring cap first, then one ring. */
function islands(board: BoardType, count: 1 | 2, name: string) {
  const hex = board.startsWith('hex');
  const state = initial(name, board);
  const b = state.board;
  const pos = (x: number, y: number) => position(board, x, y);
  const r = (b.size - 1) / (hex ? 2 : 1);
  const targets = hex ? [pos(r, 0), pos(-r, 0)] : [pos(r, r), pos(0, 0)];
  const guards = hex
    ? [
        [pos(r - 1, 0), pos(r - 1, 1), pos(r, -1)],
        [pos(1 - r, 0), pos(1 - r, -1), pos(-r, 1)],
      ]
    : [
        [pos(r - 1, r), pos(r, r - 1)],
        [pos(1, 0), pos(0, 1)],
      ];
  for (let i = 0; i < count; i++) {
    addStack(b, targets[i], 2);
    for (const cell of guards[i]) addMarker(b, cell, 2);
    addStack(b, pos(1, i + 1), 1, 2 - i);
  }
  addStack(b, pos(2, 1), 2);
  for (const p of state.players) p.ringsInHand -= count + 1;
  return { state, targets, pos };
}

function claims(board: BoardType, count: 1 | 2): ContractTestVector[] {
  const hex = board.startsWith('hex');
  const prefix = board === 'square8' ? 'square' : board === 'hexagonal' ? 'hex' : board;
  const name =
    'territory.' + prefix + (count === 1 ? '_region_then_elim' : '_two_regions_then_elim');
  const { state: begin, targets, pos } = islands(board, count, name);
  let state = begin;
  const output: ContractTestVector[] = [];
  for (let i = 0; i < count; i++) {
    const step = name + '.step';
    const claim = advance(
      state,
      targets[i],
      'choose_territory_option',
      step + (2 * i + 1) + (count === 1 ? '_region' : i === 0 ? '_regionB' : '_regionA'),
      'Claim the isolated corner and its opponent-colored border.',
      name
    );
    assert.equal(claim.next.players[0].territorySpaces, (hex ? 4 : 3) * (i + 1));
    assert.equal(claim.next.players[0].eliminatedRings, i === 0 ? 1 : 4);
    assert.equal(claim.next.currentPlayer, 1);
    const paid = advance(
      claim.next,
      pos(1, i + 1),
      'eliminate_rings_from_stack',
      step + (2 * i + 2) + '_elim',
      'Pay the entire outside cap before any further claim.',
      name
    );
    assert.equal(paid.next.players[0].eliminatedRings, i === 0 ? 3 : 5);
    assert.equal(paid.next.currentPlayer, i + 1 === count ? 2 : 1);
    output.push(claim.vector, paid.vector);
    state = paid.next;
  }
  return output;
}

/** R123 then R145. A line costs one ring, each region costs an outside cap. */
function multiRegion(board: BoardType): ContractTestVector[] {
  const hex = board.startsWith('hex');
  const label = board === 'hexagonal' ? 'hex' : board;
  const prefix = 'multi_phase.line_then_multi_region_territory.' + label;
  const sequence = 'turn.line_then_territory.multi_region.' + label;
  const { state, targets, pos } = islands(board, 2, prefix);
  state.currentPhase = 'line_processing';
  const expense = hex ? pos(0, -2) : pos(3, 2);
  addStack(state.board, expense, 1);
  state.players[0].ringsInHand--;
  const row = Array.from({ length: 4 }, (_, i) => (hex ? pos(i - 2, 0) : pos(i + 2, 4)));
  for (const cell of row) addMarker(state.board, cell, 1);
  const steps: [string, Move['type'], Position, number, number][] = [
    ['step1_line', 'process_line', row[0], 0, 4],
    ['step1_line.payment', 'eliminate_rings_from_stack', expense, 1, 4],
    ['step1_line.receipt', 'no_line_action', pos(0, 0), 1, 4],
    ['step2_regionB', 'choose_territory_option', targets[0], 2, hex ? 8 : 7],
    ['step2_regionB.payment', 'eliminate_rings_from_stack', pos(1, 1), 4, hex ? 8 : 7],
    ['step3_regionA', 'choose_territory_option', targets[1], 5, hex ? 12 : 10],
    ['step3_regionA.payment', 'eliminate_rings_from_stack', pos(1, 2), 6, hex ? 12 : 10],
  ];
  let current = state;
  return steps.map(([name, type, target, eliminations, territory], i) => {
    const { next, vector } = advance(
      current,
      target,
      type,
      prefix + '.' + name,
      'Line and two regions on ' + board + ', action ' + (i + 1) + ' (' + type + ')',
      sequence
    );
    assert.equal(next.players[0].eliminatedRings, eliminations);
    assert.equal(next.players[0].territorySpaces, territory);
    assert.equal(next.currentPlayer, i === steps.length - 1 ? 2 : 1);
    vector.category =
      current.currentPhase === 'line_processing' ? 'line_processing' : 'territory_processing';
    vector.tags.push('multi_phase', 'line_processing', 'territory_processing');
    vector.expectedOutput.assertions.player1TerritorySpaces = territory;
    current = next;
    return vector;
  });
}

export function blockedCap(board: BoardType, id: string, height = 1): ContractTestVector {
  const state = initial(id, board);
  state.currentPhase = 'forced_elimination';
  const b = state.board;
  const hex = board.startsWith('hex');
  const center = hex ? 0 : 3;
  const pos = (x: number, y: number) => position(board, x, y);
  const blocked = pos(center, center);
  addStack(b, blocked, 1, height);
  addStack(b, pos(0, 3), 2);
  const outside = b.stacks.get(positionToString(pos(0, 3)))!;
  outside.rings.push(1);
  outside.stackHeight++;
  const removed = state.players[0].ringsInHand - height - 1;
  state.players[0].ringsInHand = 0;
  state.players[1].ringsInHand--;
  state.players[1].eliminatedRings = removed;
  b.eliminatedRings = { 1: removed, 2: 0 };
  state.totalRingsEliminated = removed;
  for (const x of [-1, 0, 1])
    for (const y of [-1, 0, 1]) {
      if ((x || y) && (!hex || Math.abs(x + y) < 2))
        b.collapsedSpaces.set(positionToString(pos(x + center, y + center)), 2);
    }
  state.players[1].territorySpaces = b.collapsedSpaces.size;
  const { vector, next } = advance(
    state,
    blocked,
    'forced_elimination',
    id,
    'Only the trapped stack can pay forced elimination.'
  );
  assert.equal(next.players[0].eliminatedRings, height);
  assert.equal(next.currentPlayer, 2);
  vector.tags = ['forced_elimination', 'anm'];
  if (id.startsWith('forced_elimination.')) vector.category = 'edge_case';
  return vector;
}

function nearVictory(): ContractTestVector[] {
  const name = 'near_victory_territory.process.multi_cell_region';
  const s = initial(name, 'square8');
  for (let i = 33; i < 64; i++)
    s.board.collapsedSpaces.set(positionToString({ x: i % 8, y: Math.floor(i / 8) }), 1);
  s.players[0].territorySpaces = 31;
  for (const [x, y] of [
    [2, 0],
    [0, 1],
    [1, 1],
  ])
    addMarker(s.board, { x, y }, 1);
  for (const [x, y, p] of [
    [3, 1, 1],
    [6, 1, 2],
    [7, 2, 1],
  ]) {
    addStack(s.board, { x, y }, p);
    s.players[p - 1].ringsInHand--;
  }
  const claim = advance(
    s,
    { x: 0, y: 0 },
    'choose_territory_option',
    name,
    'Two enclosed cells and three border markers carry P1 from 31 to 36. Payment is still due.',
    name
  );
  assert.equal(claim.next.gameStatus, 'active');
  assert.equal(claim.next.players[0].territorySpaces, 36);
  const pay = advance(
    claim.next,
    { x: 3, y: 1 },
    'eliminate_rings_from_stack',
    name + '.payment',
    'P1 wins by territory only after paying for the claim.',
    name
  );
  assert.equal(pay.next.winner, 1);
  const pair = [claim.vector, pay.vector];
  for (const v of pair) {
    v.category = 'victory';
    v.tags.push('near_victory', 'territory_control');
  }
  return pair;
}

/** Freeze every action between three forced payments. The fourth seat can still move. */
function blockedRotation(): ContractTestVector[] {
  const name = 'forced_elimination.monotone_chain';
  let state = initial(name, 'square8', 4);
  state.currentPhase = 'ring_placement';
  const cells = [
    { x: 0, y: 0 },
    { x: 7, y: 0 },
    { x: 0, y: 7 },
    { x: 7, y: 7 },
  ];
  for (const p of state.players) {
    const height = p.playerNumber === 4 ? 1 : 8;
    addStack(state.board, cells[p.playerNumber - 1], p.playerNumber, height);
    p.ringsInHand -= 10 + height;
    p.eliminatedRings = 10;
    state.board.eliminatedRings[p.playerNumber] = 10;
  }
  state.totalRingsEliminated = 40;
  const output: ContractTestVector[] = [];
  for (const [i, label] of ['step1', 'step2', 'final'].entries()) {
    const id = name + '.' + label + '.square8';
    for (const type of [
      'no_placement_action',
      'no_movement_action',
      'no_line_action',
      'forced_elimination',
    ] as const) {
      const paid = type === 'forced_elimination';
      const { vector, next } = advance(
        state,
        paid ? cells[i] : cells[0],
        type,
        paid ? id : id + '.' + type,
        'Seat ' +
          (i + 1) +
          ' has an eight-ring stack, no landing and no reserves. Record ' +
          type +
          '.'
      );
      vector.tags = ['forced_elimination', 'blocked_rotation', 'orchestrator'];
      vector.category = 'edge_case';
      assert.equal(next.totalRingsEliminated, 40 + 8 * (i + Number(paid)));
      assert.equal(next.currentPlayer, i + 1 + Number(paid));
      output.push(vector);
      state = next;
    }
  }
  // Seat 4 is the last with rings, and still needs three rounds (R172).
  assert.equal(state.winner, undefined);
  return output;
}

function trappedHex(): ContractTestVector {
  const id = 'hex_edge_case.forced_elim_3p.hexagonal';
  const state = initial(id, 'hexagonal', 3);
  state.currentPhase = 'forced_elimination';
  const b = state.board;
  const pos = (x: number, y: number) => position('hexagonal', x, y);
  addStack(b, pos(0, 0), 1, 13);
  addStack(b, pos(1, 1), 2);
  addStack(b, pos(1, -1), 3);
  state.players[0].ringsInHand = 0;
  state.players[1].ringsInHand--;
  state.players[2].ringsInHand--;
  state.players[1].eliminatedRings = 83;
  b.eliminatedRings = { 1: 83, 2: 0, 3: 0 };
  state.totalRingsEliminated = 83;
  const { next, vector } = advance(
    state,
    pos(0, 0),
    'forced_elimination',
    id,
    'Thirteen rings cannot move from the center of a radius-twelve board.'
  );
  assert.equal(next.currentPlayer, 2);
  assert.equal(next.players[0].eliminatedRings, 13);
  vector.tags = ['forced_elimination', 'orchestrator', '3p', 'hex'];
  vector.category = 'edge_case';
  return vector;
}

function noStack(): ContractTestVector {
  const id = 'forced_elimination.territory_no_host_fe.square8';
  const { state, pos } = islands('square8', 1, id);
  state.board.stacks.delete('1,1');
  state.players[0].ringsInHand += 2;
  const { next, vector } = advance(
    state,
    pos(0, 0),
    'no_territory_action',
    id,
    'No controlled stack outside the region. Rings in hand cannot pay its cost.'
  );
  assert.equal(next.currentPlayer, 2);
  assert.equal(next.players[0].ringsInHand, 18);
  assert.equal(next.board.collapsedSpaces.size, 0);
  vector.tags = ['territory', 'orchestrator', 'no_stack'];
  vector.category = 'territory_processing';
  return vector;
}

function cornerPair(
  board: BoardType,
  id: string,
  height = 1,
  nearWin = false
): ContractTestVector[] {
  const { state, targets, pos } = islands(board, 1, id);
  const b = state.board;
  addStack(b, pos(1, 1), 1, height);
  state.players[0].ringsInHand += 2 - height;
  if (nearWin) {
    // 178 + the corner and its two borders = 181 out of 361.
    for (let i = 0; i < 178; i++)
      b.collapsedSpaces.set(positionToString(pos(i % 19, 8 + Math.floor(i / 19))), 1);
    state.players[0].territorySpaces = 178;
  }
  const claim = advance(
    state,
    targets[0],
    'choose_territory_option',
    id,
    nearWin
      ? 'The corner takes P1 one point above half the board. Payment remains due.'
      : 'Process an isolated corner with an outside cap of height ' + height + '.',
    id
  );
  assert.equal(claim.next.gameStatus, 'active');
  assert.equal(claim.next.currentPlayer, 1);
  assert.equal(
    claim.next.players[0].territorySpaces,
    nearWin ? 181 : board.startsWith('hex') ? 4 : 3
  );
  const cost = advance(
    claim.next,
    pos(1, 1),
    'eliminate_rings_from_stack',
    id + '.payment',
    'Pay the whole outside cap before victory or rotation.',
    id
  );
  assert.equal(cost.next.players[0].eliminatedRings, height + 1);
  if (nearWin) assert.equal(cost.next.winner, 1);
  else assert.equal(cost.next.currentPlayer, 2);
  const pair = [claim.vector, cost.vector];
  for (const v of pair) {
    v.category = 'territory_processing';
    v.tags.push('orchestrator', 'corner_pair');
  }
  return pair;
}

export function twoCellPair(): ContractTestVector[] {
  const id = 'territory_processing.mizw0rb1.wpbd';
  const s = initial(id, 'square8');
  for (const [x, y] of [
    [2, 0],
    [0, 1],
    [1, 1],
  ])
    addMarker(s.board, { x, y }, 1);
  for (const [x, y, p] of [
    [3, 1, 1],
    [6, 1, 2],
    [7, 2, 1],
  ]) {
    addStack(s.board, { x, y }, p);
    s.players[p - 1].ringsInHand--;
  }
  const claim = advance(
    s,
    { x: 0, y: 0 },
    'choose_territory_option',
    id,
    'Collapse two cells and three border markers.',
    id
  );
  assert.equal(claim.next.players[0].territorySpaces, 5);
  const cost = advance(
    claim.next,
    { x: 3, y: 1 },
    'eliminate_rings_from_stack',
    id + '.payment',
    'Only the selected single ring is removed.',
    id
  );
  assert.equal(cost.next.players[0].eliminatedRings, 1);
  assert.equal(cost.next.currentPlayer, 2);
  const pair = [claim.vector, cost.vector];
  for (const v of pair) {
    v.category = 'territory_processing';
    v.tags.push('orchestrator', 'two_cell');
  }
  return pair;
}

// R171. Build up to the real minimum without injecting territory at the end.
function captureVictory(board: BoardType): ContractTestVector[] {
  const hex = board.startsWith('hex');
  const id =
    'multi_phase.full_sequence_with_territory' +
    (board === 'square8' ? '' : '_' + (board === 'hexagonal' ? 'hex' : board));
  const sequence = 'turn.line_then_territory.' + (board === 'hexagonal' ? 'hex' : board);
  let state = initial(id, board);
  const b = state.board;
  const r = (b.size - 1) / (hex ? 2 : 1);
  const pos = (x: number, y: number) => position(board, x, y);
  const mid = hex ? pos(0, 0) : pos(2, 3);
  const landing = pos(mid.x + 2, mid.y);
  const corner = hex ? pos(-r, 0) : pos(0, 0);
  for (const [offset, seat] of [
    [-2, 1],
    [-1, 2],
    [1, 2],
  ]) {
    addStack(b, pos(mid.x + offset, mid.y), seat);
    state.players[seat - 1].ringsInHand--;
  }
  for (let i = 1; i < 4; i++) addMarker(b, pos(mid.x, mid.y - i), 1);
  addStack(b, corner, 2);
  state.players[1].ringsInHand--;
  for (const cell of hex ? [pos(1 - r, 0), pos(1 - r, -1), pos(-r, 1)] : [pos(1, 0), pos(0, 1)])
    addMarker(b, cell, 2);
  const cost = hex ? pos(-1, -2) : pos(6, 2);
  addStack(b, cost, 1, 2);
  state.players[0].ringsInHand -= 2;
  const goal = state.territoryVictoryMinimum!;
  const previous = goal - (hex ? 8 : 7);
  for (let y = r; y >= (hex ? -r : 0) && b.collapsedSpaces.size < previous; y--) {
    for (let x = hex ? -r : 0; x <= r && b.collapsedSpaces.size < previous; x++) {
      if (hex && Math.abs(x + y) > r) continue;
      const key = positionToString(pos(x, y));
      if (
        b.stacks.has(key) ||
        b.markers.has(key) ||
        key === positionToString(mid) ||
        key === positionToString(landing)
      )
        continue;
      b.collapsedSpaces.set(key, 1);
    }
  }
  state.players[0].territorySpaces = previous;
  state.currentPhase = 'movement';
  const output: ContractTestVector[] = [];
  const steps: [Move['type'], Position][] = [
    ['overtaking_capture', mid],
    ['continue_capture_segment', landing],
    ['process_line', hex ? mid : pos(mid.x, mid.y - 3)],
    ['eliminate_rings_from_stack', landing],
    ['no_line_action', pos(0, 0)],
    ['choose_territory_option', corner],
    ['eliminate_rings_from_stack', cost],
  ];
  for (const [i, [type, target]] of steps.entries()) {
    const { next, vector } = advance(
      state,
      target,
      type,
      i === 0 ? id : id + '.0' + (i + 1) + '_' + type,
      'Capture chain, exact line and corner on ' +
        board +
        ', action ' +
        (i + 1) +
        ': ' +
        type +
        '.',
      sequence
    );
    assert.equal(
      next.players[0].territorySpaces,
      previous + (i >= 2 ? 4 : 0) + (i >= 5 ? (hex ? 4 : 3) : 0)
    );
    assert.equal(next.players[0].eliminatedRings, [0, 0, 0, 1, 1, 2, 4][i]);
    assert.equal(next.gameStatus, i === 6 ? 'completed' : 'active');
    assert.equal(next.winner, i === 6 ? 1 : undefined);
    vector.tags = ['capture_to_victory', 'sequence:' + sequence];
    vector.category =
      i === 0
        ? 'capture'
        : i === 1
          ? 'chain_capture'
          : i <= 4
            ? 'line_processing'
            : 'territory_processing';
    output.push(vector);
    state = next;
  }
  return output;
}

/** R201: no reserve or control is insufficient to declare permanent elimination. */
function rotation(buried: boolean): ContractTestVector[] {
  const id =
    'forced_elimination.rotation.' + (buried ? 'retain_buried' : 'skip_eliminated') + '.square8';
  let state = initial(id, 'square8', 3);
  state.currentPhase = 'ring_placement';
  const b = state.board;
  state.players[1].ringsInHand = 0;
  const gone = buried ? 17 : 18;
  b.eliminatedRings = { 1: 0, 2: gone, 3: 0 };
  state.totalRingsEliminated = gone;
  state.players[0].eliminatedRings = 9;
  state.players[2].eliminatedRings = gone - 9;
  if (buried) {
    b.stacks.set('7,6', {
      position: { x: 7, y: 6 },
      rings: [3, 2],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 3,
    });
    state.players[2].ringsInHand--;
  }
  const output: ContractTestVector[] = [];
  for (const [i, type] of (
    ['place_ring', 'move_stack', 'no_line_action', 'no_territory_action'] as const
  ).entries()) {
    const { next, vector } = advance(
      state,
      { x: i === 1 ? 1 : 0, y: 0 },
      type,
      i === 0 ? id : id + '.' + (i + 1) + '_' + type,
      (buried
        ? 'A buried ring keeps P2 in rotation.'
        : 'P2 has no rings anywhere. Skip the seat at rotation.') +
        ' Record ' +
        type +
        '.'
    );
    assert.equal(next.currentPlayer, i === 3 ? (buried ? 2 : 3) : 1);
    assert.equal(next.gameStatus, 'active');
    assert.equal(next.players[0].ringsInHand, 17);
    vector.tags = ['edge_case', 'orchestrator', 'rotation', 'sequence:' + id];
    vector.category = 'edge_case';
    output.push(vector);
    state = next;
  }
  return output;
}

export function buildTerritoryBundles(): BundleUpdates {
  const territory = [
    blockedCap('square8', 'territory.forced_elimination.simple_square8'),
    blockedCap('hexagonal', 'territory.forced_elimination.simple_hexagonal'),
    ...claims('square8', 1),
    ...claims('hexagonal', 1),
    ...claims('square8', 2),
    ...claims('square19', 2),
    ...claims('hex8', 2),
    ...claims('hexagonal', 2),
  ];
  return {
    territory,
    multi_phase_turn: (['square8', 'square19', 'hex8', 'hexagonal'] as const).flatMap((board) => [
      ...multiRegion(board),
      ...captureVictory(board),
    ]),
    near_victory_territory: nearVictory(),
    forced_elimination: [
      ...rotation(false),
      ...rotation(true),
      blockedCap('hexagonal', 'forced_elimination.anm_guard.hexagonal', 2),
      ...blockedRotation(),
      ...cornerPair('square8', 'forced_elimination.territory_explicit.square8', 3),
      noStack(),
    ],
    hex_edge_cases: [
      ...cornerPair('hexagonal', 'hex_edge_case.corner_region.case1.hexagonal'),
      trappedHex(),
    ],
    territory_line_endgame: [
      ...cornerPair('square19', 'territory_line.single_point_swing.square19', 2, true),
      ...cornerPair('square8', 'territory_line.decision_auto_exit.square8'),
    ],
    territory_processing: twoCellPair(),
  };
}

export async function updateBundles(dir: string) {
  return writeBundles(dir, buildTerritoryBundles());
}
if (require.main === module) runGenerator(buildTerritoryBundles);
