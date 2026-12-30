import { getLineDirections } from '../../shared/engine/aggregates/LineAggregate';
import { getEffectiveLineLengthThreshold } from '../../shared/engine/rulesConfig';
import { coordinateOn } from '../../shared/engine/joinedEdges';
import type { BoardDecisionHighlightsViewModel } from './gameViewModels';
import { positionlessMoveLabel } from '../utils/moveTypeLabels';
import { positionKeys } from '../../shared/engine/positionKeys';
import { getPathOnBoard } from '../../shared/engine/core';
import { formatPosition, type MoveNotationOptions } from '../../shared/engine/notation';
import { hasBoardCoordinates, isValidPosition } from '../../shared/engine/validators/utils';
import {
  BOARD_CONFIGS,
  positionToString,
  stringToPosition,
  type BoardState,
  type Move,
  type Position,
} from '../../shared/types/game';

// The room history can describe a payment without constructing a replay move.
export type PaymentMove = Pick<
  Move,
  | 'type'
  | 'player'
  | 'from'
  | 'to'
  | 'eliminatedRings'
  | 'eliminationFromStack'
  | 'eliminationContext'
  | 'extractionStacks'
  | 'recoveryMode'
  | 'recoveryOption'
  | 'collapsePositions'
>;

// Only a full-cap payment can use the old cap height when a history
// omits the cost. A line or recovery can cost one ring from a taller stack.
export function recordedRingCost(
  move: PaymentMove,
  options?: MoveNotationOptions
): number | undefined {
  const context = move.type === 'forced_elimination' ? 'forced' : move.eliminationContext;
  const fullCap = context === 'forced' || context === 'territory';
  const cost = move.eliminatedRings;
  const source = move.eliminationFromStack;
  if (
    cost != null &&
    (!Array.isArray(cost) || cost.length !== 1 || cost[0]?.player !== move.player)
  ) {
    return undefined;
  }
  if ((context === 'line' || context === 'recovery') && cost && cost[0].count !== 1)
    return undefined;
  if (
    source != null &&
    (!move.to ||
      !source.position ||
      !positionKeys(move.to, options?.boardType ?? 'square8').includes(
        positionToString(source.position)
      ) ||
      !Number.isSafeInteger(source.capHeight) ||
      source.capHeight < 1 ||
      !Number.isSafeInteger(source.totalHeight) ||
      source.totalHeight < source.capHeight ||
      (fullCap && cost && cost[0].count !== source.capHeight))
  ) {
    return undefined;
  }
  const count = cost ? cost[0].count : fullCap ? source?.capHeight : undefined;
  return count !== undefined && Number.isSafeInteger(count) && count > 0 ? count : undefined;
}

// The rendered hex grid uses cube keys. Travel can be recorded as an
// axial pair, but an explicit third coordinate must agree with the pair.
function historyPosition(
  pos: Position | undefined,
  options?: MoveNotationOptions,
  allowAxial = false
): Position | undefined {
  const board = options?.boardType ?? 'square8';
  const size = options?.boardSizeOverride ?? BOARD_CONFIGS[board]?.size;
  if (
    allowAxial &&
    (board === 'hex8' || board === 'hexagonal') &&
    pos &&
    pos.z == null &&
    Number.isInteger(pos.x) &&
    Number.isInteger(pos.y)
  ) {
    pos = { ...pos, z: -pos.x - pos.y };
  }
  return size && hasBoardCoordinates(pos, board) && isValidPosition(pos, board, size)
    ? pos
    : undefined;
}

function historyCell(pos: Position | undefined, options?: MoveNotationOptions): string {
  const cell = historyPosition(pos, options);
  return cell ? formatPosition(cell, options) : '';
}

export function recordedMoveCell(pos: Position | undefined, options?: MoveNotationOptions): string {
  const cell = historyPosition(pos, options, true);
  return cell ? formatPosition(cell, options) : '';
}

// The room list can carry unparsed positions, including z: null.
// A valid direction is still insufficient unless its ray reaches the landing.
function squareVector(value: unknown): value is Position {
  return hasBoardCoordinates(value as Position | undefined, 'square8');
}

export function viaCell(
  move: { type: string; from?: unknown; to?: unknown; direction?: unknown },
  joined: boolean
): Position | undefined {
  if (!joined || move.type !== 'move_stack') return undefined;
  const { from, to, direction } = move;
  const size = BOARD_CONFIGS.square8.size;
  if (
    !squareVector(from) ||
    !squareVector(to) ||
    !squareVector(direction) ||
    !isValidPosition(from, 'square8', size) ||
    !isValidPosition(to, 'square8', size)
  )
    return undefined;
  try {
    const route = getPathOnBoard({ edges: 'joined' }, from, to, direction);
    return route.length > 2 ? route[1] : undefined;
  } catch {
    // An incomplete recording cannot establish which path was taken.
    return undefined;
  }
}

// The log is newest first. Each jump needs its own source even if the
// previous landing has already scrolled out of view.
export function describeRecordedTravel(move: Move, options?: MoveNotationOptions, joined = false) {
  const chain = move.type === 'continue_capture_segment';
  const capture = chain || move.type === 'overtaking_capture';
  const cell = (pos?: Position) => recordedMoveCell(pos, options);
  const from = cell(move.from);
  const to = cell(move.to);
  const over = capture && cell(move.captureTarget);
  const via = cell(viaCell(move, joined));
  const path = [
    chain ? 'continued capture' : capture ? 'capture' : 'moved',
    from && 'from ' + from,
    via && 'via ' + via,
    over && over !== from && over !== to && 'over ' + over,
    to && 'to ' + to,
  ];
  const count = capture && move.overtakenRings?.length;
  if (count) path.push('x' + count);
  if (move.leaves === 'top' || move.leaves === 'bottom')
    path.push('· left the ' + move.leaves + ' ring behind');
  return path.filter(Boolean).join(' ');
}

// A recovery can offer the same path with several ways to pay. Use only
// the one stack actually recorded, never a default or a list of alternatives.
function recoveryPayer(move: PaymentMove, options?: MoveNotationOptions) {
  const stacks = move.extractionStacks;
  if (move.recoveryOption === 2 || !Array.isArray(stacks) || stacks.length !== 1) return null;
  const key = stacks[0];
  if (typeof key !== 'string') return null;
  const position = stringToPosition(key);
  if (positionToString(position) !== key) return null;
  const name = historyCell(position, options);
  return name ? { key, name } : null;
}

type LineSelection = { cells: Position[]; names: string[] };

// One recovery slide can complete several lines with the same payer.
// Show only the recorded choice, never a line inferred from the slide.
function recoveryLine(
  move: PaymentMove,
  to: string,
  options?: MoveNotationOptions
): LineSelection | null {
  const cells = move.collapsePositions;
  if (
    !to ||
    (move.recoveryMode ?? 'line') !== 'line' ||
    (move.recoveryOption !== 1 && move.recoveryOption !== 2) ||
    !Array.isArray(cells) ||
    cells.length < 3
  )
    return null;
  const names = Array.from(cells, (cell) => historyCell(cell, options));
  if (
    !names.includes(to) ||
    names.includes('') ||
    new Set(names).size !== cells.length ||
    !isMarkerRun(cells, options)
  )
    return null;
  // R112 allows a longer paid line. A free segment can never exceed the
  // two-player threshold, even when the recording omits the seat count.
  if (
    move.recoveryOption === 2 &&
    cells.length > getEffectiveLineLengthThreshold(options?.boardType ?? 'square8', 2)
  )
    return null;
  return { cells, names };
}

type ChoiceFormat = 'sentence' | 'second-person' | 'compact';

// Resolve costs once for the compact move list, game log and review.
// The caller supplies the player's name or seat at that step.
export function describeRecordedPayment(
  move: PaymentMove,
  notationOptions?: MoveNotationOptions,
  format: ChoiceFormat = 'sentence'
): string | null {
  switch (move.type) {
    case 'eliminate_rings_from_stack':
    case 'forced_elimination': {
      const context = move.type === 'forced_elimination' ? 'forced' : move.eliminationContext;
      const count = recordedRingCost(move, notationOptions);
      const target = historyCell(move.to, notationOptions);
      const where = target ? ` from ${target}` : '';
      const rings = count ? `${count} ring${count === 1 ? '' : 's'}` : '';
      if (format === 'compact') {
        const stack = target || '?';
        if (context !== 'forced') return `${stack} · Remove ${rings || 'rings'}`;
        return rings ? `${stack} · Forced loss of ${rings}` : `${stack} · Forced cap loss`;
      }
      if (context === 'forced') {
        const verb = format === 'second-person' ? 'were' : 'was';
        return `${verb} blocked and had to remove ${rings || 'a cap'}${where}`;
      }
      const reason =
        context === 'line'
          ? ' to score a line'
          : context === 'territory' || context === 'recovery'
            ? ' to claim territory'
            : '';
      const buried = context === 'recovery' ? 'buried ' : '';
      const payment = count ? `${count} ${buried}ring${count === 1 ? '' : 's'}` : `${buried}rings`;
      return `gave up ${payment}${where}${reason}`;
    }
    case 'recovery_slide': {
      const from = historyCell(move.from, notationOptions);
      const to = historyCell(move.to, notationOptions);
      const strike = move.recoveryMode === 'stack_strike';
      const payer = recoveryPayer(move, notationOptions)?.name;
      const line = formatCellRun(recoveryLine(move, to, notationOptions), notationOptions);
      const free = move.recoveryOption === 2 && (move.recoveryMode ?? 'line') === 'line';
      if (format === 'compact') {
        const route = from ? `${from}→${to || '?'}` : to || '?';
        const action = strike ? `Strike ${route}` : `↻${route}`;
        if (free) return action + ' · Free segment' + (line ? ' ' + line : '');
        const selected = line ? action + ' · Line ' + line : action;
        return payer ? `${selected} · Pay 1 from ${payer}` : selected;
      }
      if (!from || !to) return 'used recovery';
      const action = strike
        ? `sacrificed the marker on ${from} to strike the stack on ${to}`
        : `slid a marker from ${from} to ${to} for recovery`;
      if (free && line) return `${action} and chose the free segment ${line}`;
      const selected = line
        ? action + (payer ? ', chose the line ' : ' and chose the line ') + line
        : action;
      return payer ? `${selected} and gave up 1 buried ring from ${payer}` : selected;
    }
    default:
      return null;
  }
}

// The log can lack the player count and edge setting. Accept the shortest
// multiplayer line and possible joined edges, but never label a gap or bend.
// Like replay, use the set of cells, regardless of the order they arrived in.
function isMarkerRun(cells: Position[], options?: MoveNotationOptions): boolean {
  const board = options?.boardType ?? 'square8';
  const size = options?.boardSizeOverride ?? BOARD_CONFIGS[board]?.size;
  if (!size || cells.length > size || cells.length < getEffectiveLineLengthThreshold(board, 3))
    return false;
  const coord = coordinateOn(
    board === 'square8' && size === BOARD_CONFIGS.square8.size ? { edges: 'joined' } : {}
  );
  const key = (x: number, y: number) => x + ',' + y;
  const members = new Set(cells.map(({ x, y }) => key(x, y)));
  return getLineDirections(board).some(({ x: dx, y: dy }) =>
    cells.some(({ x, y }) =>
      cells.every((_, i) => members.has(key(coord(x + i * dx), coord(y + i * dy))))
    )
  );
}

// Two intersecting lines can share move.to. An exact line records its
// geometry in formedLines. An overlength choice needs the actual collapse.
type LineMove = Pick<Move, 'type' | 'player' | 'formedLines' | 'collapsedMarkers'>;
function lineSelection(move: LineMove, options?: MoveNotationOptions): LineSelection | null {
  const whole = move.type === 'process_line';
  const lines = move.formedLines;
  const cells = move.collapsedMarkers ?? (whole ? lines?.[0]?.positions : undefined);
  if (!Array.isArray(cells) || !cells.length) return null;
  if (whole && (!lines || cells.length !== lines[0]?.length)) return null;
  const names = Array.from(cells, (cell) => historyCell(cell, options));
  if (names.includes('') || new Set(names).size !== names.length || !isMarkerRun(cells, options))
    return null;

  if (lines != null) {
    const line = lines[0];
    if (
      !Array.isArray(lines) ||
      lines.length !== 1 ||
      line?.player !== move.player ||
      !Array.isArray(line.positions) ||
      line.length !== line.positions.length
    )
      return null;
    const members = new Set(Array.from(line.positions, (cell) => historyCell(cell, options)));
    if (
      members.has('') ||
      members.size !== line.length ||
      names.some((name) => !members.has(name)) ||
      !isMarkerRun(line.positions, options)
    )
      return null;
  }

  return { cells, names };
}

export function recordedLineCells(move: LineMove, options?: MoveNotationOptions): string | null {
  return formatCellRun(lineSelection(move, options), options);
}

function formatCellRun(
  selection: LineSelection | null,
  options?: MoveNotationOptions
): string | null {
  if (!selection) return null;
  const { cells, names } = selection;
  // Replay compares sets of cells. Compress only consecutive cells on a
  // straight line. For example, g6, h6, a6, b6 crosses a joined edge.
  const ordered = [...cells].sort((a, b) => a.x - b.x || a.y - b.y);
  const [start, next] = ordered;
  const dx = next.x - start.x;
  const dy = next.y - start.y;
  const dz = (next.z ?? 0) - (start.z ?? 0);
  if (
    Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) === 1 &&
    ordered.every((cell, i) => cell.x === start.x + i * dx && cell.y === start.y + i * dy)
  ) {
    return historyCell(start, options) + '–' + historyCell(ordered[ordered.length - 1], options);
  }
  return names.join(', ');
}

// Legacy territory actions can list losses from several seats. One bad
// entry makes the total unknown, even if the other entries are usable.
function territoryLosses(entries: Move['eliminatedRings']): number | undefined {
  if (!Array.isArray(entries)) return undefined;
  let total = 0;
  for (const entry of entries) {
    if (
      !Number.isInteger(entry?.player) ||
      entry.player < 1 ||
      entry.player > 4 ||
      !Number.isSafeInteger(entry.count) ||
      entry.count < 0
    )
      return undefined;
    total += entry.count;
  }
  return Number.isSafeInteger(total) ? total : undefined;
}

export function legacyTerritoryDetails(move: Move): string {
  const regions = move.claimedTerritory ?? move.disconnectedRegions;
  const total = territoryLosses(move.eliminatedRings);
  const parts: string[] = [];
  if (
    Array.isArray(regions) &&
    regions.length &&
    regions.every((region) => Array.isArray(region?.spaces))
  ) {
    parts.push(`${regions.length} region${regions.length === 1 ? '' : 's'}`);
  }
  if (total) parts.push(`${total} ring${total === 1 ? '' : 's'} eliminated`);
  return parts.length ? ` (${parts.join(', ')})` : '';
}

// The player choosing a region need not own its boundary. Report only
// the selected spaces, excluding extra markers scored or rings paid later.
type AreaMove = Partial<Pick<Move, 'to' | 'disconnectedRegions'>>;
function areaSelection(move: AreaMove, options?: MoveNotationOptions) {
  const regions = move.disconnectedRegions;
  if (!Array.isArray(regions) || regions.length !== 1) return null;
  const region = regions[0];
  if (
    region?.isDisconnected !== true ||
    !Number.isInteger(region.controllingPlayer) ||
    region.controllingPlayer < 1 ||
    region.controllingPlayer > 4 ||
    !Array.isArray(region.spaces) ||
    !region.spaces.length
  )
    return null;
  const anchor = historyCell(move.to, options);
  if (!anchor) return null;
  const cells = new Set(Array.from(region.spaces, (cell) => historyCell(cell, options)));
  if (cells.has('') || cells.size !== region.spaces.length || !cells.has(anchor)) return null;

  return { anchor, spaces: region.spaces };
}

export function recordedArea(
  move: AreaMove,
  options?: MoveNotationOptions,
  format: 'sentence' | 'compact' = 'sentence'
): string | null {
  const area = areaSelection(move, options);
  if (!area) return null;
  const { anchor, spaces } = area;
  const size = spaces.length;
  if (format === 'compact')
    return 'Territory · ' + anchor + ' (' + size + (size === 1 ? ' space)' : ' spaces)');
  return size === 1
    ? 'chose the single space ' + anchor
    : 'chose the ' + size + '-space area containing ' + anchor;
}

// Read the jump from the recording even if it took the last ring.
// Use the same cells for the sentence, the board and a subsequent pass.
export function reviewPath(move: Move, options: MoveNotationOptions) {
  const jump = move.type === 'overtaking_capture' || move.type === 'continue_capture_segment';
  const travel = jump || move.type === 'move_stack' || move.type === 'place_ring';
  const start = historyPosition(move.from, options, travel);
  const end = historyPosition(move.to, options, travel);
  const target = jump ? historyPosition(move.captureTarget, options, true) : undefined;
  const crossed =
    start && end && target && ![start, end].some((p) => p.x === target.x && p.y === target.y)
      ? target
      : undefined;
  return { start, end, crossed };
}

// On a pass the settled arrow still shows a stack's path, but not the
// cell it crossed. A fallback slide leaves a marker and has no stack
// arrow, so keep both endpoints without repeating its payment.
export function replayPassHighlights(
  moves: readonly Move[],
  board: BoardState
): BoardDecisionHighlightsViewModel | undefined {
  let i = moves.length - 1;
  while (i >= 0 && positionlessMoveLabel(moves[i].type) && moves[i].type !== 'swap_sides') i--;
  const last = moves[i];
  if (i === moves.length - 1 || !last?.from) return undefined;
  const { start, end, crossed } = reviewPath(last, { boardType: board.type });
  if (!start || !end) return undefined;
  if (crossed)
    return {
      choiceKind: 'other',
      highlights: [
        {
          positionKey: positionToString(crossed),
          intensity: 'secondary',
          reviewLabel: 'Last jump crossed this cell',
        },
      ],
    };

  if (last.type !== 'recovery_slide' || last.recoveryMode !== 'fallback') return undefined;
  const from = positionToString(start);
  const to = positionToString(end);
  const marker = board.markers.get(to);
  if (from === to || marker?.type !== 'regular' || marker.player !== last.player) return undefined;
  return {
    choiceKind: 'other',
    highlights: [
      { positionKey: from, intensity: 'secondary', reviewLabel: 'Last marker slide started here' },
      { positionKey: to, intensity: 'primary', reviewLabel: 'Last marker slide ended here' },
    ],
  };
}

// A recorded decision is never a live capture prompt. The board and
// caption must use the same selection, not the engine's representative.
export function reviewStepHighlights(
  move: Move | undefined,
  boardType: MoveNotationOptions['boardType'],
  joined = false
): BoardDecisionHighlightsViewModel | undefined {
  if (!move || !boardType || positionlessMoveLabel(move.type)) return undefined;
  const options = { boardType };
  const highlights: BoardDecisionHighlightsViewModel['highlights'] = [];
  let selected: Position[] | undefined;
  let selectedLabel = 'Move ended here';
  switch (move.type) {
    case 'process_line':
    case 'choose_line_option':
      selected = lineSelection(move, options)?.cells;
      selectedLabel = 'Selected line';
      break;
    case 'choose_territory_option':
      selected = areaSelection(move, options)?.spaces;
      selectedLabel = 'Selected area';
      break;
    default: {
      const { start, end, crossed } = reviewPath(move, options);
      if (start)
        highlights.push({
          positionKey: positionToString(start),
          intensity: 'secondary',
          reviewLabel: move.type === 'recovery_slide' ? 'Marker started here' : 'Move started here',
        });
      const via = viaCell(move, joined && boardType === 'square8');
      if (via && start && end)
        highlights.push({
          positionKey: positionToString(via),
          intensity: 'secondary',
          reviewLabel: 'Move passed through here',
        });
      if (move.type === 'place_ring') {
        // The resulting height also includes any rings already there.
        const count = move.placementCount;
        selectedLabel = 'Ring placement';
        if (count === 1 || count === 2 || count === 3)
          selectedLabel += `, ${count} ring${count === 1 ? '' : 's'} added`;
      }
      if (move.type === 'forced_elimination') selectedLabel = 'Forced ring removal';
      if (move.type === 'eliminate_rings_from_stack') selectedLabel = 'Ring payment';
      if (crossed)
        highlights.push({
          positionKey: positionToString(crossed),
          intensity: 'secondary',
          reviewLabel: 'Jumped over this cell',
        });
      if (move.type === 'recovery_slide') {
        const from = historyCell(start, options);
        const to = historyCell(end, options);
        const line = recoveryLine(move, to, options);
        selected = line?.cells;
        selectedLabel = line
          ? 'Selected line'
          : move.recoveryMode === 'stack_strike'
            ? 'Stack struck here'
            : 'Marker moved here';
        // A strike can be paid from the struck stack itself. Keep its
        // primary mark and add only a distinct, recorded payment.
        const payer = recoveryPayer(move, options);
        if (payer && from && to && payer.name !== from) {
          const payment = 'Buried ring taken here';
          if (payer.name === to && move.recoveryMode === 'stack_strike') {
            selectedLabel += '. ' + payment;
          } else if (payer.name !== to && !line?.names.includes(payer.name)) {
            highlights.push({
              positionKey: payer.key,
              intensity: 'secondary',
              reviewLabel: payment,
            });
          }
        }
      }
      if (!selected && end) selected = [end];
    }
  }
  for (const cell of selected ?? [])
    highlights.push({
      positionKey: positionToString(cell),
      intensity: 'primary',
      reviewLabel: selectedLabel,
    });
  return highlights.length ? { choiceKind: 'other', highlights } : undefined;
}

export function describeRecordedChoice(
  move: Move,
  options?: MoveNotationOptions,
  format: ChoiceFormat = 'sentence'
): string | null {
  if (move.type === 'choose_territory_option')
    return format === 'compact'
      ? '◼ ' + (recordedArea(move, options, format) ?? 'Territory')
      : recordedArea(move, options);
  if (move.type !== 'choose_line_option' && move.type !== 'process_line')
    return describeRecordedPayment(move, options, format);
  const cells = recordedLineCells(move, options);
  if (format === 'compact') return cells ? '━ Line ' + cells : '━ Line';
  if (!cells) return null;
  return move.type === 'process_line'
    ? 'selected the line ' + cells
    : 'chose ' + cells + ' for the line';
}

// A verb phrase for the recorded action. Never give forced no-ops
// a destination or describe a mandatory payment as a voluntary pass.
export function describeRecordedDecision(
  move: Move,
  notationOptions?: MoveNotationOptions
): string | null {
  switch (move.type) {
    case 'no_placement_action':
      return 'had no legal placement';
    case 'no_movement_action':
      return 'could neither move nor capture';
    case 'no_line_action':
      return 'had no line to score';
    case 'no_territory_action':
      return 'had no region to claim';
    case 'skip_capture':
      return 'declined a capture';
    case 'skip_recovery':
      return 'declined recovery';
    case 'process_line':
      return describeRecordedChoice(move, notationOptions);
    case 'choose_line_option':
      return describeRecordedChoice(move, notationOptions) ?? 'chose how to score a line';
    case 'choose_territory_option':
      return recordedArea(move, notationOptions) ?? 'chose a region to claim';
    default:
      return describeRecordedPayment(move, notationOptions);
  }
}
