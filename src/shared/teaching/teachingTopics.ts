/**
 * Teaching topic type definitions and content metadata.
 *
 * This module provides typed definitions for teaching topics, teaching tips,
 * and the relationship between topics and rules concepts for the RingRift
 * teaching infrastructure.
 *
 * @see docs/ux/UX_RULES_TEACHING_SCENARIOS.md for the authoritative teaching flow spec
 * @see docs/ux/UX_RULES_TEACHING_GAP_ANALYSIS.md for gaps addressed by these definitions
 */

import type { RulesConcept } from './teachingScenarios';

/**
 * Canonical teaching topic identifiers used by TeachingOverlay and related
 * surfaces. These map to the topics defined in TeachingOverlay.tsx.
 */
export type TeachingTopicId =
  // Core mechanics
  | 'ring_placement'
  | 'stack_movement'
  | 'capturing'
  | 'chain_capture'
  | 'line_bonus'
  | 'line_territory_order'
  | 'territory'
  // ANM / FE / Recovery topics
  | 'active_no_moves'
  | 'forced_elimination'
  | 'recovery_action'
  // Victory condition topics
  | 'victory_elimination'
  | 'victory_territory'
  | 'victory_stalemate';

/**
 * Teaching tip with optional metadata for categorization and display.
 */
export interface TeachingTip {
  /** The tip text content */
  text: string;
  /** Optional category for grouping tips (e.g., 'lps', 'stalemate', 'tiebreak') */
  category?: string;
  /** Optional emphasis level for UI rendering */
  emphasis?: 'normal' | 'important' | 'critical';
  /** Optional gap ID this tip addresses (for traceability) */
  addressesGap?: string;
}

/**
 * Enhanced teaching topic content with structured tips.
 */
export interface EnhancedTeachingContent {
  id: TeachingTopicId;
  title: string;
  icon: string;
  description: string;
  tips: TeachingTip[];
  relatedConcepts?: RulesConcept[];
}

/**
 * Teaching tips specifically for the victory_stalemate topic, addressing:
 * - GAP-LPS-02: Explicit LPS sub-section
 * - GAP-LPS-03: "FE ≠ real action" emphasis
 * - GAP-STALE-04: ANM vs global stalemate distinction
 * - GAP-STALE-01: Tiebreak ladder explanation
 */
export const VICTORY_STALEMATE_TIPS: TeachingTip[] = [
  // === Last Player Standing (LPS) ===
  {
    text: 'LAST PLAYER STANDING: You win if you are the only player who can make real moves (placements, movements, or captures) for THREE consecutive complete rounds.',
    category: 'lps',
    emphasis: 'important',
    addressesGap: 'GAP-LPS-02',
  },
  // Three-round requirement emphasis
  {
    text: 'LPS requires THREE rounds: In all three rounds you take a real action and nobody else does. Placing one ring and losing it on a marker is none. In classic games what counts is whether you can, not whether you do. The win is declared at the start of your next turn.',
    category: 'lps',
    emphasis: 'critical',
    addressesGap: 'GAP-LPS-02',
  },
  // GAP-LPS-03: Emphasize FE ≠ real action
  {
    text: 'Forced elimination is NOT a real action: even if you are forced to eliminate caps, that does not count as a move for LPS purposes. If your opponent can still place, move or capture and you can only give up rings, you do not count as able to play, and after three such rounds in a row they win.',
    category: 'lps',
    emphasis: 'critical',
    addressesGap: 'GAP-LPS-03',
  },
  // === Structural Stalemate ===
  {
    text: 'STRUCTURAL STALEMATE: This happens when NO player has ANY real moves or forced eliminations available – the game is truly stuck.',
    category: 'stalemate',
    emphasis: 'important',
    addressesGap: 'GAP-STALE-04',
  },
  // GAP-STALE-04: Distinction between single-player ANM and global stalemate
  {
    text: 'ANM vs Stalemate: When only YOU have no moves, the game continues – other players can still play. A structural stalemate only occurs when NOBODY can move at all.',
    category: 'stalemate',
    emphasis: 'important',
    addressesGap: 'GAP-STALE-04',
  },
  // GAP-STALE-01: Tiebreak ladder
  {
    text: 'TIEBREAK LADDER: In a stalemate, the winner is determined by: 1) Territory spaces, 2) Eliminated rings (including rings in hand), 3) Markers on board, 4) The tied player who most recently completed a turn action.',
    category: 'tiebreak',
    emphasis: 'normal',
    addressesGap: 'GAP-STALE-01',
  },
];

/**
 * Teaching tips for forced elimination topic, addressing GAP-LPS-03.
 */
export const FORCED_ELIMINATION_TIPS: TeachingTip[] = [
  {
    text: 'Forced elimination scores no points. In a Classic game, the rings you give up count toward your elimination target.',
    category: 'mechanics',
    emphasis: 'normal',
  },
  {
    text: 'Forced elimination does NOT count as a "real move" for Last Player Standing, even though each step is recorded as a forced_elimination move in its own phase.',
    category: 'lps',
    emphasis: 'critical',
    addressesGap: 'GAP-LPS-03',
  },
  {
    text: 'You cannot skip forced elimination when its conditions are met; the rules may let you choose the stack, but some legal forced_elimination move must be recorded.',
    category: 'mechanics',
    emphasis: 'normal',
  },
];

/**
 * Teaching tips for active_no_moves topic.
 * GAP-ANM-01: First-occurrence teaching trigger for ANM/FE
 * GAP-ANM-03: Recovery guidance for ANM situations
 */
export const ACTIVE_NO_MOVES_TIPS: TeachingTip[] = [
  {
    text: 'Active–No–Moves only looks at real moves: placements, movements, and captures. Forced elimination and line/territory decisions do not count as real moves for Last Player Standing.',
    category: 'anm',
    emphasis: 'important',
  },
  {
    text: 'If you still control stacks but have no placements or movements, you must eliminate the whole cap of one stack you choose, on each turn you are blocked (unless you claim a region that turn).',
    category: 'anm',
    emphasis: 'normal',
  },
  {
    text: 'If no stacks are left and nobody can place, the game ends. The most territory wins, then the most eliminated rings (including rings in hand), then the most markers, then the tied player who most recently completed a turn action.',
    category: 'plateau',
    emphasis: 'normal',
  },
  // GAP-ANM-01: First-occurrence context
  {
    text: 'FIRST TIME SEEING THIS? When you have no legal moves, you enter an "Active-No-Moves" state. This is different from being eliminated – you are still in the game!',
    category: 'first_occurrence',
    emphasis: 'important',
    addressesGap: 'GAP-ANM-01',
  },
  // GAP-ANM-03: Recovery guidance
  {
    text: 'HOW TO RECOVER FROM ANM: Your opponents might open up movement options for you by moving their stacks, collapsing lines, or processing territories. Stay alert – you can become active again!',
    category: 'recovery',
    emphasis: 'important',
    addressesGap: 'GAP-ANM-03',
  },
  {
    text: 'On each turn you are blocked, you must eliminate the whole cap of one stack you choose. If moves open up before you lose all your stacks, you can resume normal play.',
    category: 'recovery',
    emphasis: 'normal',
    addressesGap: 'GAP-ANM-03',
  },
];

/**
 * Teaching tips for chain_capture topic.
 * GAP-CHAIN-04: Strengthened "MUST continue" wording
 */
export const CHAIN_CAPTURE_TIPS: TeachingTip[] = [
  {
    text: 'Starting a capture is OPTIONAL – you can choose to move without capturing. But once you make ANY capture, you MUST continue the chain until no legal captures remain.',
    category: 'mandatory',
    emphasis: 'critical',
    addressesGap: 'GAP-CHAIN-04',
  },
  {
    text: 'While any capture is available you must keep capturing, but you choose each jump – including one that leaves no further capture, which ends the chain. Plan your first capture carefully.',
    category: 'mandatory',
    emphasis: 'critical',
    addressesGap: 'GAP-CHAIN-04',
  },
  {
    text: 'When multiple capture targets are available, YOU choose which direction to continue. The mandatory rule is about continuation, not direction.',
    category: 'branch',
    emphasis: 'normal',
  },
  {
    text: 'Chain captures can include 180° reversals – you may jump back the way you came if the position allows it.',
    category: 'advanced',
    emphasis: 'normal',
  },
  {
    text: 'Chains can visit the same stack multiple times in different directions, creating complex capture patterns. Each segment must be a legal capture.',
    category: 'advanced',
    emphasis: 'normal',
  },
];

/**
 * Teaching tips for line_territory_order topic.
 * GAP-LINE-01: Line formation triggers
 * GAP-LINE-02: Line vs territory processing order
 * GAP-LINE-03: Multi-line scenarios
 */
export const LINE_TERRITORY_ORDER_TIPS: TeachingTip[] = [
  // GAP-LINE-01: When lines form
  {
    text: 'WHEN LINES FORM: A line forms when enough of your markers sit in an unbroken straight row (horizontal, vertical or diagonal; along any of the three axes on hex boards). On 8×8 and Hex8 you need 4 in a 2-player game and 3 in a 3–4 player game; on 19×19 and Hex24 you need 4 for any player count.',
    category: 'formation',
    emphasis: 'important',
    addressesGap: 'GAP-LINE-01',
  },
  // GAP-LINE-02: Processing order
  {
    text: 'PROCESSING ORDER: Lines are ALWAYS processed BEFORE territories. When a move creates both, lines collapse first, then territory regions are evaluated.',
    category: 'order',
    emphasis: 'critical',
    addressesGap: 'GAP-LINE-02',
  },
  {
    text: 'A single turn can trigger: movement → capture chain → line processing → territory processing. Each phase must complete before the next begins.',
    category: 'order',
    emphasis: 'normal',
    addressesGap: 'GAP-LINE-02',
  },
  // GAP-LINE-03: Multi-line scenarios
  {
    text: 'MULTIPLE LINES: If multiple lines form, each is processed separately. You may need to make choices for each overlength line.',
    category: 'multi_line',
    emphasis: 'normal',
    addressesGap: 'GAP-LINE-03',
  },
  {
    text: 'OPTION 1 vs OPTION 2: A line longer than the required length is overlength. You choose: collapse ALL its markers (costs one ring) or collapse just the required length (free but less territory).',
    category: 'options',
    emphasis: 'important',
  },
  {
    text: 'Line collapse affects what territory regions form. Choosing Option 1 (full collapse) may create more territory but costs one ring; Option 2 (minimum) is safely free.',
    category: 'strategy',
    emphasis: 'normal',
  },
];

/**
 * Teaching tips for territory topic.
 * GAP-TERR-03: Self-elimination eligibility indicator
 * GAP-TERR-04: Q23 "why did I lose my own ring?" explanation
 */
export const TERRITORY_TIPS: TeachingTip[] = [
  {
    text: 'Territory processing happens AFTER line processing. Lines collapse first, then disconnected regions are evaluated.',
    category: 'order',
    emphasis: 'normal',
  },
  // GAP-TERR-04: Self-elimination cost explanation
  {
    text: 'WHY DID I LOSE MY OWN RINGS? Claiming a disconnected region eliminates all interior rings (scoring for you), but you must also eliminate the entire cap of one stack you control OUTSIDE it. Claiming is optional.',
    category: 'self_elimination',
    emphasis: 'critical',
    addressesGap: 'GAP-TERR-04',
  },
  {
    text: 'The self-elimination cost ensures territory is not free. You pay it with a stack you control outside the region, and a second one must be left there. In Skilled and Expert games one is enough, but you must have controlled a stack when your turn began. In classic games one is always enough. Any controlled stack is eligible, including a single ring.',
    category: 'self_elimination',
    emphasis: 'normal',
    addressesGap: 'GAP-TERR-04',
  },
  // GAP-TERR-03: Eligibility indicator
  {
    text: "CAN'T PROCESS A REGION? You need two controlled stacks OUTSIDE the pending region: one pays the elimination cost, one must be left. In Skilled and Expert games one is enough, but you must have controlled a stack when your turn began. In classic games one is always enough. Any controlled stack is eligible, including height-1 standalone rings.",
    category: 'eligibility',
    emphasis: 'important',
    addressesGap: 'GAP-TERR-03',
  },
  {
    text: 'Border markers that touch the region side-on become your territory. Diagonal corners stay markers.',
    category: 'mechanics',
    emphasis: 'normal',
  },
];

/**
 * Teaching tips for LPS first-occurrence.
 * GAP-LPS-01: First-occurrence trigger when LPS condition starts forming
 */
export const LPS_FIRST_OCCURRENCE_TIPS: TeachingTip[] = [
  {
    text: 'LAST PLAYER STANDING ALERT: When you are the only player with real moves for a full round, the LPS countdown begins. If that holds for two more rounds, you win at the start of your next turn.',
    category: 'first_occurrence',
    emphasis: 'critical',
    addressesGap: 'GAP-LPS-01',
  },
  {
    text: 'Watch the LPS indicator in the HUD – it shows when the three-round countdown is active and how close you are to victory (or defeat).',
    category: 'indicator',
    emphasis: 'important',
    addressesGap: 'GAP-LPS-01',
  },
  {
    text: 'If another player can place, move or capture again before the third round completes, the count restarts.',
    category: 'recovery',
    emphasis: 'normal',
    addressesGap: 'GAP-LPS-01',
  },
];

/**
 * Teaching tips for recovery action (RR-CANON-R110–R115).
 * Recovery allows temporarily eliminated players to stay active by sliding
 * markers to complete lines or reposition.
 */
export const RECOVERY_ACTION_TIPS: TeachingTip[] = [
  // Eligibility
  {
    text: 'RECOVERY ACTION: With markers AND buried rings you can slide a marker when you control no stack. In Skilled and Expert games you can also do it beside your stacks once your hand is empty.',
    category: 'eligibility',
    emphasis: 'critical',
  },
  {
    text: 'Recovery eligibility requires: (1) At least one marker on the board, (2) At least one buried ring in any stack, (3) No stacks you control, or in Skilled and Expert games an empty hand. In Simple and Skilled games you cannot recover while you can place a ring.',
    category: 'eligibility',
    emphasis: 'important',
  },
  // Two recovery modes
  {
    text: "TWO RECOVERY MODES: (a) LINE RECOVERY - slide a marker to complete a line of required length, OR (b) FALLBACK RECOVERY - if no line-forming slide exists, slide any marker to an adjacent empty cell (including slides that cause territory disconnection) or onto an adjacent stack, which removes the marker and eliminates that stack's top ring. You may skip recovery when you can neither place a ring nor move a stack, and always on the larger boards and in classic games.",
    category: 'modes',
    emphasis: 'critical',
  },
  // Line recovery mechanics
  {
    text: 'LINE RECOVERY: Slide a marker to an adjacent empty cell to complete a line. The line collapses to territory. Cost: extract your bottommost buried ring from a stack of your choice.',
    category: 'line_recovery',
    emphasis: 'important',
  },
  // Option 1/2 for overlength
  {
    text: 'OVERLENGTH LINES: If your slide creates a line longer than minimum, you choose: Option 1 - collapse ALL markers (costs 1 buried ring). Option 2 - collapse only the minimum length, including the marker you just moved (FREE, remaining markers stay on board).',
    category: 'overlength',
    emphasis: 'important',
  },
  {
    text: 'Option 2 is useful when buried rings are scarce. You gain less territory but preserve recovery capability for future turns.',
    category: 'strategy',
    emphasis: 'normal',
  },
  // Fallback recovery mechanics
  {
    text: "FALLBACK RECOVERY: When no line-forming slide exists, you may slide any marker to an adjacent empty cell (including slides that cause territory disconnection) or onto an adjacent stack, which removes the marker and eliminates that stack's top ring. Cost: 1 buried ring extraction.",
    category: 'fallback',
    emphasis: 'important',
  },
  {
    text: 'Fallback is a last resort - it costs a buried ring but does not form territory. Use it to reposition markers for a future line-forming opportunity.',
    category: 'fallback',
    emphasis: 'normal',
  },
  // LPS interaction
  {
    text: 'Recovery does NOT count as a real action for Last Player Standing (LPS). If recovery is your only option, the LPS countdown still advances. You must be able to place, move or capture to reset it.',
    category: 'lps',
    emphasis: 'important',
  },
];

/**
 * Map from teaching topic ID to the rules concepts it relates to.
 * Used to surface related teaching scenarios when a topic is opened.
 */
export const TOPIC_TO_CONCEPTS: Partial<Record<TeachingTopicId, RulesConcept[]>> = {
  active_no_moves: ['anm_forced_elimination'],
  forced_elimination: ['anm_forced_elimination'],
  territory: ['territory_mini_region'],
  chain_capture: ['capture_chain_mandatory'],
  line_bonus: ['line_vs_territory_multi_phase'],
  line_territory_order: ['line_vs_territory_multi_phase'],
  victory_stalemate: ['structural_stalemate', 'last_player_standing'],
  recovery_action: ['recovery_marker_slide'], // RR-CANON-R110–R115
};

/**
 * Get the rules concepts related to a teaching topic.
 */
export function getConceptsForTopic(topicId: TeachingTopicId): RulesConcept[] {
  return TOPIC_TO_CONCEPTS[topicId] ?? [];
}
