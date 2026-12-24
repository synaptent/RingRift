// Test-only helper module: canonical rules-aware UX phrases used by regression tests.
// These snippets are derived from UX_RULES_COPY_SPEC.md and related rules docs.
// Tests use case-insensitive substring/regex checks rather than strict equality.
export const RulesUxPhrases = {
  victory: {
    ringElimination: [
      // Ring Elimination – winning by reaching the victoryThreshold (RR-CANON-R061).
      // Shared substring between VictoryModal copy and telemetry / teaching text.
      'victory threshold',
      // Used primarily by TeachingOverlay and curated scenarios.
      'Eliminated rings are permanently removed',
    ],
    territory: [
      // Territory Control (RR-CANON-R062) – floor(spaces / players) + 1 spaces AND
      // more than all opponents combined.
      '33',
      'more than (your opponent|all opponents combined)',
    ],
    structuralStalemate: [
      // Structural stalemate / plateau – no legal moves or forced eliminations remain.
      'structural stalemate',
      // Tiebreak ladder in order (RR-CANON-R173).
      'most territory, most eliminated rings.*in hand count.*most markers, then the tied player who most recently completed a turn action',
    ],
  },
  movement: {
    stackHeight: [
      // Movement semantics – minimum distance based on stack height.
      // Use a shared substring that appears in both TeachingOverlay and curated scenarios,
      // regardless of whether they say "its height" or "the stack’s height".
      'at least as many spaces as',
    ],
  },
  capture: {
    basic: [
      // Basic overtaking capture – captured rings stay in play (distinct from elimination).
      'captured rings stay in play',
    ],
    chainMandatory: [
      // Chain capture semantics – once the chain begins you must keep capturing while any capture exists.
      'once the chain begins you must keep capturing as long as any capture is available',
    ],
  },
  feAnm: {
    activeNoMoves: [
      // Active–No–Moves (ANM) – no real moves available this turn.
      'cannot place, move or capture',
    ],
    forcedElimination: [
      // Forced Elimination (FE, RR-CANON-R100) – once per blocked turn the player
      // chooses one stack and eliminates its whole cap.
      'Forced Elimination',
      'choose one of your stacks and eliminate its whole cap',
      'not a real action for Last Player Standing',
    ],
  },
  lines: {
    overlengthOption2: [
      // Overlength line option 2 – collapse a shorter scoring segment and skip elimination.
      'overlength lines',
      'collapse a minimal scoring segment',
      'skip elimination',
    ],
  },
  territory: {
    basicRegion: [
      // Territory processing (RR-CANON-R140-R145) – claiming is optional and depends on
      // who has stacks inside, not on who controls the border; the price is a whole cap.
      'you may claim any sealed-off region in which at least one player with rings on the board has no stack',
      'rings in it are eliminated and credited to you',
      'the entire cap of one stack you control outside the region',
    ],
    miniRegionQ23: [
      // Q23 mini-region: optional claim, side-on border markers, whole cap from outside.
      'may be claimed by the player whose turn it is',
      'rings inside are eliminated and credited to that player',
      'border markers that touch it side-on',
      'the entire cap of one stack they control outside the region',
    ],
  },
} as const;
