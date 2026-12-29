# RingRift Ruleset Clarifications (Second-Pass Audit)

This document records remaining or newly-identified rules clarifications (`CLAR-XXX`) from the second-pass Lead Integrator audit.

It is intended to complement the canonical rules in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md), the prior audit in [`archive/FINAL_RULES_AUDIT_REPORT.md`](../../archive/FINAL_RULES_AUDIT_REPORT.md), and the analysis artefacts:

- [`RULES_IMPLEMENTATION_MAPPING.md`](../rules/RULES_IMPLEMENTATION_MAPPING.md)
- [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md)
- [`archive/RULES_DYNAMIC_VERIFICATION.md`](../../archive/RULES_DYNAMIC_VERIFICATION.md)
- [`docs/supplementary/RULES_CONSISTENCY_EDGE_CASES.md`](RULES_CONSISTENCY_EDGE_CASES.md)

CLAR-001 to CLAR-003 are **resolved**; CLAR-004 is decided and built, but switched off. RR-CANON-R064 and R147 (land target and claims with three and four players) are also decided, built and switched off; they need no clarification. The resolved items are kept as a record of how the rules were settled; the "candidate interpretations", "current implementation" and "questions" parts describe the situation before the decision. They were raised because they were not resolved in Sections 11–12 of [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) at the time. Each CLAR entry is structured for use by an orchestrator agent to ask the human rules author targeted questions.

## 1. CLAR Items Overview

| ID       | Type                                           | Status                   | Priority | Short description                                                                                                                                                                     |
| :------- | :--------------------------------------------- | :----------------------- | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| CLAR-001 | Ambiguity / underspecification                 | Resolved                 | Low      | RR-CANON-R090 references non-existent RR-CANON-R093 in movement availability text.                                                                                                    |
| CLAR-002 | Cross-document contradiction / design decision | Resolved                 | High     | Last-player-standing victory (RR-CANON-R172) is specified in rules texts and now implemented: three rounds, a real action available, declared at the start of the winner’s next turn. |
| CLAR-003 | Ambiguity / underspecification                 | Resolved                 | Medium   | Per-player ring cap semantics with captured rings (RR-CANON-R020, R080–R082) settled: only own-colour rings count.                                                                    |
| CLAR-004 | Design decision                                | Decided, not implemented | Medium   | A single ring placed and lost on a marker is not a real move; it counts toward ending the game only if the player had no real move (RR-CANON-R174).                                   |

## 2. Detailed Clarifications

### 2.1 CLAR-001 – Reference to RR-CANON-R093 in Movement Availability

- **ID:** CLAR-001
- **Type:** Ambiguity / underspecification
- **Status:** Resolved (canonical editorial fix applied)
- **Priority:** Low
- **Resolution:** Resolved as a typo; RR-CANON-R090 now refers to R091–R092 only. (RR-CANON-R093 has since been added with a different meaning: capture after a plain move.)

**Sources**

- [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) – RR-CANON-R090 text: "any stack in S that satisfies RR-CANON-R091–R093 for at least one direction has at least one legal move."
- [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) – RR-CANON-R091 Path and distance for non-capture movement.
- [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) – RR-CANON-R092 Marker interaction during non-capture movement.
- At the time, no RR-CANON-R093 definition existed in the canonical spec.

**Problem description**

RR-CANON-R090 defines movement availability in terms of stacks that "satisfy RR-CANON-R091–R093", but only RR-CANON-R091 and RR-CANON-R092 are actually defined. There is no RR-CANON-R093 rule block in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md). This creates a dangling rule reference and minor ambiguity for downstream tooling that expects every referenced rule ID to exist.

**Candidate interpretations**

- **Interpretation A:** "R091–R093" is a typo and was intended to read "R091–R092" (path/distance plus marker interaction). Under this reading, there is **no missing rule**; RR-CANON-R090 simply depends on the two defined rules.
- **Interpretation B:** There was originally an intended third rule (RR-CANON-R093) covering an additional movement constraint (for example, a boundary condition or version-specific exception) that was removed or folded into R091/R092, but the reference was not updated.

**Current implementation behaviour**

- All known movement logic in the TypeScript and Python engines implements movement availability using exactly the semantics described in RR-CANON-R091 and RR-CANON-R092, as mapped in [`RULES_IMPLEMENTATION_MAPPING.md`](../rules/RULES_IMPLEMENTATION_MAPPING.md) §3.4 and analysed in [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md) §2.4 and [`archive/RULES_DYNAMIC_VERIFICATION.md`](../../archive/RULES_DYNAMIC_VERIFICATION.md) §2.4.
- No code, tests, or documentation refer to a distinct RR-CANON-R093 behaviour. The system behaves as if Interpretation A is correct.

**Recommended clarification / questions for rules author**

- **Proposed canonical wording change (if Interpretation A is intended):** In RR-CANON-R090, replace "RR-CANON-R091–R093" with "RR-CANON-R091–R092".
- **Question to author:**
  - "Was RR-CANON-R090 intended to refer only to RR-CANON-R091 and RR-CANON-R092, or is there a missing third movement rule (RR-CANON-R093) that should still be documented? If the former, can we update the canonical spec to change 'R091–R093' to 'R091–R092' to remove the dangling reference?"

---

### 2.2 CLAR-002 – Last-Player-Standing Victory (RR-CANON-R172) vs Implementation

- **ID:** CLAR-002
- **Type:** Cross-document contradiction / design decision
- **Status:** Resolved (binding semantics chosen)
- **Priority:** High
- **Resolution:** Resolved as a binding Last-Player-Standing victory with a **three-full-round** exclusive real-action condition, as encoded in RR-CANON-R172 and mirrored in the Complete and Simple rules. Player P wins by LPS if exactly one player has real actions for three consecutive full rounds, having at least one real action available on each of its turns, taken or not. The win is declared at the start of P’s next turn.

**Sources**

- [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) – RR-CANON-R172 Last-player-standing victory: defines an explicit early victory condition when exactly one player has real actions for three consecutive full rounds and all others with material have none.
- [`docs/rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md) §13.3 Last Player Standing – narrative description and examples of last-player-standing as a primary victory path alongside elimination and territory.
- [`docs/rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md) §16.6 and [`docs/rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md) §16.9.4.5 – summaries that restate last-player-standing as a distinct victory path.
- [`RULES_IMPLEMENTATION_MAPPING.md`](../rules/RULES_IMPLEMENTATION_MAPPING.md) §3.8 – notes that victory logic encodes elimination, territory, last-player-standing, and stalemate via the shared `VictoryAggregate` and LPS helpers.
- [`docs/rules/ACTIVE_NO_MOVES_BEHAVIOUR.md`](../rules/ACTIVE_NO_MOVES_BEHAVIOUR.md) ANM-SCEN-07 – documents how early LPS interacts with ANM and forced elimination.

**Problem description**

All rule documents (Complete, Simple, Canonical) agree that **Last Player Standing** is a distinct, third path to victory: a player wins when they are the only player with any legal real action for **three consecutive full rounds**, even if ring-elimination and territory thresholds have not yet been reached.

The current engines (TypeScript backend, sandbox, and Python) now implement the literal RR-CANON-R172 behaviour:

- They maintain explicit LPS round-tracking state (who had real actions in each full round) via shared helpers.
- At the start of each interactive turn they evaluate R172 and can terminate the game early with a Last Player Standing victory when:
  - exactly one player had real actions throughout three consecutive completed rounds, and
  - that same player is still the only one with real actions at the start of their turn after the third round.

This resolves the earlier ambiguity where engines played to completion and relied only on elimination, territory, or bare-board stalemate; LPS is now a first-class, early termination rule consistent with the canonical rules text.

**Clarification outcome**

- The rules text (Complete, Simple, Canonical) and the engines are now aligned on **Interpretation A**:
  - RR-CANON-R172 is a binding early termination rule.
  - As soon as the R172 condition holds after **three consecutive full rounds** (exactly one player has real actions during all three rounds, all others with material have none), and P still has one at the start of P’s next turn, the game ends with a Last Player Standing victory, even if elimination or territory thresholds have not yet been reached.
- The shared TS engine decides it in `lpsTracking.ts` at the start of a turn, not in `VictoryAggregate.evaluateVictory`. Python does the same in `GameEngine._maybe_apply_lps_victory_at_turn_start`.

---

### 2.3 CLAR-003 – Per-Player Ring Cap Semantics with Captured Rings

- **ID:** CLAR-003
- **Type:** Ambiguity / underspecification
- **Status:** Resolved (canonical semantics chosen)
- **Priority:** Medium
- **Resolution:** Resolved: `ringsPerPlayer` is an own-colour ring supply cap only; captured opponent rings in controlled stacks do not count against this cap.

**Sources**

- [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) – RR-CANON-R020 rings per player; [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) RR-CANON-R081 and [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) RR-CANON-R082 reference a per-player `ringsPerPlayer` maximum when placing.
- [`../rules/COMPACT_RULES.md`](../rules/COMPACT_RULES.md) §1.1 version table – defines `ringsPerPlayer` = 18 (square8/hex8), 72 (square19), or 96 (hexagonal radius 12) for classic games; standard games use 24 on square8/hex8.
- [`../rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md) §3.2.1 – states the fixed personal ring supply: 72 (19×19), 96 (hexagonal), 24 (8×8/hex8; 18 in classic games).
- [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md) §2.3.3 – describes the approximation used in 2025: per-player ring cap counts **all rings in stacks controlled by a player**, including captured rings of other colours, when deciding whether further placements are allowed (CCE-002).
- [`docs/supplementary/RULES_CONSISTENCY_EDGE_CASES.md`](RULES_CONSISTENCY_EDGE_CASES.md) CCE-002 – classifies this as an "implementation compromise" and recommends either canonising or tightening it.

**Problem description**

The rules texts clearly define a per-player ring budget `ringsPerPlayer` (18 / 72 / 96 depending on board type at the time; 24 on the small boards since 28 December 2026), and R081/R082 use this to limit **placements** ("must not exceed ... the per-player `ringsPerPlayer` maximum for the board"). However, it is not fully specified how this interacts with **captured rings** and mixed-colour stacks:

- Does `ringsPerPlayer` constrain only rings of a player’s own colour they may **introduce from hand to the board** (i.e., initial supply), or
- Does it also limit how many rings they may **control or be associated with** in stacks, including captured rings of other colours?

The implementation at the time adopted a conservative approximation: it treats the sum of heights of all stacks where the player is the controlling colour (top ring) as part of that player’s cap when checking further placements. This has two consequences:

- In rare long games with many captured rings, a player can hit their effective cap **earlier** than a strict "own-colour rings only" interpretation would allow, because captured opponent rings in their stacks count toward their cap.
- The approximation is safe with respect to ring conservation (it only forbids extra placements, it never allows too many), but it is not obviously what the rules texts intend.

**Candidate interpretations**

- **Interpretation A (own-colour placement cap only; adopted):**
  - `ringsPerPlayer` is a cap on the number of rings of **that player’s colour** that can ever exist (initial supply).
  - Captured rings of other colours in a player’s stacks do **not** count toward that player’s cap; they remain part of the original owner’s colour budget for conservation and victory-threshold purposes.
  - Placement legality should therefore consider only own-colour rings in hand + own-colour rings already on the board when enforcing the cap; foreign-colour rings in your stacks do not reduce your remaining placement capacity.
- **Interpretation B (control-based cap, the approximation of the time; rejected):**
  - `ringsPerPlayer` is a cap on the total number of rings a player may **control on the board at once**, regardless of ring colour.
  - The current implementation (counting total heights of stacks where `controllingPlayer == P`) is an approximate realisation of this: once a player controls stacks whose total heights reach `ringsPerPlayer`, they effectively cannot place additional rings, even if many of those rings belong to other players by colour.
  - This gives a stronger resource constraint and may have been intentionally chosen as a design simplification or balance lever.
- **Interpretation C (hybrid):**
  - Treat `ringsPerPlayer` as an own-colour placement cap (Interpretation A) **and** add an explicit secondary rule limiting the total height of stacks a player may control (Interpretation B), but with separate parameters or a soft cap. This would require explicit text in the canonical spec and rulebooks.

**Implementation behaviour before the decision**

- Backend and sandbox placement validation (`validatePlacementOnBoard` and `RuleEngine.getValidRingPlacements`) approximate a player’s "rings on board" as the **sum of heights** of stacks where that player is the controlling colour; captured rings of other colours buried in those stacks contribute to this total.
- When that total reaches `ringsPerPlayer` for the board type, additional placements may be rejected even if the player technically still has own-colour rings in hand and relatively few own-colour rings on the board.
- Python rules engine mirrors this behaviour for parity, as documented in [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md) and [`archive/RULES_DYNAMIC_VERIFICATION.md`](../../archive/RULES_DYNAMIC_VERIFICATION.md).

**Questions asked at the time (answered: Interpretation A)**

- **Primary question:**
  - "Should the per-player `ringsPerPlayer` limit apply only to a player’s **own-colour rings** (Interpretation A), or to **all rings in stacks they control** regardless of colour (Interpretation B)?"
- **If Interpretation A is intended:**
  - "Can we update the canonical spec and implementation to:
    - (i) Define `ringsPerPlayer` explicitly as an own-colour budget, and
    - (ii) Adjust placement-cap checks in both TypeScript and Python engines to count only own-colour rings on the board plus rings in hand when deciding whether further placements are legal?"
- **If Interpretation B is intended (current behaviour is desired):**
  - "Can we update [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) and the Complete / Compact rules to state clearly that:
    - (i) `ringsPerPlayer` is effectively a cap on total **stack height** under a player’s control (not just own-colour rings), and
    - (ii) captured rings of other colours in a player’s stacks count toward that player’s control cap for placement purposes?"
- **If a hybrid or alternative approach (Interpretation C) is preferred:**
  - "Please specify the exact intended relationship between own-colour ring budgets, captured rings, and any control-based caps so we can encode this precisely in RR-CANON and in the engines."

### 2.4 CLAR-004 – A Round Without a Real Move (RR-CANON-R174)

- **ID:** CLAR-004
- **Type:** Design decision
- **Status:** Decided by the project owner on 29 December 2026; built, but no new game uses it
- **Resolution:** A turn that only places one ring and loses it on a marker is legal and scores, but is not a real move. A full round without a real move ends the game by the ladder of RR-CANON-R173. The lost ring counts toward that ending only if the player had no real move; if there was one, the count starts again. Last-player-standing counts real moves that are played.
- **Until it is switched on:** RR-CANON-R172 and R173 apply unchanged. A game has the new rule only with `rulesOptions.quietRound = 'ends-game'`.

---

## 3. Status Summary

- CLAR-001, CLAR-002, and CLAR-003 are now **Resolved**, and their chosen interpretations have been integrated into [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md), [`../rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md), and [`../rules/COMPACT_RULES.md`](../rules/COMPACT_RULES.md).
- There are currently **no** open CLAR items that block implementation or documentation work on Last-Player-Standing victory or per-player ring caps.
- CLAR-004 is decided and built as an option of a game. Switching it on for new games is a separate decision.
- Future clarification items, if any, should be added as new `CLAR-00X` entries below, with their own status and resolution notes.
