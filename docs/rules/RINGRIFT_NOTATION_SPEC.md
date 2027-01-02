# RingRift Game Notation (RGN v1) Specification

Epic tracking: [#107](https://github.com/synaptent/RingRift/issues/107) (§E8 in `docs/planning/PROJECT_IMPROVEMENT_EPICS_2026-07.md`).

**RingRift Game Notation (`RGN`)** is a compact, human-readable, PGN-equivalent plain-text format for sharing, discussing, reviewing, exporting, and importing RingRift games across all board types (`hex8`, `hexagonal`, `square8`, `square10`, `square19`) and player counts (`2`, `3`, `4`).

## 1. File Structure

An `.rgn` document (maximum import size: **1 MB**) consists of:

1. **Header tags** — one `[Key "Value"]` tag per line (standard PGN-style escaping for `"` and `\`).
2. A blank line separating headers from the movetext.
3. **Movetext** — numbered canonical move entries (`1. <token> 2. <token> ...`), optional `{brace comments}` (single-line or multi-line, whitespace-delimited) or `; line comments`, and an optional trailing result token (`1-0`, `0-1`, `P1`, `P2`, `P3`, `P4`, `1/2-1/2`, or `*`).

### Required Header Tags

| Tag       | Values                                                                   | Description                          |
| :-------- | :----------------------------------------------------------------------- | :----------------------------------- |
| `Format`  | `"RGN/1"`                                                                | Format identifier and schema version |
| `Board`   | `"hex8"` \| `"hexagonal"` \| `"square8"` \| `"square10"` \| `"square19"` | Canonical board geometry             |
| `Players` | `"2"` \| `"3"` \| `"4"`                                                  | Number of seats                      |

### Optional Header Tags

The `Result` and `Winner` tags and any trailing result must agree. Use `1-0` or `0-1` for two players only. `P1` through `P4` name a seat present in the game. A draw is `1/2-1/2`. An omitted result or `*` makes no claim. At most one trailing result can appear, after the last move and before any closing comments.

Import checks a declared outcome against the final position when the moves establish a result. A claim alone never changes the replayed position.

A file that declares a result, or `[Termination "abandoned"]`, is a finished game even when its moves stop earlier. In two-player games a resignation or timeout is not a move, so the declared result is the only record of it. Import offers such a game for review, never for further play, and a new export keeps the declared result. To share an unfinished game, use `*`.

Other tags are allowed but change nothing, and import lists them. A tag may appear twice only with the same value. Tags with a fixed set of values, such as `Players` and `SwapRule`, must match one of them exactly.

| Tag                    | Example                                                        | Description                                                                                                                                                   |
| :--------------------- | :------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `SwapRule`             | `"true"` \| `"false"`                                          | Whether the 2-player pie/swap rule is enabled                                                                                                                 |
| `Departures`           | `"play-on"`                                                    | Three or four players: the others play on when someone leaves (RR-CANON-R185). Without it, the first departure ends the game, as in older recordings          |
| `RingsPerPlayer`       | `"9"`                                                          | Rings per player, 1 to 200, only if not the board's classic number (18 on 8x8 and Hex8)                                                                       |
| `Scoring`              | `"multiplier"`                                                 | Points win (RR-CANON-R063). Without it the game is a classic one. Needs `PointsTarget`                                                                        |
| `PointsTarget`         | `"48"`                                                         | Points that win, 1 to 1000. Only together with `Scoring`                                                                                                      |
| `TerritoryClaim`       | `"keep-a-stack"`, `"stack-at-start"` or `"any-when-ahead"`     | What a claim needs besides a stack outside the region (RR-CANON-R143). Without it the last stack may always pay                                               |
| `Recovery`             | `"no-placement"`, `"empty-hand"` or `"empty-hand-or-no-stack"` | When a player may recover (RR-CANON-R110). Without it: whenever the player controls no stack                                                                  |
| `LandTarget`           | `"alone"`                                                      | The land target alone wins (RR-CANON-R064). Three and four players                                                                                            |
| `LandSpaces`           | `"23"`                                                         | The spaces that win, 1 to 1000, where the game stores its own number. Without it the formula of RR-CANON-R064                                                 |
| `ClaimStacks`          | `"one-player"`                                                 | A claimed region has stacks of one player at most (RR-CANON-R147)                                                                                             |
| `TerritoryRules`       | `"land-target"`                                                | Older header for `LandTarget` and `ClaimStacks` together. Still read                                                                                          |
| `RealMoves`            | `"played"`                                                     | Rounds are counted by the real moves played, and a lost single ring is none (RR-CANON-R174)                                                                   |
| `LeaveRing`            | `"either"` or `"jumps"`                                        | A stack may leave its top or bottom ring instead of a marker when it moves or jumps, or only when it jumps ([rules](STANDARD_RULES.md#leaving-a-ring-behind)) |
| `LeftRings`            | `"safe"`                                                       | A ring just left cannot be jumped again in the same turn                                                                                                      |
| `LastPlayerRounds`     | `"2"`                                                          | Rounds needed to win as the last player standing, 1 to 10, only if not 3                                                                                      |
| `Termination`          | `"abandoned"`                                                  | The game was given up. Other values are ignored                                                                                                               |
| `Result`               | `"1-0"`, `"0-1"`, `"P3"`, `"1/2-1/2"`, `"*"`                   | Final outcome                                                                                                                                                 |
| `Winner`               | `"1"`                                                          | Winning player number (1-indexed)                                                                                                                             |
| `Event`                | `"Hex8 Invited Test"`                                          | Event or match label                                                                                                                                          |
| `Date`                 | `"2026-12-22"`                                                 | ISO date                                                                                                                                                      |
| `Player1` .. `Player4` | `"Alice"`                                                      | Player display names                                                                                                                                          |

`PlayerN` identifies the person in seat N at the start of the recording. If the moves include `SWAP`, replay exchanges those identities. `Winner` identifies the winning seat at the end.

## 2. Coordinates

Coordinates match RingRift's visual board and Game Review labels (`formatPosition(pos, { boardType, squareRankFromBottom: true })`) and are losslessly invertible by `parsePosition()`:

- **Hex boards (`hex8`, `hexagonal`):** Algebraic `<file><rank>` where `radius = (size - 1) / 2`:
  - `rank = radius - x + 1` (`x = radius + 1 - rank`)
  - `file = char('a' + y + radius)` (`y = fileIndex - radius`)
  - `z = -x - y`
  - For `hex8` (`size = 9`, `radius = 4`): center `(0, 0, 0)` is `e5`; files span `a..i`, ranks span `1..9`.
  - For `hexagonal` (`size = 25`, `radius = 12`): center `(0, 0, 0)` is `m13`; files span `a..y`, ranks span `1..25`.
- **Square boards (`square8`, `square10`, `square19`):** Chess-style `<file><rank>` with rank `1` at the bottom row (`y = size - 1`), matching `BoardView` and `GameReviewDialog`:
  - `file = char('a' + x)` (`x = fileIndex`)
  - `rank = size - y` (`y = size - rank`)
  - For `square8`: `a1` is bottom-left `(0, 7)`, `h8` is top-right `(7, 0)`.
  - For `square19`: `a1` is bottom-left `(0, 18)`, `s19` is top-right `(18, 0)`.
- Raw tuple coordinates `(x,y,z)` or `(x,y)` are also accepted by the parser as an unambiguous fallback.

## 3. Canonical Move Tokens

Each move entry has the form:

```text
<moveNumber>. P<player>:<OPCODE>[ <payload>]
```

| Canonical `MoveType`         | Opcode    | Payload & Example                                                                                                                           |
| :--------------------------- | :-------- | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `place_ring`                 | `R`       | `<to>[x<count>]` — `P1:R e5`, `P1:R d4x2`                                                                                                   |
| `move_stack`                 | `M`       | `<from>-<to>` — `P1:M e5-e6`                                                                                                                |
| `overtaking_capture`         | `C`       | `<from>x<target>-<to>` — `P2:C h4xh6-h9`                                                                                                    |
| `continue_capture_segment`   | `CC`      | `<from>x<target>-<to>` — `P2:CC h9xf6-c4`                                                                                                   |
| `skip_placement`             | `S`       | _(none)_ — `P1:S`                                                                                                                           |
| `skip_capture`               | `SC`      | _(none)_ — `P1:SC`                                                                                                                          |
| `skip_recovery`              | `SR`      | _(none)_ — `P1:SR`                                                                                                                          |
| `skip_territory_processing`  | `ST`      | _(none)_ — `P1:ST`                                                                                                                          |
| `swap_sides`                 | `SWAP`    | _(none)_ — `P2:SWAP` (requires `[SwapRule "true"]`)                                                                                         |
| `recovery_slide`             | `RV`      | `<from>-<to>[[opt1\|opt2]][[mode=line\|fallback\|stack_strike]][@(s1,...)][{c1,c2,...}]` — `P1:RV d4-e4[opt1][mode=line]@(b3){d4,e4,f4,g4}` |
| `process_line`               | `PL`      | `<to>[{c1,c2,...}]` — `P1:PL e5{c5,d5,e5,f5}`                                                                                               |
| `choose_line_option`         | `CL`      | `<to>[{c1,c2,...}]` — `P2:CL e9{e6,e7,e8,e9}`                                                                                               |
| `choose_territory_option`    | `CT`      | `<to>[{c1,c2,...}]` — `P1:CT b3{a2,a3,b2,b3}`                                                                                               |
| `eliminate_rings_from_stack` | `EL`      | `<to>[x<count>][[<context>]]` — `P1:EL e5[line]`                                                                                            |
| `forced_elimination`         | `FE`      | `<to>` — `P1:FE d4`                                                                                                                         |
| `no_placement_action`        | `NP`      | _(none)_ — `P1:NP`                                                                                                                          |
| `no_movement_action`         | `NM`      | _(none)_ — `P1:NM`                                                                                                                          |
| `no_line_action`             | `NL`      | _(none)_ — `P1:NL`                                                                                                                          |
| `no_territory_action`        | `NT`      | _(none)_ — `P1:NT`                                                                                                                          |
| `resign`                     | `RESIGN`  | _(none)_ — `P2:RESIGN`                                                                                                                      |
| `timeout`                    | `TIMEOUT` | _(none)_ — `P2:TIMEOUT`                                                                                                                     |

In a game with `[LeaveRing "either"]` or `[LeaveRing "jumps"]`, a move or jump that leaves a ring instead of a marker ends with `[top]` or
`[bottom]`: `P1:M e5-e7[top]`, `P2:CC h9xf6-c4[bottom]`.

## 4. Strict Lossless Round-Trip Contract

All exported `.rgn` files use the **canonical form**, emitting every explicit move (including bookkeeping actions `NP`/`NM`/`NL`/`NT`, `extractionStacks` on recovery slides, and `[SwapRule "true"]` when pie-rule is active). During import (`parseGameNotation` + `replayGameNotation`), every move must match a legal canonical action exactly — mismatched coordinates or illegal destinations are strictly rejected with a line-numbered `NotationParseError`.

An abbreviated `RV` must identify exactly one legal recovery. If several payments are possible, give the paying stack, for example `@(h7)`. An empty `@()` cannot pay for a move. When several free segments are possible, include `[opt2]` and the chosen cells in braces. When a slide completes several lines, list the cells of the chosen one. Recordings made before that choice existed name only the payment, and replay by the older rule.

The same holds for every other move: if a token fits several legal moves with different effects, import refuses it and shows examples. The order of cells in braces does not matter. Move numbers must run without gaps.

Notation always starts from the empty board. A game that began from a set-up position, such as a lesson, cannot be written in this format.

## 5. Examples

### Two-Player Hex8 Game (Canonical with Comment)

```text
[Format "RGN/1"]
[Board "hex8"]
[Players "2"]
[Event "Hex8 Invited Test"]
[Player1 "Alice"]
[Player2 "Bob"]
[Result "*"]

{Center opening on Hex8}
1. P1:R e5
2. P1:M e5-f5
3. P1:NL
4. P1:NT
5. P2:R d5
6. P2:M d5-c5
7. P2:SC
8. P2:NL
9. P2:NT
*
```
