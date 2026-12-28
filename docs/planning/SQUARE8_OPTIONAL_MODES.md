# Optional Square8 modes

**Status: optional, off by default, not RingRift's rules.** `RULES_CANONICAL_SPEC.md` is unchanged.
The modes are for two players on `square8`, in local games (the practice board, under "More options"). Server games refuse
them, games played with them are not saved, and the Python engine does not have them.

| `rulesOptions`                   | Meaning                                                           | Without it                  |
| -------------------------------- | ----------------------------------------------------------------- | --------------------------- |
| `scoring: 'multiplier'`          | Points for rings × stacks win, not the number of eliminated rings | Eliminated rings win        |
| `pointsTarget: 48`               | Points that win                                                   | 36                          |
| `territoryClaim: 'keep-a-stack'` | A claim must leave you a stack after paying                       | One stack outside is enough |
| `ringsPerPlayer: 24`             | Rings at the start                                                | 18                          |

`src/shared/engine/square8Modes.ts` names the combinations that the practice board offers. The scoring is
in `multiplierScoring.ts`, the limit on claims in `claimLimits.ts`.

## Points

**Points for a turn = rings you eliminated during the turn × stacks you control when it ends.**
Everything else stays: territory (33 spaces), last player standing, lines, recovery.

The mode wins at 48, twice the 24 rings. With the limit on claims, five groups of computer players ended on average
45% of their games by territory, 41% by points and 14% otherwise at 48, and 33%, 59% and 8% at 42. The groups
differ more at 48; 42 is the tested fallback.

| Question                              | Answer                                                                                                                   |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| When does the turn end?               | After movement, captures, lines, claims and the rings paid for them. Stacks are counted then, once.                      |
| Which rings count?                    | All rings credited to you in your turn, also those paid for lines and claims.                                            |
| Forced elimination                    | The rings count as eliminated, for 0 points.                                                                             |
| Recovery                              | Its payment counts like any other ring. It usually scores 0, because the player seldom controls a stack afterwards.      |
| No stack at the end                   | 0 points.                                                                                                                |
| Territory and points in the same turn | Territory comes first: it ends the game during the turn. The winner is the same player either way.                       |
| Last player standing                  | Checked at the start of the next turn, so after points.                                                                  |
| Stuck board                           | The usual tie-break: territory, then eliminated rings including rings in hand, markers, last actor. Points are not used. |
| Points and eliminated rings           | Kept apart. `players[].eliminatedRings` stays the true number of rings; points are in `turnPoints`.                      |

`scoreOfTurn(state)` gives the rings, stacks and points of the turn so far, for a preview.

## The limit on claims

The normal rules let you claim a region when you control one stack outside it, and paying can remove that
stack. With `keep-a-stack` you need two stacks outside the region, so at least one is left after paying.
The check is made for each claim, so a turn with several claims stops when only one stack is left.
A claim in a recovery turn is not limited: it is paid with a buried ring, by a player who controls no stack.

## Checked against the test engine

The separate C++ test engine has the same options. `ringrift-watch-36/check/modes/both.ts` (not in this
repository) plays random turns with these rules and looks each one up in the engine's list of turns, and
replays random turns of the engine with these rules, comparing board, points and winner.
