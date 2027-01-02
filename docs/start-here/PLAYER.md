# Play your first game

[Start the guided game](https://ringrift.ai/sandbox?preset=learn-basics) without
an account. You play the computer on an 8×8 board. Place a ring on a marked
space, then choose where to move it. Notice the marker you leave behind.

To choose your own board or opponent, [open the sandbox](https://ringrift.ai/sandbox).

Two players have 24 rings each on the small boards. On 8×8 the first to 36 points
wins a Simple game, to 60 a Skilled one and to 72 an Expert one. The guided game is Simple. [Other boards and rules](../rules/STANDARD_RULES.md).

1. [Learn the rules in two minutes](../getting-started/LEARN_IN_2_MINUTES.md).
   Look at the top ring to see who controls a stack.
2. [Follow the illustrated tutorial](../getting-started/GUIDED_FIRST_GAME_TUTORIAL.md)
   to try both sides of an example game.
3. [Try a chain capture puzzle](https://ringrift.ai/puzzles). Capture the target
   number of rings in one turn. **Show solution** lets you follow the jumps.

For a question during play, look up [the rules in plain language](../rules/HUMAN_RULES.md).
The [full rulebook](../rules/COMPLETE_RULES.md) has more examples.

## Fewer controls while learning

In online play, if the only legal move is a simple stack movement, the stack
moves for you. The move appears in the game log. If it isn’t confirmed, choose
**Retry move**. You still choose where to place rings.

In a two-player Hex8 sandbox game, open **More → On the board → Beginner view**.
This folds away the board settings without changing your markings or the rules.
The turn guide still offers a colour swap or a recovery slide when it is legal.
Turn off Beginner view to adjust the markings again.

You still decide whether to claim territory or take a longer line for a ring.
When a payment prompt has one eligible stack, regular games briefly highlight
it and pay automatically. If several stacks qualify, choose one. The move log
shows which stack paid and how many rings it lost. In a lesson or after
reconnecting, follow the board prompt if it still asks you to choose.

In a regular sandbox game, the board plays a lone ordinary stack move for you.
It waits if you can still change how many rings you placed or choose what the
stack leaves behind. Choose **Undo** to inspect the previous position and
play the move yourself.

In regular sandbox and online games, a jump plays automatically if it’s your
only legal move, even the first jump of a chain. Each jump appears in the move
log. If you can move without jumping, choose a landing or decide which ring to
leave behind, the board waits for you. A jump offered after an ordinary move
is always optional.

## Replay a game or carry on playing

In sandbox setup, choose **Import notation (.rgn)**. Try **Load sample Hex8 game**
or **Upload .rgn file**. If you paste moves, choose **Validate & Preview**.
**Review game** stops at the last recorded move. To continue an unfinished game,
choose **Back to import** and **Load into Sandbox**. If a phase has nothing for
you to do, the game advances automatically and records the step under **More**.
Finished games are review-only.

For a finished game, expand **Points over time** (or **Rings eliminated over time**
for older rules). Select a gain to jump to that step. The lines follow board colours
even if the players swapped. These are recorded scores, not AI predictions.

In **Game review**, choose **Export notation** and **Download .rgn** or **Copy RGN**.
Check the player names before sharing. [RingRift Game Notation](../rules/RINGRIFT_NOTATION_SPEC.md)
records moves from an empty board and cannot export set-up positions or joined edges.

For a two-player classic Square8 or Hex8 game won on the board without swaps,
open **Import analysis** in Game review. **Download analysis request** saves
the moves without names or times. Nothing is sent automatically. If you have
access to a RingRift AI service operator, give them the request and open their
reply JSON here. The graph shows the supplied values, not odds.
Select a drop to see the board before that move and the suggested alternative
in game notation. The viewer checks the replay and legality, not the file’s origin.
