# Play your first game

[Open the sandbox](https://ringrift.ai/sandbox) without an account. To follow the
tutorial, choose an empty 8×8 board with two players.

1. [Learn the rules in two minutes](../getting-started/LEARN_IN_2_MINUTES.md).
   Look at the top ring to see who controls a stack.
2. [Play a guided first game](../getting-started/GUIDED_FIRST_GAME_TUTORIAL.md).
   Watch what happens to the space you leave when you move.
3. [Try a chain capture puzzle](https://ringrift.ai/puzzles). Capture the target
   number of rings in one turn. **Show solution** lets you follow the jumps.

For a question during play, look up [the rules in plain language](../rules/HUMAN_RULES.md).
The [full rulebook](../rules/COMPLETE_RULES.md) has more examples.

## Replay a game or carry on playing

In sandbox setup, choose **Import notation (.rgn)**. Try **Load sample Hex8 game**
or **Upload .rgn file**. If you paste moves, choose **Validate & Preview**.
Open **Review game** to step through the moves. To continue an unfinished game,
choose **Back to import** and **Load into Sandbox**. Finished games are review-only.

In **Game review**, choose **Export notation** and **Download .rgn** or **Copy RGN**.
Check the player names before sharing. [RingRift Game Notation](../rules/RINGRIFT_NOTATION_SPEC.md)
records moves from an empty board and cannot export set-up positions or joined edges.

If you have a review JSON from the AI service for a completed two-player
classic Square8 or Hex8 game without swaps, choose **Import analysis**.
The file stays on your device. The graph shows the supplied values, not odds.
Select a drop to see the board before that move and the suggested alternative
in game notation. The viewer checks the replay and legality, not the file’s origin.
