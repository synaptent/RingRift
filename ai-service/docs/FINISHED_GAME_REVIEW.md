# Finished game review

Internal `POST /ai/review` uses the existing administrator dependency. It is not
a browser endpoint. Supply only `board` (`square8` or `hex8`), `rules`
(`classic-2p-no-swap`) and `moves` (1–512 Move records with synthetic IDs).
Only use a standard empty opening and a natural win. Never relabel points,
set-up, swap, joined-edge or multiplayer games to request this analysis.

The service replays legal actions including bookkeeping. It evaluates each
pre-action board with the corresponding canonical two-player checkpoint,
using preceding frames from this replay. The response also identifies the board,
rules and engine-generated moves without IDs or times so readers can match
the entire recording before displaying a trace. `values[i]` gives signed values in
seat order after i moves, not win probabilities. The final pair is the actual
outcome. `drops` contains up to three decreases for the mover, in descending
order, with one-based `step` and a distinct legal `preferred` action before that
step. The alternative is the policy's unique favourite, not a searched win.
Ambiguous policy encodings do not produce suggestions.

A 422 indicates an invalid or unsupported recording. A 503 means model review
is unavailable. Neither should prevent ordinary playback. No replay store,
model download, training or public client connection is involved.
