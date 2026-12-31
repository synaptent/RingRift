# Study RingRift

Start with the [results and their limits](../RESULTS.md). The ratings describe
historical training runs. They do not measure the strength of today's playable
AI levels.

## Check a result

- Use the [evidence manifest](../data/results_evidence_manifest.json) to see
  which claims you can verify from the repository.
- See [why 36% won a three-player promotion](../research/MULTIPLAYER_EVALUATION.md)
  and what seat rotation, fixed opponents and rank targets can tell you.
- Compare the [commands, hardware and hyperparameters](../REPRODUCIBILITY.md)
  before interpreting differences between runs.
- Download the [published checkpoints](https://github.com/synaptent/RingRift/releases/tag/public-model-artifacts-2026-04-28).
  The April Hex8 file is quarantined. Use it to verify the archive, not to
  measure playing strength.

## Run your own experiment

- [Install ringrift-env](../../packages/ringrift-env/README.md) to drive a game
  from Python with the multi-agent API. The core environment does not require PyTorch.
- Read [Eight silent ways an AlphaZero implementation can lie to you](../research/SILENT_ALPHAZERO_FAILURES_ARTICLE.md).
  Use the checklist in Appendix A before committing to a long run.
