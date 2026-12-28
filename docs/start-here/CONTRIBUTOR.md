# Make your first change

1. [Set up a local checkout](../../QUICKSTART.md). After installing dependencies,
   run `npm run doctor` to see what's missing.
2. [Follow the architecture](../ARCHITECTURE_OVERVIEW.md) from the browser to
   the shared TypeScript engine and the Python service.
3. [Check the contribution guidelines](../../CONTRIBUTING.md) for scope and
   the checks expected on a pull request.

## If your change touches gameplay

- Read the [canonical rules](../../RULES_CANONICAL_SPEC.md). Every phase
  transition needs a recorded move, even when no action is available.
- Use the [parity runbook](../PARITY_RUNBOOK.md) to find the first move where
  TypeScript and Python disagree. Keep the original replay for comparison.

Choose a focused suite from the [testing guide](../../tests/README.md).
Describe what changed, how you checked it and any gaps in coverage.
