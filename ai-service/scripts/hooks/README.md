# Python Check Scripts

Two checks for Python files. Nothing runs them automatically: the repository's Git hook checks no Python, and no GitHub
workflow calls them.

## Scripts

| Script                         | Purpose                                     |
| ------------------------------ | ------------------------------------------- |
| `check_file_size.py`           | Validate file sizes (prevent large commits) |
| `check_resource_thresholds.py` | Check resource usage thresholds             |

## Usage

Run them from `ai-service` on the files you changed:

```bash
source venv/bin/activate
python scripts/hooks/check_file_size.py app/models/core.py
python scripts/hooks/check_resource_thresholds.py app/models/core.py
```

Without file names, `check_file_size.py` checks nothing. `check_resource_thresholds.py` then checks every Python file in
`ai-service`, including the installed packages in `venv`.

## Configuration

`.pre-commit-config.yaml` lists both scripts for the `pre-commit` program. That doesn't work at the moment: `pre-commit`
starts in the repo root and doesn't find `scripts/hooks/` there.

## See Also

- `app/coordination/safeguards.py` - Runtime resource safeguards
- `app/config/constants.py` - Threshold constants
