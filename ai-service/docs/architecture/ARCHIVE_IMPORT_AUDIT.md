# Archive Import Audit

Updated December 29, 2026

## Experimental AI imports

The five deprecated AI modules below remain available for old scripts, experiments and
saved Python objects. The implementation lives in the app package. Both the public
app module and its archive counterpart use it, so installing the app without the
archive still provides the AI classes. Loading a pickle that names the old archive
path requires that path to be installed.

| Public module under `app.ai` | Implementation under `app.ai` | Older path under `archive.deprecated_ai` |
| ---------------------------- | ----------------------------- | ---------------------------------------- |
| `ebmo_ai`                    | `_deprecated_ebmo_ai`         | `ebmo_ai`                                |
| `ebmo_network`               | `_deprecated_ebmo_network`    | `ebmo_network`                           |
| `gmo_ai`                     | `_deprecated_gmo_ai`          | `gmo_ai`                                 |
| `gmo_v2`                     | `_deprecated_gmo_v2`          | `gmo_v2`                                 |
| `ig_gmo`                     | `_deprecated_ig_gmo`          | `ig_gmo`                                 |

The archive modules preserve their historical names, including network components
used in older model files. New Python objects use the implementation's module name.
In particular, the two newer GMO classes now resolve the game engine under `app`.
This change leaves factory defaults and experimental settings alone.

## Other compatibility imports

### `app/training/__init__.py` (updated December 2026)

`app.training` and `archive.deprecated_training.orchestrated_training` both
re-export `app._legacy_training_orchestrator`. The public package still
suppresses the deprecation warning. The archive path remains importable
without loading the training stack. Both names resolve the same stored state.

## Lambda Archive Audit

- Directory audited: `archive/lambda_scripts/`
- Active code references found: none
- Non-code references found:
  - `docs/EVENT_REFERENCE_AUTO.md`
- Action taken:
  - moved to `archive/deprecated_lambda/lambda_scripts/`
  - updated `EVENT_REFERENCE_AUTO.md` paths

## Archived Test Discovery

- Archive tests live under `tests/archive/`
- Existing guard:
  - `tests/archive/conftest.py` sets `collect_ignore_glob = ["**/*.py"]`
- Additional guard added:
  - `pytest.ini` now sets `norecursedirs = tests/archive`

This keeps archived tests out of normal discovery even if a future refactor
changes directory-local `conftest.py` behavior.
