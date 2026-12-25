"""The one switch for every program that can use Amazon S3 by itself.

Tools for S3 that only a person starts, such as ``scripts/configure_s3_lifecycle.py`` and
``scripts/dynamic_space_manager.py --pull-s3``, don't ask it.
"""

import os

S3_SWITCH = "RINGRIFT_S3_ENABLED"


def s3_enabled() -> bool:
    """Whether programs may use Amazon S3. Off unless somebody switched it on."""
    return os.environ.get(S3_SWITCH, "").strip().lower() in ("1", "true", "yes", "on")
