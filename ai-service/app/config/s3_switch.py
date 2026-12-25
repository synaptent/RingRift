"""The one switch for everything that uses Amazon S3."""

import os

S3_SWITCH = "RINGRIFT_S3_ENABLED"


def s3_enabled() -> bool:
    """Whether programs may use Amazon S3. Off unless somebody switched it on."""
    return os.environ.get(S3_SWITCH, "").strip().lower() in ("1", "true", "yes", "on")
