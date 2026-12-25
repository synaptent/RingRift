"""The one switch for every return to an older network that no person has approved."""

import os

ROLLBACK_SWITCH = "RINGRIFT_AUTO_ROLLBACK"


def may_roll_back_automatically() -> bool:
    """Whether programs may return to an older network by themselves. Off unless somebody switched it on.

    Every automatic route asks here before it changes anything. While the switch is off, it
    proposes or reports the return instead. One that a person asks for or approves needs no switch.
    """
    return os.environ.get(ROLLBACK_SWITCH, "").strip().lower() in ("1", "true", "yes", "on")
