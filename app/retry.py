"""How long a client waits after a refusal."""

from __future__ import annotations

import random

#: A client never waits longer than this, whatever the header says.
LONGEST_S = 60.0
#: Up to this share more, so that clients refused together do not come back together.
JITTER = 0.25


def retry_wait(header: str | None) -> float:
    """The time from `Retry-After`, never less, plus a random part. 1 s without a header."""
    try:
        asked = float(header or 1.0)
    except ValueError:      # the header may also hold a date, which our gateway never sends
        asked = 1.0
    return min(LONGEST_S, max(0.0, asked)) * (1 + JITTER * random.random())
