"""The two booleans nobody logs: parse_ok and needs_human.

A serving dashboard answers "was the request served": status 200, TTFT,
tokens per second. None of that says whether the ANSWER was usable. An agent
that returns 200 with prose where a patch was asked for has not been served,
and every serving metric in the stack reports it as a success.

So two booleans travel back from the application to the control plane:

* `parse_ok` - the reply had the shape the caller asked for. A unified diff
  where a diff was wanted, JSON that loads where JSON was wanted.
* `needs_human` - the agent itself gave up, or asked a question, or refused.
  Shape alone cannot see this: "I cannot do this without more information"
  is well-formed prose and a failed turn.

They are deliberately separate. `parse_ok=False, needs_human=False` is a
model that garbled its output. `parse_ok=True, needs_human=True` is a model
that answered clearly that it will not answer. The fixes are different, and
one boolean would hide which one you have.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

#: Shapes a caller may ask for.
PATCH = "patch"
JSON = "json"
TEXT = "text"

#: Phrases that mean the agent stopped rather than finished. Matched on a
#: lowercased reply. This is a heuristic and is named as one: it will miss
#: politely-worded surrender and will not catch a wrong answer given
#: confidently, which is a different failure and not this one.
SURRENDER = (
    "i cannot",
    "i can't",
    "i am unable",
    "i'm unable",
    "unable to determine",
    "need more information",
    "more context is needed",
    "please clarify",
    "could you clarify",
    "as an ai",
    "i don't have access",
    "i do not have access",
    "insufficient information",
    "cannot proceed",
)

_DIFF_HEADER = re.compile(r"^(diff --git |--- |\+\+\+ |@@ )", re.MULTILINE)
_FENCE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class ReplyCheck:
    parse_ok: bool
    needs_human: bool
    #: Why, in a few words, so a failing run can be read without the reply.
    reason: str

    def to_dict(self) -> dict:
        return {
            "parse_ok": self.parse_ok,
            "needs_human": self.needs_human,
            "reason": self.reason,
        }


def _unfenced(text: str) -> str:
    """The contents of the first code fence, or the whole text."""
    match = _FENCE.search(text)
    return match.group(1) if match else text


def _looks_like_a_patch(text: str) -> bool:
    body = _unfenced(text)
    if not _DIFF_HEADER.search(body):
        return False
    # A header with no hunk is a description of a patch, not a patch.
    return "@@" in body or body.lstrip().startswith("diff --git")


def _loads(text: str) -> bool:
    try:
        json.loads(_unfenced(text).strip())
    except (ValueError, TypeError):
        return False
    return True


def surrendered(text: str) -> bool:
    low = text.lower()
    return any(phrase in low for phrase in SURRENDER)


def check_reply(text: str | None, *, expect: str = TEXT) -> ReplyCheck:
    """Judge one agent reply by shape, and by whether it gave up.

    An empty reply is both unparseable and a handover: nothing came back, so
    nobody can act on it but a person.
    """
    if not text or not text.strip():
        return ReplyCheck(False, True, "empty reply")

    gave_up = surrendered(text)

    if expect == PATCH:
        if not _looks_like_a_patch(text):
            # Either way a person has to look: nothing here can be applied.
            return ReplyCheck(
                False,
                True,
                "declined to patch" if gave_up else "asked for a patch, got prose",
            )
        return ReplyCheck(True, gave_up, "patch with a caveat" if gave_up else "patch")

    if expect == JSON:
        ok = _loads(text)
        if not ok:
            return ReplyCheck(False, True, "asked for JSON, got something else")
        return ReplyCheck(True, gave_up, "json")

    # Free text parses by definition. Only surrender can fail it.
    return ReplyCheck(True, gave_up, "declined" if gave_up else "text")
