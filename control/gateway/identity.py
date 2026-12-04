"""Who made this request: the session, and which agent in it.

This is the **join key**. TinyHarness already writes an append-only agent-level
trace (`agent/transcript.py`) and already sends the identity of the calling
agent as request headers when a provider sets `send_ids = true`
(`llm/identity.py`). The gateway writes the request-level record. Neither is
useful alone: the agent trace does not know which replica served the call, and
the gateway does not know which agent of which swarm asked. `X-Agent-ID`
joins them.

So this module only *reads* headers. It never invents an identity. A request
that arrives without `X-Agent-ID` cannot be joined to any agent, and that is
counted (`orch_requests_unattributed_total`) rather than papered over with a
placeholder id, which would join one trace to the wrong agent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

#: The headers TinyHarness sends. Spelling fixed by `tinyharness/llm/identity.py`;
#: HTTP header names are case-insensitive, so lookup is lowercased.
SESSION = "x-session-id"
AGENT = "x-agent-id"
PARENT = "x-parent-agent-id"
ROLE = "x-agent-role"
NAME = "x-agent-name"
TASK = "x-task"
#: Not TinyHarness's. The harness sets it per run so the request-level record
#: carries the policy the agent was running under.
POLICY = "x-policy-version"


@dataclass(frozen=True)
class Identity:
    """The calling agent, as it described itself.

    `agent` is the join key and is never empty: an Identity exists only when
    the header did.
    """

    agent: str
    session: str = ""
    parent: str = ""
    role: str = ""
    name: str = ""
    task: str = ""
    policy_version: str = ""

    def to_event(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent,
            "session_id": self.session or None,
            "parent_agent_id": self.parent or None,
            "agent_role": self.role or None,
            "agent_name": self.name or None,
            "task": self.task or None,
            "policy_version": self.policy_version or None,
        }


def _get(headers: Mapping[str, Any] | Any, key: str) -> str:
    """Read one header from either a `dict` or an `email.message.Message`.

    `http.server` hands over the latter, whose `get` is already
    case-insensitive. A plain dict's is not, and `"x-agent-id".title()` is
    `X-Agent-Id`, which does not match the `X-Agent-ID` TinyHarness sends. So
    a mapping is scanned with both sides lowercased rather than guessed at.
    """
    getter = getattr(headers, "get", None)
    if getter is not None and (value := getter(key)):
        return str(value).strip()
    items = getattr(headers, "items", None)
    if items is None:
        return ""
    for name, value in items():
        if str(name).lower() == key:
            return str(value).strip()
    return ""


def from_headers(headers: Mapping[str, Any] | Any | None) -> Identity | None:
    """Parse an identity, or None when the caller sent no agent id.

    None is a real answer, not a failure. A load generator, a smoke test or a
    curl by hand has no agent, and pretending otherwise would corrupt the join.
    """
    if headers is None:
        return None
    agent = _get(headers, AGENT)
    if not agent:
        return None
    return Identity(
        agent=agent,
        session=_get(headers, SESSION),
        parent=_get(headers, PARENT),
        role=_get(headers, ROLE),
        name=_get(headers, NAME),
        task=_get(headers, TASK),
        policy_version=_get(headers, POLICY),
    )


#: Tenants the gateway prices and sheds separately (defect 6). The optimizer's
#: own benchmarking traffic runs as `batch`, so it is the traffic that gets
#: shed first and never the interactive traffic a result depends on.
BATCH = "batch"
INTERACTIVE = "interactive"
