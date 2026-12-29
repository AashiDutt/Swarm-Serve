"""One coding agent: a turn loop over six tools, through the gateway.

TinyHarness schedules the team (`SwarmController` over its `run_team`). The
turn loop is this small one and not TinyHarness's own, for two measured
reasons: its default prompt is about 2,500 tokens, nearly a third of the
8,192-token window; and it names the working directory, so two agents in two
work trees would not share a token prefix and prefix caching would have
nothing to share.

Prompt order is fixed: run line, rules and tool schemas (the same for every
agent in a run), then the task (the same for every agent on that task), then
what this agent did. Leading tokens are therefore shared as far as possible.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.retry import retry_wait
from app.tasks.dataset import Task
from app.tasks.sandbox import run_pytest

MAX_STEPS = 14
MAX_TOKENS = 1_024
CONTEXT = 8_192
READ_LINES = 160
OUTPUT_CHARS = 2_500
#: Refusals worth another try, and how many tries.
RETRY = {429, 502, 503, 529}
TRIES = 4
#: The same call with the same result this many times is an agent that is stuck.
STUCK = 3

RULES = """You are a coding agent in a small Python repository.
Work in short steps. Use the tools; do not describe what you would do.
- Read a file before you change it. Change it with `replace`, using text copied exactly from the file.
- Change only what the task needs. Files under tests/ are read-only.
- After a change, call `run_tests`. If a test fails, read the failure and fix the cause.
- Call `finish` when the task is done. For a question, put only the answer in `answer`."""


#: pytest prints how long it took. That is not a different result.
_TIME = re.compile(r"in \d+\.\d+s")

NUDGE = "Use a tool. Call `finish` if the task is done."


def _tool(name: str, description: str, **props: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "integer" if k == "start" else "string",
                                   "description": v} for k, v in props.items()},
                "required": [k for k in props if k != "start"],
            },
        },
    }


TOOLS = [
    _tool("read_file", "Show a file with line numbers.",
          path="Path from the repository root.", start="First line to show. Default 1."),
    _tool("search", "Find a regular expression in every Python file.", pattern="The expression."),
    _tool("replace", "Replace one exact piece of text in a file.", path="Path of the file.",
          old="Text to replace. It must occur exactly once.", new="The new text."),
    _tool("write_file", "Create a file, or replace all of it.", path="Path of the file.",
          content="The whole new content."),
    _tool("run_tests", "Run the repository's own tests."),
    _tool("finish", "End the task.", answer="A summary, or the answer to the question."),
]
REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}


class ToolFailed(Exception):
    """Something the model should read and recover from."""


class Claims:
    """Who may change which file, when agents share a task. The first agent to
    change a file owns it, so the changes can always be put together. No plan
    can know every file at the start, so a plan does not decide this."""

    def __init__(self) -> None:
        self.owner: dict[str, int] = {}
        #: An agent starts from the finished work of these agents, so it may
        #: change their files again.
        self.builds_on: dict[int, set[int]] = {}
        self.refused = 0
        self._lock = threading.Lock()

    def take(self, path: str, agent: int) -> bool:
        with self._lock:
            owner = self.owner.setdefault(path, agent)
            if owner != agent and owner not in self.builds_on.get(agent, ()):
                self.refused += 1
                return False
            self.owner[path] = agent
            return True


def failing_tests(output: str) -> frozenset[str]:
    """The names in pytest's summary."""
    return frozenset(re.findall(r"^(?:FAILED|ERROR) (\S+)", output, re.M))


def newly_broken(now: frozenset[str], before: frozenset[str]) -> frozenset[str]:
    """Tests that fail now and passed before. A test file that could not even
    be imported had hidden its tests, so those are not new failures."""
    return frozenset(t for t in now - before if t.split("::")[0] not in before)


class Tools:
    """The six tools, confined to one work tree."""

    def __init__(
        self, tree: Path, *, failed_before: frozenset[str] | None = None,
        claims: Claims | None = None, agent: int = 0,
    ) -> None:
        self.tree = Path(tree).resolve()
        self.claims, self.agent = claims, agent
        #: The tests that failed before anyone changed anything. With it,
        #: `run_tests` shows every failure and what the change did to them.
        self.failed_before = failed_before
        self.edits = 0
        self.tests_passed = False
        self.answer: str | None = None

    def _path(self, name: str, *, write: bool = False) -> Path:
        path = (self.tree / name).resolve()
        if not path.is_relative_to(self.tree):
            raise ToolFailed("that path is outside the repository")
        rel = path.relative_to(self.tree)
        if write and (rel.parts[:1] == ("tests",) or rel.name == "conftest.py" or path.suffix != ".py"):
            raise ToolFailed("only Python source files can be changed, not the tests")
        return path

    def read_file(self, path: str, start: int = 1) -> str:
        file = self._path(path)
        if not file.is_file():
            raise ToolFailed(f"no file {path}. Files: {', '.join(file_list(self.tree))}")
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        first = max(1, int(start or 1))
        shown = lines[first - 1:first - 1 + READ_LINES]
        out = "\n".join(f"{i}| {line}" for i, line in enumerate(shown, first))
        rest = len(lines) - (first - 1 + len(shown))
        return out + (f"\n({rest} more lines)" if rest > 0 else "")

    def search(self, pattern: str) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolFailed(f"bad expression: {exc}") from None
        hits = [
            f"{name}:{i}: {line.strip()}"
            for name in file_list(self.tree)
            for i, line in enumerate((self.tree / name).read_text(errors="replace").splitlines(), 1)
            if rx.search(line[:500])
        ]
        return "\n".join(hits[:40]) or "no match"

    def replace(self, path: str, old: str, new: str) -> str:
        file = self._path(path, write=True)
        if not file.is_file():
            raise ToolFailed(f"no file {path}")
        text = file.read_text(encoding="utf-8")
        n = text.count(old) if old else 0
        if n != 1:
            raise ToolFailed(f"`old` occurs {n} times in {path}. Copy more of the exact text, "
                             "without the line numbers.")
        return self._write(file, text.replace(old, new))

    def write_file(self, path: str, content: str) -> str:
        return self._write(self._path(path, write=True), content)

    def _write(self, file: Path, text: str) -> str:
        name = str(file.relative_to(self.tree))
        if self.claims and not self.claims.take(name, self.agent):
            raise ToolFailed(f"another agent is changing {name} for its own part. Leave that file.")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
        self.edits += 1
        self.tests_passed = False
        return "changed"

    def run_tests(self) -> str:
        every = self.failed_before is not None
        ok, out = run_pytest(self.tree / "tests", self.tree, every_failure=every)
        self.tests_passed = ok
        if not every or ok:
            return out[-OUTPUT_CHARS:]
        now = failing_tests(out)
        head = [
            f"{label}: {', '.join(sorted(names)) or 'none'}" for label, names in (
                ("Repaired by your change", self.failed_before - now),
                ("Broken by your change", newly_broken(now, self.failed_before)),
                ("Failed before and still fail", now & self.failed_before))
        ]
        return "\n".join(head) + "\n\n" + out[-(OUTPUT_CHARS - 600):]

    def finish(self, answer: str) -> str:
        self.answer = answer
        return "done"


def file_list(tree: Path) -> list[str]:
    return sorted(str(p.relative_to(tree)) for p in tree.rglob("*.py"))


@dataclass
class Call:
    """One model call as the client saw it. The analyser reads these rows."""

    request_id: str
    swarm: int
    agent: int
    task_id: str
    index: int
    workload: str
    background: bool
    sent_s: float
    attempt: int = 0
    status: int = 0
    reason: str | None = None
    ttft_s: float | None = None
    tpot_s: float | None = None
    total_s: float = 0.0
    prompt_tokens: int = 0
    max_tokens: int = MAX_TOKENS
    output_tokens: int = 0
    cached_tokens: int | None = None
    #: The reply was a well-formed call of a real tool with its arguments.
    parse_ok: bool | None = None
    needs_human: bool = False
    role: str = "coder"


@dataclass
class Result:
    agent: int
    edits: int = 0
    steps: int = 0
    tests_passed: bool = False
    answer: str | None = None
    #: finish | steps | stuck | refused | cancelled | error
    ended: str = "steps"
    tokens: int = 0

    @property
    def usable(self) -> bool:
        """Worth stopping the other agents for. Never looks at hidden tests."""
        return self.ended == "finish"


@dataclass
class Agent:
    task: Task
    tree: Path
    url: str
    swarm: int
    number: int
    run_id: str
    client: httpx.AsyncClient
    record: Callable[[dict], None]
    clock: Callable[[], float] = time.monotonic
    background: bool = False
    timeout_s: float = 60.0
    emit: Callable[[dict], None] = lambda event: None
    messages: list[dict] = field(default_factory=list)
    #: The last line of the opening message, when it is not the race's.
    note: str = ""
    max_steps: int = MAX_STEPS
    #: Sampling seed. The agent's number when not given.
    seed: int | None = None
    failed_before: frozenset[str] | None = None
    claims: Claims | None = None
    stop_when_stuck: bool = False
    #: Batch work that is refused waits and asks again until the task's time is
    #: over. Without this, four refusals in 20 s ended the task.
    patient: bool = False
    role = "coder"
    required = REQUIRED

    @property
    def name(self) -> str:
        return f"{self.run_id}-s{self.swarm}-{self.task.id}-a{self.number}"

    def opening(self) -> list[dict]:
        kind = "Answer this question" if self.task.family == "repo_qa" else "Do this task"
        return [
            # The run line comes first, so no run is served from the cache
            # that an earlier run left in the engine.
            {"role": "system", "content": f"Run {self.run_id}.\n{RULES}"},
            {"role": "user", "content": (
                f"{kind}: {self.task.prompt}\n\nFiles:\n" + "\n".join(file_list(self.tree)[:150])
                + "\n\n" + (self.note or f"You are agent {self.number}. "
                            "Others work on the same task alone.")
            )},
        ]

    async def run(self) -> Result:
        tools = Tools(self.tree, failed_before=self.failed_before, claims=self.claims,
                      agent=self.number)
        result = Result(self.number)
        seen: Counter = Counter()
        self.messages = self.opening()
        try:
            for step in range(self.max_steps):
                message = await self._ask(step)
                if message is None:
                    result.ended = "refused"
                    break
                result.steps += 1
                self.messages.append(message)
                calls = message.get("tool_calls")
                if not calls:
                    self.messages.append({"role": "user", "content": NUDGE})
                    continue
                for call in calls:
                    fn = call["function"]
                    output = await asyncio.to_thread(use, tools, fn["name"], fn["arguments"])
                    self.emit({"kind": "tool", "agent": self.number, "tool": fn["name"],
                               "arguments": fn["arguments"][:400], "output": output[:800]})
                    self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                          "content": output})
                    seen[fn["name"], fn["arguments"], _TIME.sub("", output)] += 1
                if tools.answer is not None:
                    result.ended = "finish"
                    break
                if self.stop_when_stuck and max(seen.values(), default=0) >= STUCK:
                    result.ended = "stuck"
                    break
        except asyncio.CancelledError:
            result.ended = "cancelled"
            raise
        finally:
            result.edits, result.tests_passed = tools.edits, tools.tests_passed
            result.answer = tools.answer
            self.emit({"kind": "agent", "agent": self.number, "state": result.ended,
                       "steps": result.steps, "tests_passed": result.tests_passed})
        return result

    async def _ask(self, step: int) -> dict | None:
        """One turn, with retries. None when the gateway would not serve it."""
        attempt = 0
        while attempt < TRIES or self.patient:
            call, message, wait = await self._send(step, attempt)
            attempt += 1
            if message is not None:
                return message
            if call.reason in ("over_model_len", "prompt_too_long") and self._shorten():
                continue
            if call.status not in RETRY:
                return None
            await asyncio.sleep(wait)
        return None

    def _shorten(self) -> bool:
        """Drop the oldest long tool output. This breaks the cached prefix, so
        it is done only when the window is really full."""
        for message in self.messages[2:-2]:
            if message["role"] == "tool" and len(message["content"]) > 200:
                message["content"] = "(removed to save space; read it again if needed)"
                return True
        return False

    async def _send(self, step: int, attempt: int) -> tuple[Call, dict | None, float]:
        call = Call(
            request_id=f"{self.name}-t{step}-{attempt}", swarm=self.swarm, agent=self.number,
            task_id=self.task.id, index=step, workload=self.task.family,
            background=self.background, sent_s=round(self.clock(), 4), attempt=attempt,
            role=self.role,
        )
        self.emit({"kind": "request", "agent": self.number, "state": "sent", "step": step})
        started = time.monotonic()
        text, pieces, wait = [], [], 1.0
        last: float | None = None
        try:
            async with self.client.stream(
                "POST", f"{self.url}/v1/chat/completions", json=self._payload(call),
                headers=self._headers(), timeout=httpx.Timeout(self.timeout_s + 30, connect=10),
            ) as resp:
                call.status = resp.status_code
                if resp.status_code != 200:
                    body = json.loads(await resp.aread() or b"{}")
                    error = body.get("error") or {}
                    call.reason = error.get("code") or error.get("type")
                    wait = retry_wait(resp.headers.get("Retry-After"))
                else:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                            continue
                        chunk = json.loads(line[5:])
                        if error := chunk.get("error"):
                            call.status = 502
                            call.reason = error.get("code") or "stream_broken"
                            break
                        if usage := chunk.get("usage"):
                            call.prompt_tokens = usage.get("prompt_tokens") or 0
                            call.output_tokens = usage.get("completion_tokens") or 0
                            details = usage.get("prompt_tokens_details") or {}
                            call.cached_tokens = details.get("cached_tokens")
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if delta.get("content") or delta.get("tool_calls"):
                                last = time.monotonic() - started
                                if call.ttft_s is None:
                                    call.ttft_s = last
                            text.append(delta.get("content") or "")
                            pieces += delta.get("tool_calls") or []
        except asyncio.CancelledError:
            call.status, call.reason = 499, "cancelled"
            raise
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            call.status, call.reason = 0, type(exc).__name__
        finally:
            call.total_s = time.monotonic() - started
            if call.output_tokens > 1 and call.ttft_s is not None and last is not None:
                call.tpot_s = (last - call.ttft_s) / (call.output_tokens - 1)
            message = None
            if call.status == 200:
                message, call.parse_ok = assemble("".join(text), pieces, self.required)
            self.record(asdict(call))
            self.emit({"kind": "request", "agent": self.number, "step": step,
                       "state": "served" if call.status == 200 else (call.reason or "failed"),
                       "ttft_s": call.ttft_s, "total_s": call.total_s,
                       "tokens": call.prompt_tokens + call.output_tokens})
        return call, message, wait

    def _payload(self, call: Call) -> dict[str, Any]:
        return {
            "id": call.request_id,
            "model": "text",
            "tenant": f"batch-{self.swarm}" if self.background else f"swarm-{self.swarm}",
            "priority": 1 if self.background else 0,
            "timeout_s": self.timeout_s,
            "stream": True,
            "max_tokens": MAX_TOKENS,
            # The pinned sampling. The seed is the agent's number, or five
            # agents on one task would write the same answer five times.
            "temperature": 0.2, "top_p": 0.9, "seed": self.number if self.seed is None else self.seed,
            "messages": self.messages,
            "tools": TOOLS,
            # After a turn with no tool call, make the engine produce one. The
            # first GPU trial had agents repeat the same sentence for ten
            # turns, whatever they were told.
            "tool_choice": "required" if self.messages[-1].get("content") == NUDGE else "auto",
        }

    def _headers(self) -> dict[str, str]:
        return {
            "X-Session-ID": f"{self.run_id}-s{self.swarm}", "X-Agent-ID": self.name,
            "X-Agent-Role": self.role, "X-Task": self.task.family,
        }


def assemble(
    text: str, pieces: list[dict], required: dict[str, list[str]] | None = None,
) -> tuple[dict, bool]:
    """The assistant message, and whether it is a usable tool call."""
    calls: dict[int, dict] = {}
    for piece in pieces:
        i = int(piece.get("index") or 0)
        call = calls.setdefault(i, {"id": "", "type": "function",
                                    "function": {"name": "", "arguments": ""}})
        call["id"] = piece.get("id") or call["id"] or f"call_{i}"
        fn = piece.get("function") or {}
        call["function"]["name"] = fn.get("name") or call["function"]["name"]
        call["function"]["arguments"] += fn.get("arguments") or ""
    message: dict = {"role": "assistant", "content": text}
    if not calls:
        return message, False
    ordered = [calls[i] for i in sorted(calls)]
    ok = all(_arguments(c["function"]["name"], c["function"]["arguments"], required)[1] is None
             for c in ordered)
    for call in ordered:
        try:
            json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            # The engine parses these on the next turn and would refuse the
            # whole conversation because of one bad call.
            call["function"]["arguments"] = "{}"
    message["tool_calls"] = ordered
    return message, ok


def _arguments(
    name: str, raw: str, required: dict[str, list[str]] | None = None,
) -> tuple[dict, str | None]:
    required = required or REQUIRED
    if name not in required:
        return {}, f"no tool {name!r}; have {', '.join(required)}"
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}, "the arguments were not valid JSON"
    if not isinstance(args, dict):
        return {}, "the arguments must be an object"
    missing = [k for k in required[name] if k not in args]
    return args, f"missing arguments: {', '.join(missing)}" if missing else None


def use(tools: Tools, name: str, raw: str) -> str:
    args, problem = _arguments(name, raw)
    if problem:
        return f"error: {problem}"
    allowed = {"read_file": ("path", "start")}.get(name, REQUIRED[name])
    try:
        return getattr(tools, name)(**{k: args[k] for k in allowed if k in args})
    except ToolFailed as exc:
        return f"error: {exc}"
    except (OSError, ValueError, TypeError) as exc:
        return f"error: {type(exc).__name__}: {exc}"
