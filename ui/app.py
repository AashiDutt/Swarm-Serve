"""Watch a swarm of coding agents work on one task.

    streamlit run ui/app.py

It needs the gateway on :8080 with its engines. `python -m benchmarks.serve`
starts both, or stubs of them with --stub.
"""

from __future__ import annotations

import asyncio
import difflib
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import streamlit as st  # noqa: E402

from app.tasks.dataset import Task, load_tasks, materialise  # noqa: E402
from app.tasks.sandbox import isolation  # noqa: E402
from app.workload import AGENTS_PER_SWARM, Job, read_load, run_job, swarm_size  # noqa: E402
from benchmarks.stack import get, series  # noqa: E402


class Session:
    """One swarm on one task, in its own thread. The page only reads it."""

    def __init__(self, task: Task, size: int, url: str, slo_s: float) -> None:
        self.task, self.size, self.url, self.slo_s = task, size, url, slo_s
        self.events: list[dict] = []
        self.calls: list[dict] = []
        self.outcome = None
        self.error: str | None = None
        self.work = Path(tempfile.mkdtemp(prefix="ui-swarm-"))
        self.began = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        async def go():
            async with httpx.AsyncClient() as client:
                return await run_job(
                    Job(0, 0, self.task, 0.0, False), url=self.url, run_id=f"ui{int(time.time())}",
                    size=self.size, client=client, record=self.calls.append,
                    clock=lambda: time.monotonic() - self.began, slo_s=self.slo_s,
                    emit=self.events.append, keep=self.work,
                )
        try:
            self.outcome = asyncio.run(go())
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    @property
    def busy(self) -> bool:
        return self.thread.is_alive()

    def agents(self) -> list[dict]:
        rows = {n: {"Agent": n, "State": "starting", "Step": 0, "Last tool": "", "Refusals": 0,
                    "TTFT (s)": None, "Tokens": 0} for n in range(self.size)}
        for e in list(self.events):
            row = rows.get(e.get("agent"))
            if row is None:
                continue
            if e["kind"] == "request":
                row["Step"] = e["step"] + 1
                if e["state"] == "sent":
                    row["State"] = "waiting for the model"
                elif e["state"] == "served":
                    row["State"] = "thinking done"
                    row["TTFT (s)"] = e["ttft_s"] and round(e["ttft_s"], 2)
                    row["Tokens"] += e["tokens"]
                elif e["state"] != "cancelled":
                    row["State"], row["Refusals"] = f"refused: {e['state']}", row["Refusals"] + 1
            elif e["kind"] == "tool":
                row["State"], row["Last tool"] = "using a tool", e["tool"]
            elif e["kind"] == "agent":
                row["State"] = {"finish": "finished", "steps": "out of steps"}.get(e["state"], e["state"])
        return list(rows.values())

    def diff(self) -> str:
        best = next((e["best"] for e in self.events if e["kind"] == "task"), None)
        if best is None:
            return ""
        before = materialise(self.task, self.work / "before")
        after, out = self.work / f"agent-{best}", []
        for path in sorted({p.relative_to(r) for r in (before, after) for p in r.rglob("*.py")}):
            if path.parts[0] == "tests":
                continue
            a, b = ([] if not (r / path).exists() else (r / path).read_text().splitlines(True)
                    for r in (before, after))
            out += difflib.unified_diff(a, b, f"a/{path}", f"b/{path}")
        return "".join(line if line.endswith("\n") else line + "\n" for line in out)


def gateway_panel(url: str) -> None:
    page = get(f"{url}/metrics", 2)
    if page is None:
        st.error(f"No gateway at {url}. Start one with `python -m benchmarks.serve --stub`.")
        return
    cells = st.columns(5)
    for cell, (label, name) in zip(cells, (
        ("Requests", "orch_requests_total"), ("Admitted", "orch_dispatch_total"),
        ("Queued now", "orch_gateway_queue_depth"), ("Refused", "orch_shed_total"),
        ("Cancelled", "orch_cancelled_total"),
    )):
        cell.metric(label, f"{series(page, name) or 0:g}")
    st.caption("Counted by the gateway since it started, over all of its clients.")


def result_panel(run: Session) -> None:
    out = run.outcome
    if run.error:
        st.error(run.error)
        return
    text = {
        "solved": "Solved: the hidden check passed.",
        "wrong": "Not solved: the hidden check or the repository's own tests failed.",
        "no_answer": "Not solved: no agent finished with a change.",
        "expired": f"Not solved: nothing was ready after {run.slo_s:g} s.",
        "ungraded": "Finished. There is no hidden test for your own task, so read the diff.",
    }[out.outcome]
    (st.success if out.outcome == "solved" else st.info if out.outcome == "ungraded" else st.warning)(text)
    served = [c for c in run.calls if c["status"] == 200]
    cells = st.columns(4)
    cells[0].metric("Time", "n/a" if out.latency_s is None else f"{out.latency_s:.1f} s")
    cells[1].metric("Model calls", len(run.calls))
    cells[2].metric("Tokens", f"{sum(c['prompt_tokens'] + c['output_tokens'] for c in served):,}")
    own = {None: "not run", True: "passed", False: "failed"}
    cells[3].metric("Repository's tests", own[out.regression_passed])
    if diff := run.diff():
        st.subheader("Diff")
        st.code(diff, language="diff")


def main() -> None:
    st.set_page_config("Agent swarm on one GPU", layout="wide")
    st.title("Agent swarm on one GPU")
    tasks = {t.id: t for t in load_tasks()}
    with st.sidebar:
        url = st.text_input("Gateway", "http://127.0.0.1:8080")
        source = st.radio("Task", ["From the dataset", "My own"])
        if source == "My own":
            repo = st.text_input("Repository folder", placeholder="/path/to/a/python/project")
            prompt = st.text_area("What should the agents do?")
            task = Task("own-task", str(Path(repo).expanduser()), "feature", "Your task", prompt) \
                if repo and prompt else None
            if task and not task.repo_path.is_dir():
                st.error("That folder does not exist.")
                task = None
        else:
            task = tasks[st.selectbox("Which one", list(tasks),
                                      format_func=lambda i: f"{i}: {tasks[i].title}")]
        choice = st.selectbox("Agents", ["Adapt to the load", 1, 3, 5])
        slo = st.number_input("Time limit (s)", 10, 600, 120)
        run = st.session_state.get("run")
        if st.button("Start", type="primary", disabled=task is None or bool(run and run.busy)):
            size = swarm_size(read_load(url)) if isinstance(choice, str) else choice
            st.session_state.run = Session(task, min(size, AGENTS_PER_SWARM), url, float(slo))
            st.rerun()
        st.caption(f"Agents work on a copy. Tests run in a sandbox. Network block: {isolation()}.")

    run = st.session_state.get("run")

    @st.fragment(run_every=0.5 if run and run.busy else None)
    def live() -> None:
        gateway_panel(url)
        if run is None:
            if task:
                st.subheader(task.title)
                st.write(task.prompt)
            return
        st.subheader(run.task.title)
        st.write(run.task.prompt)
        st.dataframe(run.agents(), hide_index=True, width="stretch")
        tools = [e for e in list(run.events) if e["kind"] == "tool"]
        with st.expander(f"Tool calls ({len(tools)})", expanded=run.busy):
            for e in reversed(tools[-40:]):
                st.markdown(f"**Agent {e['agent']}** `{e['tool']}`")
                st.code(f"{e['arguments']}\n\n{e['output']}", language=None)
        if run.busy:
            st.session_state.was_busy = True
        elif st.session_state.pop("was_busy", False):
            st.rerun()          # once more, to stop the refresh

    live()
    if run and not run.busy:
        result_panel(run)


main()
