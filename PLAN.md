# PLAN.md: many coding-agent swarms sharing one small GPU

This replaces the earlier two-GPU plan, which is in git history (`f7c8ea6`).

| Layer | Status |
|---|---|
| 1 to 7, on the laptop | done and rehearsed on stub engines |
| 8 to 11, on the GPU | done in two sessions, 2026-12-28 and 2026-12-29. See `report/` |

**Revised 2026-12-28 after two outside reviews.** The GPU part is now 12 runs
and 3 proof sessions, in `experiments/capstone.yaml`, for 3 to 4 GPU hours.
That replaces steps 8 to 11 below, and `DESIGN.md` Part 3 gives the reasons.
The older text stays as the record of what was planned.

## Context

The final asks for an app, a control plane that decides what enters the GPU, and proof from a real GPU. We agreed on one GPU, two workers that each do prefill and decode, and swarms of up to 5 agents that fix code. The optimizer is cut (see Scope).

The repo has most of the pieces, but reading the code turned up gaps that the earlier plan missed:

- **We cannot measure our own first-word time.** `serve.py` sends the whole answer at the end, so the TTFT that the agent library records is really total time. The dashboard shows only vLLM's TTFT, which starts after our admit, place and queue steps. The gateway's effect is invisible.
- **Agents can't use tools through the gateway.** `control/router/pools.py` never forwards tool definitions and drops tool calls from replies.
- **Our queue never holds anything.** `admission.py` records a request, then forwards it immediately. `pop_next` is never used by the gateway.
- **A closed connection doesn't cancel work.** `VLLMWorker.abort` does nothing.
- **Eviction ghosts are live.** The router reads prefix records from the store (`remember_prefix` / `prefix_map` in `control/store/cache.py`). They only grow, nothing drops one when vLLM evicts it, and they outlive a removed or restarted worker. `KVBus.evict` does not touch them.
- **Cv² is never measured.**
- **No model-driven agent run exists.** `app/tasks/runner.py` has only a do-nothing solver and an oracle.
- **Correction:** `timeout_queue` does fire today (`router.py`), but only from an estimate at placement. `p99_spread` never fires.

## Hardware and model

| Choice | Decision | Why |
|---|---|---|
| GPU | **1 x RTX A6000, 48 GB, on Lambda**, listed at $1.09/hour | Existing scripts target Lambda, and it is a normal machine we can log into |
| Fallback | **Modal L40S, 48 GB**, listed at about $1.99/hour plus CPU and memory | Same memory, so the design holds. Used if Lambda has no stock |
| Not 24 GB | | Two model copies need about 15 GB, plus overhead, leaving little for agents |
| Model | **Qwen3-4B-Instruct-2507**, bf16, revision `cdbee75f17c01a7cc42f958dc650907174af0554` | Small enough for two copies; we expect good tool calling and will test it |
| Backup model | Qwen2.5-3B-Instruct | A quarter of the KV cost. Used if the main model gets under 90% valid tool calls |
| Engine | vLLM, one pinned version, two processes on ports 8000 and 8001 | Two real workers, each with its own metrics |

We pick one GPU before measuring and never mix results from both. A Lambda listing is not a stock guarantee, so check first.

**Paper sizing per worker** (42.5% of the GPU each, 144 KiB per token, 4,500-token agents, 1,500 shared):

These are simultaneous resident sequences, which means requests that hold KV at
the same moment. An agent that runs a tool holds none, so the number of agents
that can be active is higher.

| Pool | Tokens per worker | Sequences on both workers, no reuse | With reuse |
|---|---|---|---|
| Full | about 82,600 | 36 | 54 |
| 40% | about 33,000 | 14 | 20 |

- Maximum length is 8,192. Seats are fixed at **32 per worker in every profile**, so only KV changes. Prediction: KV runs out first.
- `derive()` used to set 48/24/8 seats, against its own "only KV differs" comment. Layer 1 fixed it.
- The two workers share computing power with no isolation, so contention is in every number. See Rules set before the run.

**Continuous batching:** vLLM does this by default, separately inside each worker. We use it and do not rebuild it. We set two limits and defend them in the Part 5 notebook:

- `max-num-seqs` = 32: how many requests may run together.
- `max-num-batched-tokens`: tokens processed per step. Start at the pinned vLLM version's default, record its value, and try one lower value during bring-up to see whether answers flow more smoothly while long prompts are read. Then freeze it. Check whether chunked prefill is on at the same time.

Proof on the GPU: `vllm:num_requests_running` rises above 1, and a short request that arrives during a long one finishes first.

## Build order

Each layer goes: explain the idea, you predict, build it with tests, see it work, write that part of `DESIGN.md`, then **stop for your questions**. Work happens on a branch with one commit per layer.

**Laptop, no GPU cost**

1. **Capacity (finish).** Extend `control/capacity.py` to two workers per GPU. Update `pins.derive()`, its tests, `STACK.md`, `PLAN.md` and `DESIGN.md` to this design.
2. **Request path: make our own TTFT measurable.** This is why the layer exists.
   - Stream each piece as it arrives. Add `orch_ttft_seconds` by tenant, from request received to first text **or tool call** sent, split into admit, queue and engine time. Show it beside vLLM's TTFT.
   - Carry tools and tool calls through `types.py`, `pools.py`, `serve.py` and `overflow.py`, and count tool definitions in the token estimate.
   - Cancel at the engine when the client leaves.
3. **Guard and admit.** Keep the existing checks. Add `p99_spread`: refuse background work when live users' p99 `orch_ttft_seconds` exceeds its target. The target stays unset until measured, and an unset target never fires. Move per-request state (`_estimate`) off the shared gateway object.
4. **Place.** Include our queue depth in the load score that `p2c` actually uses. Separate prefix records by tenant and cover more than 256 characters. Compare turn-taking, least-loaded and prefix-aware.
   **Fix ghosts:** have vLLM report cached tokens per request, and compare them with what the router expected. If far fewer were cached, count a ghost (`orch_prefix_ghost_total`) and correct or drop that store record. Clear all of a worker's records when it restarts. Keep a switch to turn the fix off for the demo.
5. **Queue.** One gateway queue per worker, with a limit on work already sent to vLLM. Reuse `pop_next` (earliest deadline, with aging) and put live users first. Drop expired work as `timeout_queue`. Never move a placed request to the other worker.
6. **The app.** Add a solver that runs `SwarmController` through the gateway, and a load runner for 1, 3 or 5 swarms at once. Record `parse_ok` and `needs_human`. Each technique gets an on/off switch. Compute Cv² of service time from the join log, and add a timed-arrival mode for the load curve.
7. **Cluster files, dashboards, notebook.** Two manifests on GPU 0 with tool-calling flags. Fix the launcher and `budget_guard.sh` for one GPU. Correct GPU panels, add four alerts, and lay out the nine Part 5 questions in `notebook/part5.ipynb`.

**Gate:** a full 25-agent dry run passes against a local stub that speaks vLLM's API, and predictions plus the rules below are written in `DESIGN.md`. No GPU is rented before this.

**On the GPU** (planning allowance 13 hours, about $14 on Lambda before tax or $26 plus CPU and memory on Modal; stop at $30)

8. **Bring-up (3 h).** Start workers one after the other, set equal KV pools explicitly, smoke-test each engine, then the gateway. Pin versions, confirm price and stock at booking, measure worker A alone and again while B is busy to size contention, test tool calls on the 8 pilot tasks, and replace the assumed agent size with measured lengths.
9. **Main experiment (6 h).** At the 40% pool:

   | Agents at once | Runs |
   |---|---|
   | 5 | No controls vs all controls |
   | 15 | Prefix reuse off vs on |
   | 25 | Add one technique at a time: none, placement, refusals, priority queue, adaptive swarms |

   Three repeats of every comparison, about 8 minutes per run, same tasks, with the order of settings rotated.
   Four showcases run alongside it:

   - **Load balancing:** 25 agents with turn-taking, least-loaded and prefix-aware placement. Compare first-word time, prefix hits and how evenly work is spread.
   - **Parallelism:** one full-size worker vs two half-size workers, same total GPU memory share, same traffic and the same 64 seats in total (one worker with 32 seats would run out of seats before KV). Prediction: one worker is faster because it holds one model copy, while two give routing and a backup if one process fails. This is data parallelism on a shared chip, so we don't claim a speedup. Tensor parallelism needs more than one GPU and is out of scope.
   - **Cv² and our own load curve:** timed arrivals at about five load levels. Plot measured slowdown against load, beside the textbook 5x (M/M/1) and 14x (Cv² = 5.7) at 80%. Those formulas assume one request at a time, and vLLM batches, so they are references, not our prediction.
   - **Ghosts:** at 25 agents, compare tokens the router expected to be cached with tokens vLLM reports, with the fix off and on.

10. **Warmup, failure and cancel (2 h).** Measure `orch_ttft_seconds` on a cold worker, warm it, and re-quote the same number. vLLM's own TTFT is shown beside it, never instead of it. Then stop and restart a worker, and close a client mid-answer. This is the main Part 6 proof. Between workers we record "no KV copied, prompt recomputed". This meets the "hop-or-warmup" wording, so a real transfer is out of scope.
11. **Slack (2 h).** One re-run.

**Laptop again:** analysis, plots, the finished notebook and `DESIGN.md`, then the walkthrough.

## Rules set before the run

Written in `DESIGN.md` before renting, so they can't be adjusted to fit results.

- **Overloaded means both**, with controls off, over a steady 5 minutes: live-user p95 `orch_ttft_seconds` is at least 2x its 5-agent value, **and** vLLM reports waiting requests in at least half the scrapes. If 25 agents fail this, add 2 swarms at a time up to 45, and report the count used.
- **`p99_spread` target:** live-user p99 at 5 agents, times the slowdown measured on our own curve at 80% load. Frozen before the 25-agent runs. Cv² explains the number, and the baseline anchors it.
- **Noise:** show all three repeats and their range, never the mean alone. If two settings' ranges overlap, we say no difference was shown. Three repeats is a small sample, and we say that too.

## Scope

Each is one written decision in `DESIGN.md`:

- **Optimizer: cut.** The final doesn't ask for it, and GPU hours go to required proof. The project is no longer "a recurrently self-improving agent harness". It is **a control plane that lets many coding-agent swarms share one small GPU**. Adaptive swarm size stays, because that reacts to load and doesn't tune itself.
- **Retry storms: not handled.** Clients back off, but the gateway doesn't remove duplicate requests.
- **Gray failure: not handled.** We detect dead or silent workers, not slow ones.

## What we measure

Main score: tasks solved correctly and on time per GPU-hour. Also our own first-word time from the gateway (typical and slowest, never vLLM's alone), KV use and prefix hits, queue depth in both places, refusals by reason, live vs background speed, and cold vs warm. A technique that doesn't help is reported as such.

## Decided

- **One GPU with two workers.** This is final. We read "at least two workers" as two separate vLLM processes, and `DESIGN.md` says so.
- GPU rental, all keys, and creating and pushing the GitHub repo are the owner's. Claude commits locally only, and never asks for or prints a key.

## Overflow

An exit for when our GPU is full. The local GPU is always tried first. Load balancing is a separate job, done by our gateway between workers A and B on every request (layer 4).

- 429, 500 and `slice_oom` stay. Only 503 and 529 may leave, and only while overflow is on and under its limit.
- Off during every measured experiment.
- **Fallback model:** the same Qwen3-4B-Instruct-2507, so answers and tool calls keep the same format. The decision is recorded and nothing is sent, unless `OVERFLOW_BASE_URL` is set.
- **Limiter:** `OVERFLOW_MAX_REQS=20`. After that, callers get the 503.
- **Reuse:** `control/router/overflow.py` already has the rules and the limit. Layer 2 adds tool calls to it.
- **Proof (during step 10):** one 503 that leaves and is answered, one 429 that stays, and the cap being reached. Its cost is reported separately from the main GPU.

## Verification

- After each layer: its new tests plus the full existing suite, split into parallel parts.
- Layer 2: a tool call makes a full round trip, the first word arrives before the last, and a closed client cancels the engine request.
- Layer 2: with a stub that waits 2 seconds in our queue, `orch_ttft_seconds` includes the wait and vLLM's TTFT does not.
- Layer 4: when the stub evicts a prefix, the ghost is counted once and the next request is no longer sent there for reuse.
- Layer 5: with the engine full, requests visibly wait in our queue, live work leaves first, and expired work gets `timeout_queue`.
- On the GPU: both `/metrics` pages respond, reported KV pools match what we set, and every engine request has a matching gateway record.
- At the end: every Part 8 question points to a file or a real scrape, and nothing synthetic is presented as measured.
