# PLAN.md — the ship path to the final

This file corrects the approved plan where the final project instructions
disagree with it. It does not reopen the architecture. STACK.md stays the
specification. CONCEPTS.md stays the deck coverage map. This file is the
order of work, and the reason for each step.

Read §1 first. It names the one decision that moves money.

---

## 1. The one decision

The final grades the **serving shape**. It never asks for a recurrent
optimizer. The approved plan calls the optimizer the project.

Both are correct, and they compete for the same 27 cluster-hours.

**The call: the optimizer stays, but it runs one round instead of two. The
hop moves from a cut-first stretch to a mandatory part.**

| | before | after |
|---|---|---|
| P5 optimizer | 6.0 h | **3.0 h** |
| P6 E8 + hop | 3.5 h | **5.5 h** |
| total | 27 h | **26 h** |

Three reasons this is the right trade, not a compromise:

1. **Part 6 is not optional.** The instructions say a design without a
   hop-or-warmup proof fails. A stretch item cannot sit there.
2. **The hop is already built.** The audit in §2 found `kvbus.py`,
   `mooncake.py`, `warmup.py` and `declare_warm.py`, with three passing test
   files. The cost is GPU time to run and record it, not laptop time to
   write it.
3. **One round still answers the question.** E3 against E4 is a comparison,
   not a convergence study. One round of staged coordinate descent either
   finds a better policy or it does not. A null result is the honest finding
   either way, and the plan already says so.

What is lost: the second round would have tested whether the optimizer keeps
improving. That question is now out of scope, and DESIGN.md must say so.

---

## 2. What is already built

The audit ran on the current tree. Evidence, not memory.

| area | state |
|---|---|
| tests | **302 pass, 1 skip** (`pytest tests/`) |
| gateway | guard, admit, place, queue, leases, token bucket, overflow |
| router | p2c, prefix affinity, pools, eviction, planner |
| **hop** | `kvbus.py`, `mooncake.py`, `nccl.py`, `nixl.py` |
| **warmup** | `warmup.py` + `declare_warm.py` + a REPL command |
| overflow | `overflow.py`, 265 lines, with a `max_tokens` clamp |
| measurement | 24 scripts under `cluster/scripts/` |
| dataset | 60 tasks, two task repositories |

The earlier gap list in CONCEPTS.md was written before this audit. Two of
its items are already closed: `kv_free` now fires, and the hop exists. The
file is accurate about the rest.

**The project is further along than the plan believes.** The remaining work
is mostly proof and writing, not construction.

---

## 3. What is missing

Ranked by what the instructions name, then by what the decks taught.

### Blocks the submission

| # | gap | cost |
|---|---|---|
| 1 | **No git remote.** The submission is a GitHub link. Nothing is pushed | minutes |
| 2 | **`DESIGN.md` does not exist.** A required file, with scrapes pasted | high |
| 3 | **`notebook/` is empty.** Part 5 is the only part with its own deliverable | medium |
| 4 | **`plots/` is empty.** A required directory | medium |

### Named in the rubric, cheap to close

| # | gap | where | cost |
|---|---|---|---|
| 5 | **`score_queue_depth` is defined, weighted, and never used.** Neither `PREFILL_SCORERS` nor `DECODE_SCORERS` lists it. Part 4 says queue depth must be a scorer, not only an admit input | `control/router/router.py:50,63-64` | small |
| 6 | `timeout_queue` is registered and never emitted. Part 8 asks where work that will time out is prevented | `control/gateway/metrics.py:11` | small |
| 7 | `p99_spread` is registered and never emitted. Part 8 asks where interactive traffic is prioritised | `control/gateway/metrics.py:18` | medium |
| 8 | The overflow model is read from `OVERFLOW_MODEL` and named nowhere. Part 2 item 6 requires the model and the limiter | docs only | small |
| 9 | The workload is never named as workload C | docs only | none |

Item 5 is the best value in this table. The function is written. The weight
is set. Only the list entry is missing.

### Taught in the decks, not yet shown

| # | gap | deck | cost |
|---|---|---|---|
| 10 | The prefix hash is not namespaced by tenant, and covers only `text[:256]` | Class 3 isolation slide | small |
| 11 | The GPU panel uses `DCGM_FI_DEV_GPU_UTIL`, the metric Class 5b calls misleading. Panels still say **H100** on A6000 hardware | Class 5b | small |
| 12 | **Cv² is never measured.** The 14× claim is the course headline, and this project generates its own workload | Week 6 | medium |
| 13 | No retry-storm defence. No idempotency key, no dedup | Class 3, failure 5 | medium |
| 14 | No gray-failure detection. Liveness only | Class 3, failure 2 | medium |
| 15 | Chunked prefill is assumed, never probed | Week 6 | very small |
| 16 | **The third observability layer is absent.** No `parse_ok`, no `needs_human`, no equivalent. Only GPU health and serving semantics exist | Week 6 | small |

Item 12 is the strongest showcase item in the whole list. Nobody else in the
cohort will plot their own Cv² curve.

---

## 4. Phase P0 — the laptop, before any GPU

**No GPU is rented until every step here passes.** This rule is from the
approved plan and it does not change. P0 costs nothing, so there is no
reason to shorten it.

Order matters. Each step is independent of the ones below it.

### P0.1 — Push the repository

Create the remote. Push `main`. Verify the link opens.

The submission is a GitHub link. Everything else is worthless without it.
Do this first, not last.

> Check `class2/inside-vllm-...ipynb` is not in this repository before the
> first push. A live token sits in that file in the other repository.

### P0.2 — Add queue depth to the scorers

Add `score_queue_depth` to `DECODE_SCORERS`. Decide whether prefill needs it
too, and write the reason down either way.

**Why:** Part 4 names this exactly. **Deck:** Week 6 router state axis.
**Proof:** extend `tests/test_epp_scorers.py`.

### P0.3 — Wire `timeout_queue`

The gateway already computes `effective_deadline` and `estimate_total`. A
request whose estimate exceeds its remaining deadline **while it sits in the
queue** must leave with `timeout_queue`, not wait and fail.

This is different from `deadline_unmeetable`, which fires at admit. One
refuses at the door. The other refuses work that went stale while waiting.

**Why:** Part 8, "Where do I prevent work that will time out?"
**Deck:** Week 6 deadline refusal.

### P0.4 — Wire `p99_spread`

Shed batch traffic when the interactive p99 spreads beyond its target, while
interactive traffic still passes. This is the one gate that prioritises by
class rather than by capacity.

The optimizer runs as tenant `batch`. The agent traffic runs as
`interactive`. This gate is what makes E7 mean something.

**Why:** Part 8, "Where do I prioritize interactive traffic?"
**Deck:** Week 6, five scheduling policies.

### P0.5 — Namespace the prefix hash

Change the hash to include the tenant id, and to cover more than 256
characters.

Two separate problems, one fix:

* **Correctness.** Class 3 teaches this exact leak. The slide says
  "namespace hash key per tenant ID".
* **Measurement.** The optimizer runs as `batch` and sends the same task
  prompts as the `interactive` traffic it measures. Its traffic warms the
  cache that E10's prefix hit rate then reads. The number is contaminated.

Teammates of one swarm share a long system prompt and then diverge. At 256
characters they all hash alike, so E5 rests on a hash that cannot tell them
apart.

**Why:** Class 3 isolation slide. **Where:** `control/gateway/types.py:119`.

### P0.6 — Fix the GPU panels

Replace `DCGM_FI_DEV_GPU_UTIL` with `DCGM_FI_PROF_SM_ACTIVE`,
`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` and `DCGM_FI_PROF_DRAM_ACTIVE`. Relabel
every panel that says **H100**. The hardware is an A6000.

Keep the trap metric on the dashboard beside the others, as a teaching
panel. Showing that it reads 100% while `SM_ACTIVE` reads 20% is better
evidence than deleting it.

**Why:** Class 5b DCGM trap. **Where:** `control/observability/dashboards.py:114`.

### P0.7 — Measure Cv²

Add the coefficient of variation of service time to the workload generator
and to the scrape. Plot the measured latency multiplier against utilisation,
and put the M/M/1 curve `1/(1−ρ)` beside it.

The course claims 5× at 80% for M/M/1 and 14× at `Cv² = 5.7`. This project
generates its own traffic, so it can measure its own number and say whether
the claim holds on its own workload.

Report what is measured. If the curve does not match, that is the finding.

**Why:** the Week 6 headline. **Gives:** `p99_spread` a defensible target.

### P0.8 — Add a retry-storm defence

An idempotency key on each request, and dedup at the gateway. The harness
client already retries on 429 with `retry-after-ms`, so the storm is
reachable from inside this project.

**Why:** Class 3, failure 5. The slide says "dedup at the router, not just
client backoff".

### P0.9 — Add gray-failure detection

Percentile latency per replica, not liveness. With two replicas, one
degraded replica is half the fleet, and a liveness probe will not see it.

Phi Accrual is what the deck names. A simpler threshold on per-replica p95
is acceptable if the reason is written down.

**Why:** Class 3, failure 2.

### P0.10 — Probe chunked prefill

Add a check to `verify_engine_capabilities.py`. The deck says it is on by
default in V1 and then says **verify it, do not assume it**.

**Cost:** one function. **Why:** Week 6.

### P0.11 — Name the overflow model and the workload

Two paragraphs in DESIGN.md:

* **Overflow.** Which model receives a 503, why that model, and which
  limiter bounds it. The clamp in `overflow.py` is the limiter. Name it.
* **Workload.** This is workload C, agentic multi-turn, very high prefix
  reuse. Say so once.

"Overflow is another API" with no model named is on the bad-answers list.

### P0.12 — Write DESIGN.md with the predictions

Create the file. Put every Part 5 and Part 8 question in as a heading, with
the scrape placeholder beneath it.

**Then write the predictions down, before any GPU runs.** The approved plan
makes this a gate, and it is the difference between a measurement and a
story told afterwards.

Predict at least:

* which limiter binds first — weights, KV, compute, interconnect, scheduler
* the measured Cv², and the latency multiplier at 80%
* whether the optimizer beats the fixed policy, and by how much
* whether the first token after a hop is slow

### P0.13 — Write the Part 5 notebook skeleton

`notebook/part5.ipynb`, with the nine questions as markdown cells and the
scrape cells empty. Part 5 is the only part with its own named deliverable.

The nine questions:

1. Who sits in your queue versus vLLM's waiting queue?
2. Waiting / running / swapped or preempted?
3. `orch_replica_queue_depth` — which pod, under which mix?
4. A 32k retrieve and a short agent decode are both ready. Who goes first?
5. PagedAttention packs KV. Prefix cache reuses KV. Which saved memory here?
6. Which engine flags, and why?
7. KV full after admit: shed at the door, or let the engine preempt?
8. Client gone: who frees the KV, and how?
9. After a worker returns: slam it, or ramp while p99 holds?

Several of these are answerable on the laptop with `FakeWorker`. Answer
those now. Leave only the ones that need real engine metrics.

### P0.14 — Log the two booleans

Week 6 names three observability layers. GPU health comes off the shelf.
Serving semantics are scraped. **Product semantics nobody builds**, and the
deck gives the two that matter: `parse_ok` and `needs_human`.

Neither exists in this project, nor does an equivalent. The audit found no
metric that says whether a tool call parsed, or whether a task needed a
person.

Both belong on the agent turn, not on the gateway:

* `parse_ok` — did the model return a tool call this harness could parse?
* `needs_human` — did the task finish without a person?

This matters more here than in a chat service. The pilot gate in STACK.md §3
is "tool calls ≥ 90%", and that gate is `parse_ok` by another name. It is
measured once during the pilot and then never again.

**Why:** Week 6, the three observability layers. **Cost:** two counters and
one dashboard row.

---

## 5. The GPU phases

| phase | days | hours | cost | what |
|---|---|---|---|---|
| P1 | 4 | 4.0 | $8.72 | bring-up, pins, model pilot, calibration |
| P2 | 5 | 0 | $0 | laptop: thresholds, splits, predictions frozen |
| P3 | 6–7 | 4.5 | $9.81 | E5, E6, E7, E9 |
| P4 | 8–9 | 5.0 | $10.90 | E1, E2, E3, E10 |
| **P5** | 10 | **3.0** | $6.54 | **optimizer, one round** |
| **P6** | 11–12 | **5.5** | $11.99 | **E8, the hop, the warm re-quote** |
| P7 | 13–14 | 0 | $0 | laptop: analysis, dashboards, writing |
| slack | — | 4.0 | $8.72 | one re-run |
| **total** | | **26.0** | **$56.68** | target $60, ceiling $100 |

`budget_guard.sh` terminates the instance at its cap. `checkpoint` writes
results as they arrive, so a killed session loses at most one arm.

### What P1 must settle before anything else runs

Four measurements, from STACK.md's open list:

1. `nvidia-smi nvlink -s` — is there a bridge? This decides whether the hop
   runs at 112 GB/s or 64 GB/s, and the deck's red flag is
   **"KV transfers >50 ms in a disaggregated setup = CPU path"**.
2. `honours_kv_block_override` — the constrained profile depends on it.
3. The block size, from `cache_config_info`. Never assumed.
4. Chunked prefill, from P0.10.

If the NVLink bridge is absent, say so in DESIGN.md and quote the hop
latency anyway. A slow hop that is measured and explained beats a fast hop
that is claimed.

### What P6 must produce

The hop proof is not "the code ran". It is three numbers:

| number | meaning |
|---|---|
| TTFT on a **cold** replica after a hop | the honest first number |
| TTFT on the **same** replica once warm | the re-quote |
| the hop itself: src, dst, tokens, prefix, backend | the record |

"Quoting TTFT from a cold replica as the SLO" is on the bad-answers list.
So is "a replica is ready when the weights are on the GPU". The re-quote is
what proves neither mistake was made.

---

## 6. Where each deck shows up

A check that the plan still carries the taught material.

| deck | shown by |
|---|---|
| Class 1 — TTFT, prefill vs decode, discard run 1 | P1 calibration, E6 |
| Class 2 — KV bytes/token, GQA, memory budget | STACK.md §3, §5 |
| Class 3 — the prefix-cache leak | **P0.5** |
| Class 3 — thundering herd, admission | the gateway, E9 |
| Class 3 — gray failure | **P0.9** |
| Class 3 — long sequence holds the batch | chunked prefill, P0.10 |
| Class 3 — retry storm | **P0.8** |
| Class 5b — the three altitudes | the layer map, STACK.md §0 |
| Class 5b — the DCGM trap | **P0.6** |
| Class 5b — concurrency is leftover HBM | STACK.md §5 |
| Class 5b — DP buys concurrency, TP buys fit | STACK.md §4 |
| Week 6 — 80% is not healthy, Cv² | **P0.7** |
| Week 6 — admission is not rate limiting | the gateway, P0.3, P0.4 |
| Week 6 — the unit of admission is a token | `tokens.py` |
| Week 6 — power-of-two choices | `router.py` |
| Week 6 — the two booleans nobody logs | **P0.14** |
| Week 7 — the hop, and the 50 ms red flag | **P6** |

Three rows are not yet shown anywhere, and stay out on purpose:

* **Deficit round robin.** Starving the optimizer is the intent, so DRR
  would undo the thing E7 measures. One written sentence, not code.
* **Tensor parallelism.** One replica fits one GPU. TP buys fit, and there
  is nothing to fit.
* **FP8.** Ampere cannot do it.

---

## 7. What this plan does not do

* It does not reopen the engine choice. vLLM, closed.
* It does not add SGLang, HAMi or MIG. All three were rejected with reasons
  in STACK.md §15.
* It does not reorder admit, place and queue. The code follows the
  instructions already: `should_shed` → `_queue_gate` → `router.place` →
  `enqueue`. See `control/gateway/admission.py:115-133`.
* It does not fabricate a result. A rejection is a result. A null optimizer
  round is a finding. The 14× claim is checked, not assumed.
