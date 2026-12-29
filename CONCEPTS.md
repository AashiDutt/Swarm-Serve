# Course concepts, and where SwarmServe shows them

Source: the six cohort decks (Class 1, 2, 3, 5b, Week 6, Week 7).

Each row names one taught concept, the file that shows it, and the status.
Status means this:

* **shown** — the project implements it and a test or an artefact proves it.
* **partial** — the project implements part of it, and the row says which part.
* **absent** — the project does not implement it.

An absent row is not automatically a gap to close. The last section ranks the
ones that are worth closing, and says plainly which are out of scope.

---

## Class 1 — Life of an LLM call

| Concept | Where SwarmServe shows it | Status |
|---|---|---|
| Seven steps, three owners (client, gateway, engine) | `control/gateway/serve.py`, `control/router/router.py` | shown |
| OpenAI-compatible request shape; swap `base_url`, change nothing else | `app/harness/providers.toml` redirects the agent library with config only | shown |
| TTFT, inter-token latency, tokens per second | `cluster/scripts/measure_calibration.py` | shown |
| Prefill is compute-bound; decode is memory-bound | `cluster/profiles.toml` predicts the first limiter per profile | shown |
| The roofline | not modelled | absent |
| Continuous batching | vLLM does it; the lab does not re-measure it | partial |
| KV bytes per token = 2 × layers × kv_heads × head_dim × dtype | `cluster/pins.toml` `kv_bytes_per_token`, checked against the engine | shown |
| Prompt caching is the KV cache sold as a feature | `enable-prefix-caching` in both engine manifests | shown |
| PagedAttention | vLLM provides it | shown |
| Discard run 1; the first call is always slow | `declare_warm.py` reports cold and warm separately | shown |
| Read p95, not the average | the latency histogram carries buckets, per stage | shown |
| Three prices: cached input, input, output | not priced | absent |

## Class 2 — Engine surgery I

| Concept | Where SwarmServe shows it | Status |
|---|---|---|
| Cache K and V, never Q | background for the KV arithmetic | shown |
| KV cache size and the memory explosion | §5 of the plan, recomputed per frozen model | shown |
| Memory budget: weights + engine copy + KV + buffer | `cluster/pins.toml`, `app/harness/pins.derive` | shown |
| Headroom of 10–30 per cent | `kv_reservation_tokens`, explicit rather than folded in | shown |
| GQA and the KV cost it saves | the model pilot table compares 144, 32 and 36 KiB per token | shown |
| MHA → MQA → GQA → MLA | the pilot picks among models that differ this way | partial |
| MoE, and that prefill still touches all experts | out of scope. The frozen models are dense | absent |
| Speculative decoding | out of scope by §2 of the plan | absent |
| Structured and constrained decoding | the harness needs tool calls to parse; it does not constrain them | absent |
| HBM against SRAM | background | shown |

## Class 3 — Engine surgery II

| Concept | Where SwarmServe shows it | Status |
|---|---|---|
| The three problems: memory, batching, routing | the three are the gateway's own gates | shown |
| vLLM against SGLang against llama.cpp | §2 locks vLLM. `backends/sglang.py` stays protocol-only | shown |
| The engine scheduler as a memory allocator | `priority` is the only channel the gateway has to it | shown |
| Prefix cache against KV cache, kept apart | `cancellation_proof.py` reports KV and never asserts it | shown |
| Chunked prefill | left at the engine default, and **not verified** | partial |
| **Prefix cache is shared by default and can leak across tenants** | **the hash is not namespaced by tenant** | **absent** |
| Namespace the hash key per tenant ID | not done | absent |
| Failure 1 · thundering herd | token bucket, shed, and the 429 path | shown |
| Failure 2 · gray failure, slow but alive | liveness only. No percentile-latency health | absent |
| Failure 3 · straggler rank in a collective | no collectives. One GPU per replica | n/a |
| Failure 4 · one long sequence holds the batch | chunked prefill, unverified; no per-sequence age tracking | partial |
| Failure 5 · retry storm | no idempotency key, no dedup at the router | absent |

## Class 5b — Parallelism and concurrency

| Concept | Where SwarmServe shows it | Status |
|---|---|---|
| **Request / engine / device, the three altitudes** | the whole architecture divides this way | shown |
| Name the resource each decision protects: FLOPs, bandwidth, capacity | not named anywhere | absent |
| "Your concurrency limit is leftover HBM, not max_num_seqs" | `--num-gpu-blocks-override` sets the pool; this was corrected on 2026-12-04 | shown |
| Measure footprint → compute KV cost → reserve headroom → derive capacity | `app/harness/pins.derive()` does exactly this order | shown |
| `--scheduling-policy priority`, lower value first | both engine manifests, and `providers.toml` | shown |
| The scheduler is a memory allocator with a latency policy | the lease lifecycle is the gateway's half of that | shown |
| **`DCGM_FI_DEV_GPU_UTIL` saturates during memory-bound decode** | **the dashboard still shows that metric and not SM_ACTIVE or DRAM_ACTIVE** | **absent** |
| Memory wall against compute wall | §5 predicts which binds, per profile | shown |
| DP, TP, PP, EP and their bandwidth needs | one replica per GPU, no parallelism. The manifests pin all three to 1 | shown |
| Ray Core and Ray Serve | class5b lab only. Not used here | n/a |
| "Kubernetes does not know KV" | the gateway holds the KV knowledge, not a scheduler | shown |
| Soak testing, and soak cliffs | `behavior_fleet_soak` exists; no sustained-load cliff test | partial |
| ADMIT, QUEUE, ROUTE — no, later, where | `admission.py`, `queue.py`, `router.py` | shown |

## Week 6 — Control plane

| Concept | Where SwarmServe shows it | Status |
|---|---|---|
| Four workloads A, B, C, D | **not named. SwarmServe is workload C** | absent |
| For C, prefix hit rate is the whole game | hits are scraped; E10 compares cache-aware organisation | shown |
| Admission control is not rate limiting | the bucket and `should_shed` are separate gates | shown |
| The unit of admission is a token, not a request | `prompt_tokens + max_new_tokens` | shown |
| `max_tokens` is a reservation, not a hint | admission counts it | shown |
| Tokenize at the gateway | `control/gateway/tokens.py`, with the pinned tokenizer | shown |
| Token bucket, per tenant | `control/store/cache.py`, atomic in both stores | shown |
| Shed on the fleet's own numbers | `should_shed` in `signals.py` | shown |
| **Fail closed on a stale signal** | `no_signal` on stale, and on unknown capacity | shown |
| Refuse what cannot make its deadline | `deadline_unmeetable` | shown |
| 429 against 503, and which one means whose fault | `shed_status` maps reason to code | shown |
| Little's Law backwards: bound = SLO × arrival rate | `queue_bound(arrival_rate, budget_s)` | shown |
| EDF with aging against starvation | `effective_deadline` with `AGING_GAIN` | shown |
| **Deficit round robin, "the one you keep" for multi-tenant** | **absent. Two tenants, bucket and priority only** | absent |
| A closed tab does not stop a generation; abort must propagate | assertion 2 of `cancellation_proof.json` | shown |
| Round-robin as the control you must beat | E5 compares it against prefix affinity and adaptive | shown |
| Least-load, and its two bugs: staleness and herding | power-of-two choices in `router.py` | shown |
| Prefix locality against load balance, as a weight | `place_score(w_prefix, w_load)` | shown |
| The eight vLLM metrics to scrape | `control/router/pools.py` maps them | shown |
| `gpu_cache_usage_perc` → `kv_cache_usage_perc` rename | `pools.py` handles both names | shown |
| **80 per cent busy is 14×, not 5×, and you have never plotted yours** | **Cv² is never measured** | absent |
| The four-config ladder: baseline, route, queue, full | E5 varies routing only | partial |
| KV miss is a re-prefill, billed in FLOPs | the lab keeps recompute and transfer metrics apart | shown |
| `parse_ok` and `needs_human`, the two booleans nobody logs | task success is graded; neither boolean is recorded | partial |
| Tokens per GPU-hour | the primary outcome of the whole project | shown |
| Overflow is an exit, never a load balancer | overflow disabled in E1–E4, E8, E10; shown alone in E9 | shown |
| The seven-minute wall on GPU provisioning | one fixed instance. Nothing autoscales | n/a |

## Week 7 — Communication plane

| Concept | Where SwarmServe shows it | Status |
|---|---|---|
| The two fabrics, and the 36× gap | one node, two GPUs. Scale-up only | partial |
| Scale-out, RDMA, NCCL, the three collectives | no collectives. No parallelism | n/a |
| Disaggregated prefill and decode | the P/D stretch, cut first if E8 is at risk | partial |
| NIXL and Mooncake as the KV transport | `class7/router/{nixl,mooncake,kv_spill}.py` exist in the course repo | partial |
| **"Disaggregation on a slow interconnect is worse than none"** | **2× A6000 has no NVLink unless a bridge is fitted. Unverified** | absent |
| Only the P/D path may report a KV transfer | the harness dashboard has a panel that must stay at zero | shown |
| Prefix warming is never a KV transfer | stated in `declare_warm.py` and in the manifests | shown |

---

## The gaps worth closing, in order

### 1. The prefix hash is not namespaced by tenant

`control/gateway/types.py:119-120` hashes the first 256 characters of the prompt
and nothing else. Class 3 teaches this exact failure: a prefix cache is shared
by default, so tenant B that sends tenant A's prefix receives tenant A's
cached blocks. The taught fix is to prepend the tenant ID to the hash key.

This project runs two tenants on one fleet. The optimizer runs as `batch` and
the measured traffic runs as `interactive`, by design, so that the optimizer
is shed first. The shared hash undoes part of that separation.

It is also a measurement problem, which matters more here. The optimizer
sends the same task prompts as the traffic it measures. Batch traffic
therefore warms the cache that interactive traffic then hits. E10 compares
conventional against cache-aware context organisation, and that comparison
reads the prefix hit rate. A hit that the optimizer paid for would inflate it.

**Cost: small.** One line in the hash, one test, one note in DESIGN.md.

### 2. The prefix hash covers only 256 characters

The same line truncates at `text[:256]`, which is about 64 tokens. SwarmServe
is workload C: an agentic swarm whose teammates share a long system prompt and
then diverge. Every teammate of one swarm therefore hashes alike, whatever
each one actually asks. The router places them together on that evidence.

This makes `prefix_affinity` look better than it is on shared text, and blind
to real divergence. E5 compares that policy against round-robin and adaptive,
so the comparison rests on this hash.

**Cost: small to medium.** Hash a longer, token-aligned prefix, and record
`prefix_len` honestly. The field already exists on the Request.

### 3. The GPU panel shows the metric the course says is misleading

`control/observability/dashboards.py:114` graphs `DCGM_FI_DEV_GPU_UTIL`. Class
5b names that metric as the one that saturates at 100 per cent during
memory-bound decode, and names the three that tell you something:
`DCGM_FI_PROF_SM_ACTIVE`, `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` and
`DCGM_FI_PROF_DRAM_ACTIVE`.

The project predicts that decode is memory-bound and that KV binds under the
constrained and severe profiles. `DRAM_ACTIVE` against `SM_ACTIVE` is the
evidence for that prediction. `GPU_UTIL` cannot show it.

The same panels are also labelled `H100`, inherited from class 6. The hardware
is 2× A6000. Every GPU panel currently mislabels the machine.

**Cost: small.** Three panels and a legend.

### 4. Cv² is never measured, and this project can measure it

The course's headline claim is that 80 per cent utilisation gives a 14×
latency multiplier rather than 5×, because LLM output lengths vary. The deck
says plainly: "you have never plotted yours".

SwarmServe generates its own workload, over 60 tasks of four families. It can
measure the coefficient of variation of its own service times, put its own
number in the M/M/1 table, and show where its own curve bends. Few projects
are placed to do that.

This also gives `p99_spread` a definition. That shed reason is registered at
`control/gateway/metrics.py:18` and no gate emits it yet.

**Cost: medium.** It is a new measurement, and it is the strongest showcase
item in this list.

### 5. No defence against a retry storm

Class 3 names the retry storm and says the fix belongs at the router:
idempotency tokens and request deduplication, not client backoff alone.

The agent library's own client retries on 429 with `retry-after-ms`. The severe
profile exists to make the gateway refuse. A swarm that is refused, retries,
and is refused again is the taught failure, built from the project's own
parts.

**Cost: medium.** An idempotency key on the request, and a dedup check.

### 6. Gray failure is not detectable

E9 covers worker failure. The project checks `orch_replica_healthy`, which is
liveness. Class 3's second failure is the node that answers the probe and
serves slowly: thermal throttling, corrected memory errors, high p99. The
taught answer is percentile latency plus Phi Accrual, not a heartbeat.

With two replicas, one degraded replica is half the fleet.

**Cost: medium.** Per-replica p99 tracking, and a degraded state between
healthy and dead.

### 7. Chunked prefill is assumed, not verified

Week 6 says it is on by default in V1, and then says: verify it, do not assume
it. The engine manifests deliberately leave it at the default, and no probe
reads it back. It belongs in `verify_engine_capabilities.py`, beside the
`--num-gpu-blocks-override` probe, which has the same shape of risk.

**Cost: very small.**

### 8. The workload is never named as workload C

Week 6's lens is four workloads. SwarmServe is unmistakably C, agentic
multi-turn with high prefix reuse. Naming it makes the design legible: it says
why prefix hit rate is the headline metric, why session affinity matters, and
where the project deviates from the recommended stack. The deck recommends
SGLang for C; this project locks vLLM, and that is a deviation worth stating
rather than leaving for a reader to notice.

**Cost: none. It is one paragraph in DESIGN.md.**

### 9. Deficit round robin

Week 6 calls DRR "the one you keep" for multi-tenant, because it starves
nobody by construction. This project has two tenants and uses a per-tenant
token bucket plus static priority, which the same deck says starves the bottom
tier without bound. The bottom tier here is the optimizer, and starving it is
the intent, so the current choice is defensible. It is worth one sentence that
says so, rather than silence.

**Cost: none, if the decision is written down. Medium, if implemented.**

### Out of scope, and stated as such

MoE, speculative decoding, constrained decoding, Ray, tensor and pipeline
parallelism, collectives, autoscaling, and the seven-minute provisioning wall.
Each is locked out by §2 of the plan or by the single-node topology.

The scale-out half of Week 7 does not apply to one node. The scale-up half
does, and it carries one unverified assumption: whether these two A6000 cards
have an NVLink bridge. With one, the two cards exchange data at about
112 GB/s. Without one, they use PCIe 4.0 at about 64 GB/s. Neither figure is
the 900 GB/s of an H100, which is the number the deck's fabric table quotes.
This decides whether the P/D stretch is worth
attempting at all, because the deck is explicit that disaggregation on a slow
interconnect is worse than no disaggregation. Check it with
`nvidia-smi nvlink -s` in P1, before spending a stretch hour on it.
