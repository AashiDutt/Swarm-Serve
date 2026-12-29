# The SwarmServe stack, layer by layer

What each layer is, which software it uses, which technique it applies, and
why. Plain language. Every number that must be measured is marked
**MEASURE**, and no such number is guessed here.

The project is one sentence: **a control plane that lets many coding-agent
swarms share one small GPU.** Every layer below exists to make that sentence
measurable.

> **Design changed on 2026-12-25.** One GPU with two workers replaces two
> GPUs, and the optimizer is cut. PLAN.md holds the order of work and
> DESIGN.md holds the decisions. Where this file disagrees, they win.

---

## 0. The whole stack in one picture

```mermaid
flowchart TB
    subgraph L6["6 · HARNESS  (the agents)"]
        TH["Agent library<br/>run_team · agent loop · tools · usage meter"]
        POL["swarm policy: topology · tokens · verification · context"]
    end

    subgraph L5["5 · GATEWAY  :8080  (the only box that can say NO)"]
        G1["guard"] --> G2["admit<br/>token bucket + should_shed"]
        G2 --> G3["queue<br/>EDF + aging, bound by SLO"]
        G3 --> G4["place<br/>prefix vs load, power-of-two"]
    end

    subgraph L4["4 · ENGINE  ×2  (the only box that says WHEN)"]
        E0["vLLM worker A, :8000"]
        E1["vLLM worker B, :8001"]
    end

    subgraph L3["3 · KV MEMORY"]
        KV["PagedAttention + prefix cache, inside each engine"]
    end

    subgraph L2["2 · DEVICE"]
        D["1 × RTX A6000, 48 GB, shared by both workers"]
    end

    subgraph L8["8 · OBSERVABILITY  (watches all of it)"]
        OBS["Prometheus + Grafana + DCGM<br/>join log on X-Agent-ID"]
    end

    POL --> TH
    TH -->|"OpenAI-compatible HTTP<br/>+ X-Agent-ID headers"| G1
    G4 --> E0 & E1
    E0 & E1 --> KV
    KV --> D
    L5 -.->|"orch_* metrics"| OBS
    L4 -.->|"vllm:* metrics"| OBS
    L2 -.->|"DCGM_* metrics"| OBS
```

**Read it bottom to top.** Each layer protects the layer below it from the
layer above it.

---

## 1. How one request travels

```mermaid
flowchart LR
    A["agent wants<br/>to call the model"] --> B{"guard<br/>prompt too big?"}
    B -->|"too big"| X1["refuse 400"]
    B -->|"ok"| C["count the tokens<br/>with the pinned tokenizer"]
    C --> D{"tenant bucket<br/>has tokens?"}
    D -->|"empty"| X2["429 + Retry-After 2<br/>reason tenant_tokens"]
    D -->|"ok"| E{"should_shed<br/>reads the fleet"}
    E -->|"signal stale"| X3["503 · no_signal<br/>FAIL CLOSED"]
    E -->|"KV over 90%"| X4["503 · kv_pressure"]
    E -->|"queue too deep"| X5["503 · queue_depth"]
    E -->|"no headroom"| X6["503 · no_headroom"]
    E -->|"cannot make deadline"| X7["429 · deadline_unmeetable"]
    E -->|"ok"| F["reserve a lease<br/>bound to one replica"]
    F --> G["queue: EDF with aging"]
    G --> H{"pick a replica"}
    H --> I["vLLM replica<br/>decides WHEN"]
    I --> J["stream tokens back"]
    J --> K["release the lease<br/>idempotent"]

    style X1 fill:#ffe0e0
    style X2 fill:#ffe0e0
    style X3 fill:#ffe0e0
    style X4 fill:#ffe0e0
    style X5 fill:#ffe0e0
    style X6 fill:#ffe0e0
    style X7 fill:#ffe0e0
```

**Why a request can be refused at six places.** A refusal in one second is
better than an answer in nine seconds. The whole control plane exists to turn
an invisible queue into a fast and honest "no".

**Why the lease exists.** Five agents can read one snapshot of free capacity
at the same moment. All five see room. All five spawn. The fleet is then
overbooked by four. A lease makes the grant explicit and bound to one
replica, so the capacity cannot be promised twice.

---

## 2. Layer 2 · Device (the hardware)

| spec | value | why this |
|---|---|---|
| GPU | **1 × NVIDIA RTX A6000** | GPU scarcity is the subject, so one card is enough. Two workers on it keep routing a real question |
| memory per card | 48 GB GDDR6 with ECC | two copies of a 4B model fit, with room left for KV. A 24 GB card would leave almost none |
| memory bandwidth | about 768 GB/s | this number, not the FLOPS, sets the decode speed |
| compute | about 155 TFLOPS dense bf16 | third-generation tensor cores, Ampere |
| architecture | Ampere, GA102, compute 8.6 | **bf16 yes. FP8 no.** FP8 needs Hopper or Ada. This closes one optimisation that is often assumed |
| machine | one node, Lambda cloud, bare metal | one node removes the network from every question |
| price | listed at $1.09 per hour on Lambda, checked again at booking | planning allowance 13 hours, stop at $30 |

### The one number that explains the most

```
decode speed ceiling  =  model bytes  ÷  memory bandwidth

                      =  8.05 GB  ÷  768 GB/s
                      =  10.5 ms per token
                      =  about 95 tokens per second, for one stream
```

One stream cannot go faster than this, whatever the batch scheduler does.
**Decode is memory-bound.** The GPU reads all 8 GB of weights to produce one
token. More speed therefore comes from serving more sequences in the same
read, which is exactly what continuous batching does.

```
the crossover  =  155 TFLOPS  ÷  768 GB/s  ≈  200 operations per byte
```

Below about 200 the GPU waits for memory. Above it the GPU computes. A
single decode step sits far below 200. Prefill sits far above it. **The same
card is therefore two different machines, depending on the phase.**

### Rejected at this layer

| rejected | why |
|---|---|
| H100 or A100 | the budget buys too few hours. The project needs many short runs, not one long one |
| HAMi or MIG slicing | vLLM's own memory limit splits the card. It does not split computing power, so contention is measured and reported. This card has no MIG |
| a second node | adds a network to every measurement, and the project has nothing to say about networks |
| FP8 weights or KV | the hardware cannot do it |

---

## 3. Layer 3 · Model

| spec | value | why this |
|---|---|---|
| primary | **Qwen3-4B-Instruct-2507** | an agent harness lives or dies on tool calls. This model calls tools reliably at a size that fits |
| secondary | Qwen3.5-4B | hybrid attention. Cheap KV. **MEASURE** whether vLLM supports it |
| fallback | Qwen2.5-3B-Instruct | 4× cheaper KV. Same control plane, no code change |
| precision | bf16 | the hardware's best supported format |
| context limit | `--max-model-len 8192` | a swarm turn fits. A longer limit would cost KV that buys nothing here |

### What one token of KV costs

```
KV bytes per token  =  2 × layers × kv_heads × head_dim × bytes_per_value
                    =  2 ×   36   ×     8    ×   128    ×      2
                    =  147,456 bytes
                    =  144 KiB per token
```

| model | layers | kv heads | head dim | KiB per token | one 4,500-token agent |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 36 | 8 | 128 | **144** | 633 MiB |
| Qwen3.5-4B | 8 full of 32 | 4 | 256 | **32** + recurrent state | lower, and partly unmeasured |
| Qwen2.5-3B-Instruct | 36 | 2 | 128 | **36** | 158 MiB |

A five-agent swarm therefore holds **3.09 GiB** of KV on the primary, and
0.77 GiB on the fallback. The primary costs four times as much, because it
has four times as many KV heads. **That is the price of reliable tool calls,
and it is paid knowingly.**

### How the model is chosen

```mermaid
flowchart LR
    A["8 pilot tasks<br/>× 3 repeats"] --> B{"tool calls<br/>succeed ≥ 90%?"}
    B -->|"no"| C["rejected,<br/>whatever else it scores"]
    B -->|"yes"| D["rank on: task success,<br/>tokens per success,<br/>measured KV, TTFT, ITL"]
    D --> E["freeze the winner<br/>in pins.toml"]
```

Tool reliability is a **hard gate**, not a score to trade away. An agent that
cannot call a tool cannot do any task in this workload.

---

## 4. Layer 4 · Engine

| spec | value | why this |
|---|---|---|
| engine | **vLLM only** | locked by §2 of the plan. One engine, studied properly, beats two engines studied badly |
| replicas | two on one GPU, aggregated | prefill and decode share a replica. Simple, and the control topology the course calls the base case |
| process isolation | both processes on GPU 0, 42.5% of memory each | memory is split. Computing power is shared, with no scheduler between them |
| ports | 8000 and 8001 | the gateway is 8080. Three numbers, no overlap |
| parallelism | **TP = 1, PP = 1, DP = 1** | a 4B model fits in 48 GB with room to spare. Tensor parallelism would add an all-reduce on every layer and buy nothing |

### Why tensor parallelism is NOT used

```mermaid
flowchart TB
    Q{"does the model<br/>fit in one card?"}
    Q -->|"yes · this project"| A["TP = 1<br/>each worker is a whole replica<br/>→ two independent workers<br/>→ routing and a spare"]
    Q -->|"no"| B["TP > 1<br/>the model is split across cards<br/>→ an all-reduce every layer<br/>→ needs NVLink<br/>→ buys FIT, not speed"]
    style A fill:#e0f0e0
```

The course states the rule plainly: **tensor parallelism buys fit, data
parallelism buys concurrency.** The model already fits. The project needs
a routing decision, so it runs two independent workers. On one card this does
not double throughput: the second copy of the weights costs 29% of the KV
pool. PLAN.md step 9 measures that trade.

### The engine flags, and what each is for

| flag | value | why |
|---|---|---|
| `--gpu-memory-utilization` | **0.425 per worker, on all three profiles** | held constant on purpose, so that the memory layout never changes between profiles |
| `--num-gpu-blocks-override` | **the profile's value** | this is what actually creates scarcity. See the box below |
| `--max-num-seqs` | 32 per worker, on all three profiles | caps decode slots. Fixed, so that KV is the only variable |
| `--max-model-len` | 8192 | from `pins.toml` |
| `--enable-prefix-caching` | on | the workload is agentic with a long shared prefix. This is the single most valuable flag here |
| `--scheduling-policy priority` | on | vLLM defaults to first-come-first-served. `priority` lets the gateway's tenant decision reach the engine. **It is the only channel between the two boxes** |
| `--dtype` | bfloat16 | from `pins.toml` |
| `--enable-chunked-prefill` | left at the engine default | **MEASURE**. The course says verify, do not assume |

> **The correction that mattered.**
> The first design made the profiles scarce with `--max-num-seqs` alone. That
> does not work. Lowering the sequence cap while leaving utilisation alone
> leaves the KV pool at full size, so KV never binds, and all three profiles
> behave like the normal one while being reported as three. Class 5b states
> the rule: **"your concurrency limit is leftover HBM, not max_num_seqs"**.
> The pool is now set directly with `--num-gpu-blocks-override`.
> The block size must come from the engine's own `cache_config_info`. A
> guess of 16 would scale every pool by the wrong factor.

### The three profiles

| profile | KV pool | seats | what should happen |
|---|---|---|---|
| **normal** | full | 32 | nothing sheds at the planned load |
| **constrained** | 40% of normal | 32 | the main experiment. The gates fire and the swarm must adapt |
| **severe** | 15% of normal | 32 | refusal is routine. Spare, not in the main experiment |

Scarcity is **made deliberately and verified**, never hoped for. A profile
that does not shed is a broken profile, and the project checks this before
any experiment depends on it.

### Rejected at this layer

| rejected | why |
|---|---|
| SGLang | locked out by §2. `backends/sglang.py` stays as a protocol stub, so the shape of the alternative is visible |
| TensorRT-LLM | a compile step, and a different pinning story. No budget for it |
| speculative decoding | out of scope. It would change the quality baseline that everything else is measured against |
| MoE models | the frozen models are dense. Prefill still touches every expert, so MoE buys nothing at this size |
| constrained decoding | the harness must parse tool calls, and whether the model can do it unaided is part of what is measured |

---

## 5. Layer 5 · KV memory

| spec | value | why |
|---|---|---|
| allocator | **PagedAttention**, built into vLLM | ends fragmentation. Earlier systems wasted 60–80% of the pool |
| reuse | **prefix caching**, in-engine | the workload shares a long system prompt across every agent of a swarm |
| spill to host memory | **not used** | that is LMCache or SGLang's hierarchical cache. Out of scope |
| cluster-wide KV | **not used** | that is Mooncake. Real infrastructure, and both workers sit on one GPU |

### Where the 48 GB goes

Each worker gets 42.5% of the card, then pays for its own weights and
overhead. About 73,400 tokens of KV are left per worker (predicted). KV is
predicted to run out before the 32 seats in every profile. DESIGN.md Part 1
has the arithmetic, and `python -m control.capacity` recomputes it.

Every threshold comes from the engine's own reported pool, minus an explicit
reservation. **Never from `max_model_len`, and never from this table.** The
table is the prediction. The engine is the measurement.

### The open problem at this layer

The prefix hash is not namespaced by tenant, and it covers only the first 256
characters. Class 3 teaches both failures. See `CONCEPTS.md` items 1 and 2.

---

## 6. Layer 6 · Router — the box that says WHERE

| spec | value | why |
|---|---|---|
| placement signal | engine load, scraped about every 1 second, and the gateway's own prefix history, instant | these are the two signals the project can afford. KV events over ZMQ are faster but add a bus |
| technique | **power-of-two choices** | a global minimum sends every arrival to the same "least loaded" replica, which then is not. Two random samples fix the herd for free |
| the real decision | `score = w_prefix × matched/total − w_load × load` | a **weight, never a rule**. The right answer moves with load |
| stale signal | refuse, do not guess | a stale signal turns a clever router into a random one that thinks it is clever |

### Three policies, compared on purpose

```mermaid
flowchart LR
    A["round_robin<br/>a counter, no signals"] -->|"the control<br/>you must beat"| D["load-balancing showcase"]
    B["prefix_affinity<br/>follow the cache"] --> D
    C["adaptive<br/>prefix vs load, weighted"] --> D
```

Round-robin is not a straw man. It is the control. Without it, no claim about
the other two means anything.

**Why this matters so much here.** The workload is agentic, with twenty turns
over a shared prefix. Round-robin does not merely miss the cache. It stores
the same prefix on every worker, so the same KV is paid for twice on one
card. Prefix-aware placement pays for it once.

---

## 7. Layer 7 · Gateway — the box that says NO and LATER

| part | technique | library | why |
|---|---|---|---|
| guard | prompt size limit | own code | stop the impossible before counting it |
| counting | exact tokens, pinned tokenizer | `transformers` AutoTokenizer, revision pinned, offline | **the unit of admission is a token, not a request.** A 100k prompt is not one request's worth of resource |
| rate limit | **token bucket per tenant** | own code, atomic in Redis | answers "are you allowed?" |
| admission | **`should_shed(fleet, est_tokens)`** | own code | answers "is it possible?" These are two different questions and they live in one box |
| deadline | refuse what cannot finish in time | own code | a request that will miss its deadline should be refused now, not served late |
| queue | **EDF with aging** | own code | earliest deadline first keeps the most promises. Aging stops long jobs starving forever |
| queue bound | **Little's Law backwards** | `queue_bound(arrival_rate, budget_s)` | the bound is SLO × arrival rate. Anything past it has already failed |
| leases | reserved → admitted → in_flight → released | Redis Lua, one script per transition | atomic, so capacity is never promised twice |
| state | **Redis** | `redis` | two tenants and a sweeper share this state. In-memory state would not survive a restart, and could not be made atomic |

### Why admission control is not rate limiting

```mermaid
flowchart LR
    R["RATE LIMITER<br/>counts requests per key<br/>'are you ALLOWED?'"]
    A["ADMISSION CONTROL<br/>counts tokens, reads the fleet<br/>'is it POSSIBLE?'"]
    R --- N["you need BOTH<br/>and they live in the same box"] --- A
```

A limiter alone lets one tenant's allowed traffic sink the fleet. Admission
alone lets one tenant eat everyone's capacity while staying "possible".

### What comes back, and why that code

| situation | code | header | why that one |
|---|---|---|---|
| the tenant's own bucket is empty | 429 | `Retry-After: 2` | it is their quota. They can and should back off |
| the fleet is at the KV ceiling | 503 | `Retry-After: 5` | not their fault. Do not spend their quota on our capacity problem |
| the deadline cannot be met | 429 | plus the estimate | so the client can ask again with a deadline we can keep |
| the signal is stale | 503 | `Retry-After: 1` | short, because this should be brief, and somebody should be woken |

### Overflow

Overflow sends a request out of the cluster. It is **an exit, never a load
balancer**, and it never sits in front of vLLM.

**It is off in every measured experiment.** A request that leaves the cluster
is not a measurement of the cluster. It is shown alone in its own demo, and its cost is
counted separately from the GPU spend.

---

## 8. Layer 8 · Harness — the agents

| spec | value | why |
|---|---|---|
| library | **TinyHarness (`tinyharness_lm` 0.1.0)**, about 20,000 lines | the agent loop, the swarm scheduler, the tool abstraction and token accounting already work. Rewriting them would be the project |
| how it is redirected | **config only** | `base_url` points at the gateway. Not one line of the library is patched |
| sampling | pinned through `extra_body` deep-merge | temperature 0.2, top_p 0.9, seed 0 |
| the join key | `send_ids = true` | it already sends `X-Session-ID`, `X-Agent-ID`, `X-Parent-Agent-ID`, `X-Agent-Role`, `X-Task` |
| tenants | two providers, one endpoint | `gateway` is interactive at priority 0. `gateway_batch` is batch at priority 1 |

### Why two providers for one endpoint

**Background work must be refused before a live user is.** Background tasks
run as `batch`, so under pressure they are shed first.

### What is reused, and what is built

```mermaid
flowchart TB
    subgraph REUSE["reused unchanged"]
        R1["the agent loop"]
        R2["run_team: DAG, scheduler,<br/>retry, shared write lock"]
        R3["tools"]
        R4["token accounting"]
    end
    subgraph BUILD["the six things built"]
        B1["elastic 1–5 control<br/>(today the MODEL picks the size, from prose)"]
        B2["defer and cancel"]
        B3["the lease lifecycle"]
        B4["budget ENFORCEMENT<br/>(UsageMeter measures; nothing stopped anything)"]
        B5["a versioned policy object"]
        B6["policy_version in every trace"]
    end
```

**Every inference call goes through the gateway.** A completion that skipped
guard, admit, place and queue does not count, and acceptance criterion 1
exists to prove that none did.

### Cancellation — the lever that gives GPU time back

Closing an HTTP stream does not necessarily stop vLLM. If it does not, the
gateway must send an explicit abort, **and that is a finding, not a bug to
hide.** Four things are recorded in `cancellation_proof.json`:

1. generation stopped
2. the abort reached vLLM
3. resources became reclaimable
4. the gateway's reservation was released, and a repeat release did nothing

**Aggregate KV usage is reported, never asserted.** It legitimately does not
fall after a cancel, because the prefix cache keeps the blocks on purpose.
Asserting a drop would fail against correct behaviour.

---

## 9. The optimizer

Cut from the project. DESIGN.md, Scope, records why.

---

## 10. Layer 10 · Observability

| layer | tool | what it answers | who builds it |
|---|---|---|---|
| GPU health | DCGM exporter → Prometheus → Grafana | is the hardware healthy or throttling? | off the shelf |
| serving | vLLM `/metrics`, scraped | queue depth, running against waiting, KV use, prefix hit rate, TTFT, ITL | **you scrape and graph it** |
| product | nothing gives you these | did the task succeed? what did this hour cost? | **nobody. You write it** |

| spec | value | why |
|---|---|---|
| metrics | Prometheus | the engine already speaks it |
| dashboards | Grafana, generated from code | a dashboard edited by hand is a dashboard nobody can reproduce |
| traces | append-only JSONL, already in the agent library | **do not build a trace system.** Three of the four levels exist |
| the join | **`X-Agent-ID`** | this one header joins agent-level traces to request-level records |
| GPU attribution | **never claimed per request** | two replicas share no card, but no honest per-request GPU number exists. The join log says so in its own header |

### The one trap to avoid

`DCGM_FI_DEV_GPU_UTIL` reads 100% during memory-bound decode, when the card
is in fact waiting for memory. The useful ones are `DCGM_FI_PROF_SM_ACTIVE`,
`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` and `DCGM_FI_PROF_DRAM_ACTIVE`. The project
predicts that decode is memory-bound, and `DRAM_ACTIVE` against `SM_ACTIVE`
is the evidence for that prediction. **The dashboard currently shows the
misleading one.** See `CONCEPTS.md` item 3.

---

## 11. Layer 11 · Workload and data

| spec | value | why |
|---|---|---|
| tasks | **60**, across two Python repositories | written, not borrowed, so the hidden tests can be truly hidden |
| families | repo QA · local bug · multi-file bug · feature | four shapes of work, so a policy that suits one may not suit another |
| grading | hidden, immutable pytest acceptance **plus** regression | success means the fix works **and** nothing previously passing broke |
| workload class | **workload C: agentic, multi-turn, high prefix reuse** | this names why prefix hit rate is the headline metric |

### The splits, fixed once, before any optimisation

| split | tasks | used for |
|---|---|---|
| pilot | 8 | choosing the model, and nothing else |
| calibration | 12 | characterising difficulty. **Never in a results table** |
| optimization | 16 | benchmarking candidates |
| validation | 12 | promotion decisions |
| **held-out** | 12 | not used, now that nothing is tuned |

> **Tasks are never removed because the model failed them.**
> Calibration describes how hard the tasks are, and informs how future tasks
> are written. It does not delete anything. Dropping the tasks a model fails
> would inflate every number downstream. If a split turns out harder or
> easier than intended, that is reported as a property of the dataset.

---

## 12 to 14. Experiments, reporting and budget

Replaced by PLAN.md, steps 8 to 11, and DESIGN.md, Rules set before the run.

---

## 15. Everything rejected, in one table

| rejected | layer | why |
|---|---|---|
| SGLang, TensorRT-LLM | engine | one engine, studied properly |
| tensor or pipeline parallelism | engine | the model fits. TP buys fit, not speed |
| MoE, speculative decoding, constrained decoding | model | out of scope. Each would move the quality baseline |
| FP8 | device | Ampere cannot do it |
| HAMi, MIG | device | vLLM's memory limit is enough to split the card, and this card has no MIG |
| Kubernetes, KEDA, Karpenter, Ray | control | one node. Nothing to schedule or autoscale |
| LMCache, Mooncake, cluster KV | KV | real infrastructure, for a problem one GPU does not have |
| NCCL tuning, RDMA, InfiniBand | fabric | no collectives, no second node |
| LoRA, reinforcement learning | model | the model is frozen. That is the entire premise |
| a new trace system | observability | three of the four levels already exist in the agent library |

---

## 16. What is still open

| # | open question | settled by |
|---|---|---|
| 1 | is the prefix hash namespaced by tenant? **No, and it should be** | `CONCEPTS.md` item 1 |
| 2 | the hash covers 256 characters, in a workload with long shared prefixes | `CONCEPTS.md` item 2 |
| 3 | the dashboard graphs the misleading DCGM metric, and says H100 on A6000 panels | `CONCEPTS.md` item 3 |
| 4 | Cv² is never measured, so the project cannot place itself on the utilisation curve | `CONCEPTS.md` item 4 |
| 6 | **MEASURE** does the engine honour `--num-gpu-blocks-override`? | P1 probe. A flag accepted and ignored is undetectable otherwise |
| 7 | **MEASURE** is chunked prefill on? | P1 probe |
| 8 | **MEASURE** does closing the stream abort vLLM? | P1. If not, the gateway sends an explicit abort, and that is a finding |
| 9 | `p99_spread` is a registered shed reason that nothing emits | needs the calibration numbers from P1 |
| 10 | the Redis Lua has no executing test | needs a real Redis, or `fakeredis[lua]` |
