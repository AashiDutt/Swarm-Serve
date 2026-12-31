# SwarmServe: the design

**The idea in one line:** when too many agents share a small GPU, they fill its KV memory and slow each other down. So
SwarmServe decides which work enters the GPU, where it runs and when, and it adds an agent only when the GPU has room.

Numbers are **measured** on one RTX A6000, unless the text says **predicted**. All results are in
[RESULTS.md](report/RESULTS.md) (runs 1 to 15) and [RESULTS2.md](report/RESULTS2.md) (runs 21 to 25, V2, HAMi, Locust).
"Rules on" is the gateway with all its controls. "Rules off" is a plain proxy with round robin. The **full system** is the rules on, and a team size
that follows the load (1 to 5 agents for each task, about 2 on average).

| Part | Question |
|---|---|
| [0](#part-0-the-app) | What is the app? |
| [1](#part-1-capacity) | How many agents fit? |
| [2](#part-2-the-cluster) | What runs where? |
| [3](#part-3-guardrails-and-admit) | Who may enter? |
| [4](#part-4-place) | Which worker gets the request? |
| [5](#part-5-queue) | Who goes first? |
| [6](#part-6-hop-and-warmup) | When does KV move? |
| [7](#part-7-the-app-on-the-serve-path) | Does the app use all of this? |
| [8](#part-8-the-course-questions-with-scrapes) | The course questions, with scrapes |

## Part 0. The app

**Track B, a tool-using agent:** coding agents fix bugs, add features and answer questions in small Python repositories.
A hidden test grades each task.

An agent sends its whole conversation again at each step. So its prompt grows, and most of each prompt is text that the GPU
has already computed.

| Shared text | Unique text |
|---|---|
| Rules and tool schemas, for all agents | Tool results |
| Task text, for the agents of one task | The conversation of each agent |

**Two kinds of work:** eight live teams, and one background team that is refused first.

## Part 1. Capacity

**KV memory should fill first:** each agent holds KV for its whole conversation, so many agents can use more memory than the model itself.

```
KV for one token  = 2 (K and V) x 36 layers x 8 KV heads x 128 dim x 2 bytes = 147,456 bytes
KV for one worker = 48.3 GB x 0.425 - 8.05 weights - 1.66 overhead = 10.8 GB = 73,378 tokens   (predicted)
```

| KV pool | Tokens per worker | Agents at 8,192 tokens | Agents at 4,500 tokens | Both workers, at 4,500 |
|---|---|---|---|---|
| 100% (predicted) | 73,378 | 8 | 16 | 32 |
| 100% (measured by vLLM) | 79,680 | 9 | 17 | 34 |
| **40%, used in most runs (measured)** | **30,464** | **3** | **6** | **12** |

- **We made the pool small on purpose:** at 40%, KV is scarce, so we can see if the gateway protects it.
- **The prediction was correct for teams of 5 with the rules off:** KV was 100% full in run 3. With the rules on, KV had free room and the
  compute was the next limit.
- **The runs with the full pool (21 and 22) used 76,288 tokens:** we set the pool from the first measurement, which was a little smaller.
- **The prediction was a little low:** the real overhead was about 0.3 to 0.8 GB, and not 1.66 GB.
- **The first estimate, before the runs, was 82,662 tokens:** it gave the same first limit.

## Part 2. The cluster

![SwarmServe architecture](docs/images/architecture.png)

| Decision | Why | The cost |
|---|---|---|
| **Two vLLM workers on one GPU** | To build and test routing and gateway controls, and the failure of one worker | A second copy of the weights, so 26% less KV (predicted: 31%). Two workers were not faster than one |
| **Our own gateway** | The decision needs the free KV and the prefix cache of each worker | One process, so it is a single point of failure |
| **No prefill/decode split** | On one GPU, a split adds a KV transfer and no compute | We cannot scale the two stages separately |
| **Qwen3-4B** | It calls tools, and two copies fit | It solves few of the larger tasks |
| **HAMi is not in the default setup** | Its memory limit works, but vLLM already limits its own memory. Its 50/50 compute limit did not protect a quiet user | We tested it alone, without the agents |

vLLM owns batching, KV blocks and preemption. We only decide what enters, where and when.

## Part 3. Guardrails and admit

**Guardrails stop bad requests, and admit stops good requests that the GPU cannot serve now:** if we send everything, vLLM fills its
memory and stops requests in the middle. So we refuse early, with a time to try again.

| Check, in order | Answer | Meaning |
|---|---|---|
| Guardrails | 400 | The request is not valid |
| `over_model_len` | 400 | Prompt and answer do not fit in 8,192 tokens |
| `tenant_tokens` | 429 | This tenant used its tokens for this minute |
| `kv_pressure` | 503 | All workers are over 90% KV use |
| `queue_depth` | 503 | Too many requests wait |
| `ttft_slo` | 503 | Live users wait too long, so background work must stop |
| `p99_spread` | 503 | One worker is slow, so background work must stop |
| `deadline_unmeetable` | 429 | It cannot finish in time |

**KV reservation:** before a request goes to vLLM, we reserve KV for its prompt and its expected answer. If there is no room, the request
waits in our queue. The expected answer is the p95 of past answers plus 20%, because the maximum would waste memory.

**This is the part that stopped preemption:** the 90% rule is only a backup, and it never had to act in the runs.

**Overflow:** only a 503 or a 529 may leave. We record the decision and send nothing.

## Part 4. Place

**We wrote a cache-aware router:** prefix first, and then power of two choices.

1. **Filter:** skip a worker that is not healthy or is over 80% KV use. If all are full, the request waits in our queue.
2. **Prefix first:** if a worker holds at least 80% of the prompt and has fewer than 6 requests in progress, choose it. So vLLM computes only the new
   part of the conversation.
3. **Then power of two choices:** if that worker is too busy, the cache is not worth the wait. So compare two workers and take the one with the better score
   (cache and load). We have only two workers, so we always compare both.

**How it knows the cache:** it keeps a list of the prompt blocks that each worker got. vLLM reports the cached tokens of each answer, so we correct the list
when vLLM deleted something.

| | Round robin (run 7) | Prefix first (runs 5 and 6) |
|---|---|---|
| Prompt tokens from the cache | 68% | 86%, 87% |
| Solved tasks | 31 | 31, 34 |

**The result:** it saved prompt work, and it did not clearly solve more tasks.

## Part 5. Queue

**Requests should wait in our queue, and not inside vLLM:** in our queue we can order them or refuse them. Inside vLLM they fill the KV memory, and
vLLM then stops some of them and computes their prompts again.

![Requests that wait in our queue and inside vLLM, for runs 3, 11 and 5](plots/queue_depth.png)

- **Who goes first:** the request with less time left. Background work gets a 10-second penalty. In the GPU test, this order was correct in 5 of 5 tries for each case.
- **When a client leaves:** we close the connection, so vLLM stops and its KV is free again.
- **When a worker returns:** we built a slow start, and it made the wait longer (9.5 and 10.3 s, against 4.8 and 6.5 s). A new worker is almost as fast as an old one, so
  it is off now.

**The open problem:** background work can starve, because it has no fixed share. With the rules on, no V2 run solved a background task.

## Part 6. Hop and warmup

**No KV moved in any run:** prefill and decode of a request run on the same worker, so there is nothing to copy. We send the agent to its cache, and not the cache to the
agent. In run 5, only 8 of 632 steps changed worker.

**A new worker is ready, but it is not warm for a prompt:** it must compute that prompt one time.

| Median of ten restarts | Time to first token |
|---|---|
| First answer after the restart | 0.26 s |
| Next answers, new prompts | 0.23 s |
| The same prompt again | 0.09 s |

## Part 7. The app on the serve path

**Every agent call goes through the gateway:** guardrails, admit, place, queue, vLLM. In the first 15 runs, all 14,363 calls are in the gateway log. In the second session, 1 of
15,168 calls is missing, because of a bug in our queue. We corrected it after the runs.

**The team size changes with the load:** 5, 3, 2 or 1 agents, by the share of KV that is reserved. It is 1 when any request waits.

**V2, divided work:** in the first runs, agents raced on the same task, so more agents mostly repeated the same work. In V2, a manager divides the task, and a scheduler
starts an agent only when the GPU has room.

**What each part gave us:**

| Question | Answer |
|---|---|
| Do fewer agents solve more? | Yes, when the agents repeat the same small task. 5 agents for each task solved 16 and 16 tasks. The full system, with about 2, solved 31 and 34 |
| Is that because of the gateway? | Mostly not. With teams of 2, the runs solved 28 with the rules off and 30 with them on |
| What did the gateway give? | No preemption, and more prompt text from the cache |
| Did V2 help? | It passed its rule: 4 and 8 solved tasks against 0 and 4, with 20% fewer tokens. The noise is large |

**Rules that we set before the runs:**

- **The score** is the number of tasks solved in time.
- **Overload** means that the live p95 wait is two times its light-load value, and that vLLM has waiting requests in half of the scrapes.
- **The latency target** is two times the live p95 wait of a trial with one team. It then stays fixed.
- **Noise:** the main setups run twice. We claim no statistical significance.
- **Runs 13 to 15 came later:** we added them after runs 1 to 12, to see if small teams alone explain the gain. We wrote the question down before we ran them.

## Part 8. The course questions, with scrapes

The last gateway scrape of each run is in `metrics/gpu/`. "First" is runs 1 to 15, and "second" is runs 21 to 25 and V2.

### 1. What is the app, and which tokens are shared?

Coding agents. The rules, the tool schemas and the task text are shared, and the tool results are unique. In run 5, 86% of the prompt tokens came from the cache. This includes
an agent's own earlier steps.

```
orch_prefix_tokens_total{kind="cached"} 1510336     # run 5
orch_prefix_tokens_total{kind="prompt"} 1750525
```

![KV use and computed prompt tokens, with and without the prefix cache](plots/prefix_kv.png)

### 2. What dies at guardrails, admit, place and queue?

| Stage | Reason | First | Second | Code |
|---|---|---|---|---|
| Guardrails | A bad request | 0 | 0 | `app/guardrails.py:47` |
| Admit | `over_model_len` | 95 | 1,229 | `control/gateway/admission.py:246` |
| Admit | `ttft_slo`, background only | 762 | 1,755 | `control/gateway/admission.py:284` |
| Admit | `queue_depth` | 156 | 787 | `control/gateway/admission.py:519` |
| Admit | `deadline_unmeetable` | 0 | 13 | `control/gateway/admission.py:291` |
| Admit | `tenant_tokens` | 0 | 0 | `control/gateway/admission.py:258` |
| Place | `no_eligible_pod` | 141 | 110 | `control/router/router.py:426` |
| Queue | `timeout_queue` | 0 | 1 | `control/gateway/workerqueue.py:260` |

**One name is not exact:** `no_eligible_pod` also appears when a call to vLLM reaches its 60 s limit. So we do not know how many of these died at Place.

```
orch_shed_total{reason="over_model_len",code="400"} 252     # S3, five agents on the same work
orch_shed_total{reason="ttft_slo",code="503"} 839
orch_shed_total{reason="queue_depth",code="503"} 151
orch_shed_total{reason="deadline_unmeetable",code="429"} 13
orch_shed_total{reason="no_eligible_pod",code="503"} 10
orch_shed_total{reason="timeout_queue",code="503"} 1
```

We also triggered each rule on purpose on the GPU. 31 of 32 checks passed (`report/session2/rules.json`). The other one had a wrong test prompt, and it passed in the repeat.

### 3. Where do we prevent work that will time out?

At admit (`deadline_unmeetable`) and in our queue (`timeout_queue`). In both rule tests, vLLM got 0 calls for the refused request.

### 4. Where do we protect KV?

At the reservation, before the request goes to vLLM (`control/gateway/reserve.py:129`). The backup is `kv_pressure` (`control/gateway/signals.py:347`).

| | Run 3, rules off | Run 11, rules on | Run 5, rules on |
|---|---|---|---|
| Agents for each task | 5 | 5 | 1.6 on average |
| Preemptions | 34 | 0 | 0 |
| Highest KV use | 100% | 76% | 78% |
| Solved tasks | 16 | 16 | 31 |

So the rules protected the KV, but they did not solve more tasks alone.

### 5. Where do we put interactive traffic first?

- **In our queue:** background work gets a 10-second penalty (`control/gateway/signals.py:392`).
- **At admit:** `ttft_slo` and `p99_spread` refuse only background work.
- **In vLLM:** we send a priority with each request.

### 6. Where do we stop one tenant from owning the GPU?

At admit, with a token limit for each minute (`control/gateway/admission.py:258`). The limit was too high to act in the runs. In the rule test, one tenant got a 429 and another one got a 200.

```
orch_shed_total{reason="tenant_tokens",code="429"} 3        # rule test
```

### 7. Where do we hop, and what is not copied?

Nowhere, so no KV is copied. The code can write a hop record (`control/router/kvbus.py`), but it moves no KV tensor.

```
orch_kv_transfer_total 0                                    # the same in all 28 runs
orch_kv_transfer_tokens 0
```

### 8. Where do we evict, and what becomes a ghost?

vLLM evicts, and our gateway evicts nothing. If vLLM deletes a prefix and our list still has it, that record is a ghost, and the router sends work to a cache that is not there. We correct the list after each
answer (`control/router/prefix_index.py:94`), and we clear it when a worker restarts (`control/gateway/admission.py:536`).

```
orch_prefix_ghost_total 517                                 # S3, five agents on the same work
orch_prefix_ghost_total 0                                   # S8, divided work
```

### 9. Where is the engine scheduler?

After our four stages. We decide what enters, and vLLM decides what runs in each step.

```
guardrails -> admit -> place -> our queue  ->  | vLLM: waiting -> running (or preempted) |
```

| One scrape | Waiting in our queue | Waiting in vLLM | Running | KV use |
|---|---|---|---|---|
| Run 3 at 117 s, both workers | no queue | 19 and 8 | 9 and 9 | 93% and 90% |
| Run 5 at 30 s, both workers | 2 and 2 | 0 and 0 | 5 and 8 | 78% and 55% |

More detail is in the [notebook](notebook/part5_queue.ipynb).

### 10. What limited concurrency on this GPU?

**KV memory**, with the rules off and teams of 5. It was 100% full in run 3, and at most 28 of the 32 seats of one worker were in use. With the rules on, KV had free room, and the compute was the next limit.

### 11. Four alerts

All four fired in the second session (`cluster/monitoring/alerts.yml`). Most worker alerts were our own restarts.

| Alert | It fires when | First action |
|---|---|---|
| `LiveTTFTOverTarget` | The live p95 wait is over the target for 1 minute | Find why requests wait. Run fewer agents |
| `KVFullAndPreempting` | KV use is over 90% and vLLM preempts | Check that the rules are on |
| `WorkerDownOrStale` | A worker is down, or its metrics are older than 15 s | Restart this worker |
| `SolvedTasksFall` | Fewer than 35% of tasks are solved in 5 minutes | Compare "too late" with "wrong" |

### 12. If we scale, which pool?

**Decode, with its KV:** the cache removed most of the prefill work, and about 95% of the time in vLLM was decode in S8. Our workers do both jobs, so today we would add one full worker on a **new** GPU.

### 13. What changes at 10 times the traffic?

This is a plan, and not a measured result.

1. Start one agent for each task, and add agents only when they help.
2. Give each tenant a real limit, and give background work a small fixed share.
3. Use the full KV pool. It is about 2.5 times larger on the same GPU.
4. Measure the limit again. Here, the latency target failed at 32 live users.
5. Add GPUs, with one full worker on each.

**Three wrong next moves:**

- **A higher `max-num-seqs`:** KV is the limit, so more seats cause more preemption.
- **Another worker on the same GPU:** it needs a copy of the weights and leaves less KV.
- **More agents for each task:** teams of 5 solved 16 tasks, and the full system solved 31 and 34.

### Overflow and cold start, to be exact

- **Overflow:** a 429 never leaves (`control/router/overflow.py:60`). The limit is a number of requests, and the target model is the same Qwen3-4B. In the GPU test, 3 decisions were recorded and **0 requests were sent**.
- **The cold start is not our latency target:** the target of the first session was 1.793 s, from a trial under load. The first answer after a restart took 0.26 s.

### Dashboards

| The course asks for | Our dashboard | Picture |
|---|---|---|
| Cluster | `hardware.json` | [runs 21 to 25](plots/dashboards/runs-21-25/1-hardware.png) |
| Success and failures | `success.json` | [runs 21 to 25](plots/dashboards/runs-21-25/6-success.png) |
| Gateway, refusals by reason, queue depth by worker | `gateway.json` | [runs 21 to 25](plots/dashboards/runs-21-25/2-gateway.png) |
| Router | `routing.json` | [runs 21 to 25](plots/dashboards/runs-21-25/3-routing.png) |
| vLLM | `inference.json` | [runs 21 to 25](plots/dashboards/runs-21-25/4-inference.png) |
| Mooncake or KEDA | None: no KV moved, and the number of workers was fixed | |

This is the router dashboard, with run 3 (rules off) until 13:00 and then run 5 (full system). Run 5 also had fewer agents, so the gateway alone did not cause the change.

![Routing and KV cache dashboard, run 3 and then run 5](plots/dashboards/runs-03-05/3-routing.png)

All 30 pictures are in [plots/dashboards/](plots/dashboards/README.md).

## What we left out, and why

| Left out | Reason |
|---|---|
| Optimizer that tunes itself | The project did not ask for it. The team size still reacts to the load |
| Modal | It has no RTX A6000, and it can stop a GPU job during a measurement |
| Real KV transfer, second GPU | One GPU has nothing to transfer |
| Remote overflow | The decision is built and tested. No remote model is connected |
| Duplicate requests from clients that try again | The gateway does not remove them |

The full log of the laptop tests, and of each fault that we found, is in the Git history of this file.
