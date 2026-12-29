# TinyHarness: final plan

**Goal:** close the gaps after the 15 GPU runs. Keep the architecture, the model settings and all 15 results. Do not run the full benchmark again. A second, separate experiment (section 6) asks which agent work is worth its GPU time.

**Setup:** one RTX A6000 (Lambda, $1.09 per hour), two vLLM 0.36.0 workers, Qwen3-4B-Instruct-2507 in BF16.

**GPU memory for all calculations:** the rented card reported 46,068 MiB = 48.306 GB. Each worker gets 42.5% = 19,579 MiB = 20.530 GB. The full KV pool is 73,378 tokens on paper and 76,288 to 79,680 measured. The 40% test pool is 30,464 tokens (measured). Check `nvidia-smi` again on the next card, and stop if the value is different.

## 1. Architecture

`[now]` ran on the GPU. `[local]` is tested locally only. `[new]` must be built.

```
 LAYER 1  APP: TinyHarness coding agents                              [now]
          Agent scheduler: 1 to 5 agents for each task
          Worth policy: divide the task, never copy it              [local]
                 |                                    ^
                 | requests                           | answers, refusals
                 v                                    |
 LAYER 2  GATEWAY :8080
          Guardrails -> Admit -> Place (chooses the worker)           [now]
          Request scheduler, one queue for each worker:
            deadline, priority, aging, KV reserve                     [now]
          Tenant limit, KV over 90%, stale metrics                    [local]
          Slow worker: live work avoids it, background is refused     [local]
          Slow start for a returned worker                            [new]
             |                      |                      |
          Queue A                Queue B            503 / 529 only
             |                      |                      v
             v                      v               OVERFLOW     [local]
 LAYER 3  Worker A :8000         Worker B :8001     decision is recorded,
          vLLM scheduler         vLLM scheduler     nothing is sent, max 20
          prefill + decode       prefill + decode
          KV 30,464 tokens       KV 30,464 tokens   (40% test limit)  [now]
             |                      |
             v                      v
 LAYER 4  1x RTX A6000, 48 GB, shared by both workers                 [now]

 NOT IN THE REQUEST PATH
 HAMi     Scheduler + device plugin on k3s. Limits the GPU memory     [new]
          and compute of Worker A and Worker B.
 METRICS  Workers -> gateway: used by Admit and Place                 [now]
          All layers -> Prometheus -> Grafana, notebook               [now]
          Prometheus -> four alerts                                   [new]
```

| Scheduler | It decides | Status |
|---|---|---|
| Agent scheduler | How many agents work on a task | Now |
| Gateway request scheduler | Which request goes next, after Place chose the worker | Now |
| vLLM scheduler | Which sequences run in the next GPU step | Now |
| HAMi | How much GPU memory and compute each worker can use | New |

HAMi works when a worker starts and while it runs. It does not see single requests. With one GPU it has no choice of GPU, so the test is about its limits.

## 2. Changes without a GPU

| # | Change |
|---|---|
| C1 | **Notebook** for all 15 runs, with saved output: latency, queues, KV, cache, preemptions, tasks solved, cost. Prove that 14,363 of 14,363 app calls match the gateway log (status 200: 12,120 in the gateway log, 12,076 in the app log; explain the 44). Use a new file or `part5_queue.ipynb`, because a test keeps `part5.ipynb` without output. |
| C2 | **Metrics:** `orch_guard_rejected_total{reason}` with `bad_json`, and why a request waits: KV, seat, or a large request in front |
| C3 | **Dashboards:** our queue for each worker, and a "Success and failures" view (`control/observability/five.py`) |
| C4 | **Four alerts** in the real Prometheus: live p95 TTFT over 1.793 s, KV high with preemptions, worker down or metrics stale, solved tasks fall |
| C5 | **Overflow** (`control/router/overflow.py`): remove the 64-token limit, use the remaining time, count the 20 requests safely with many threads, never retry or overflow after the first token |
| C6 | **Slow start** after a worker restart: 4, 8, 16, 24, then 32 seats, only while latency and errors are good |
| C7 | **Test scripts:** each admission rule (a draft is in `results/drafts/trigger_rules.py`), and Locust with long prompts, streaming, live and background tenants |
| C8 | **HAMi on k3s:** new settings for our two workers. The old class files use other models, 16,384 MiB for each worker (we need about 19,600) and a missing `setup/` path. |
| C9 | Repair or remove `make smoke` |

Test all changes with the stub engines first.

## 3. GPU experiments

**Session A: needed for the submission**

| # | Experiment | What it must show | Time |
|---|---|---|---|
| - | Setup and smoke test | Record the default `max_num_batched_tokens` | 45 min |
| A1 | Each admission rule. KV over 90% on one worker, then on both. | Correct status, reason and retry time. No engine call for a refusal. Recovery. Overflow decisions are recorded, up to the limit. Alerts fire. | 20 min |
| A2 | Full KV pool: controls off, controls on, then one engine | The next limit after KV | 30 min |
| A3 | Long new prompts beside live answers, then load in steps | Time between tokens, what fails first, recovery | 40 min |
| A4 | One agent for each task, controls on, 2 runs | If small teams and the gateway rules work together | 15 min |
| A5 | Queue order, and warm-up after 10 restarts | Which request starts first, and the first TTFT | 30 min |
| A7 | Restart a worker, with and without slow start | p95 and p99 TTFT, errors | 15 min |
| - | Copy the results to the Mac | All files are there | 15 min |

Run A1 with `python -m benchmarks.rules --output results/rules`. It needs the engine ports free. It passed on stub engines, and it has not run on the GPU.

**Session B: HAMi, after A in the same rental**

Use an unequal load: a heavy swarm on one worker, one live user on the other. Keep the KV pool the same in all cases.

| # | Experiment | What it must show | Time |
|---|---|---|---|
| - | Install k3s and HAMi, start both workers | Both workers answer | 60 min |
| H1 | k3s, no limits, 2 runs | The new baseline | 15 min |
| H2 | Memory limit only, 1 run | Probably no change, because vLLM already limits its memory | 10 min |
| H3 | Memory and 50/50 compute limit (`force`), 2 runs | If the live user is protected, and what the heavy worker loses | 15 min |

**Session C: optional, after the submission**

| # | Experiment | Time |
|---|---|---|
| - | Setup and export | 60 min |
| P1 | Placement: `p2c`, `least_loaded`, `random`, `max`, 2 runs each. `ORCH_ROUTING` supports `least_loaded`, `random` and `max`; `kv` is prefix first, then `p2c`. | 60 min |
| P2 | Shared KV with LMCache, for a real hop. First check that it supports vLLM 0.36.0. | 50 min |
| P3 | Other `max_num_batched_tokens` and `max_num_seqs`, one change for each run | 35 min |

## 4. Time and cost (estimates)

| | Planned | With 25% spare time | Cost |
|---|---|---|---|
| Session A | 3.5 h | 4.4 h | $3.80 to $4.80 |
| Session B | 1.7 h | 2.1 h | $1.80 to $2.30 |
| **A and B** | **5.2 h** | **6.5 h** | **$5.60 to $7.10** |
| Session C | 3.4 h | 4.3 h | $3.70 to $4.70 |

**Budget for A and B: $10.** Modal is not needed: the instructor accepts a recorded overflow decision with a named model, a reason and a limit.

One full run took 6 to 7 minutes in the first session. A change of engine settings added about 2 minutes.

## 5. Rules for the agent

1. The user rents and stops the GPU, sets all keys, and pushes the code. Commit locally only.
2. Never ask for, open or print a key.
3. Do not start a GPU session before the stub tests pass.
4. Keep the model, the tasks, the seed and the 1.793 s TTFT target. Change one thing for each run.
5. Give the new results a new version label. The 15 runs stay as the baseline without HAMi.
6. Save a pass or fail file and the raw scrapes for each proof.
7. Report null results and failures. Never invent a number, and never claim a planned feature as built.

**Not planned:** a live overflow server (the code can call one, tested with a stub), KEDA, a prefill/decode split with Mooncake or NIXL (it needs two GPUs), a harness that improves itself, FP8 (this GPU does not support it).

## 6. Second experiment: which agent work is worth it?

**Message:** SwarmServe does not only make a wasteful swarm faster. It finds the agent work that is worth doing, and then serves that work efficiently. This is the goal. It is not a result before the GPU runs show it.

**Why new tasks:** the first 60 tasks are one small job each. More agents could only repeat the same work, and one agent solved as many as a team.

| | First set | Second set |
|---|---|---|
| Source lines in the repositories | 1,208 | 10,044 (adds `mistune` and `sqlparse`, BSD-3-Clause) |
| Tasks | 60, one job each | 32: 12 small, 8 coupled (two files, must not be divided), 12 wide (3 or 4 separate bugs) |
| Work for each run | A faster run got more tasks | The same 32 tasks, then the run ends |

**The policy (`app/worth.py`):**

1. A question gets one agent.
2. For code, a manager makes one short call and lists the separate parts. Code checks the list. Parts with a common file become one part. A bad list means one agent.
3. Each part gets one agent. Nobody gets a copy of the work of another agent. The load decides how many run at the same time.
4. The first agent to change a file owns it. So the changes always fit together.
5. An agent that repeats a call three times with the same result stops. A change that breaks a passing test is not used.
6. A second try needs a visible test that fails, 25% of the time left, and room on the GPU. Background work gets none.

**Runs (`experiments/worth.yaml`):** one agent, fixed swarm of five, and worth policy, twice each, with the gateway controls on. The order is 1-2-3-3-2-1.

    python benchmarks/run_all.py --config experiments/worth.yaml --output results/worth

**The claim holds only if** the worth policy (1) uses fewer tokens for each solved task than the fixed swarm, and (2) solves at least as many tasks as one agent. The report shows both, and compares each task with itself. If one fails, report that.

**Estimated time:** 6 runs of 6 to 10 minutes and a trial of about 15 minutes, so 50 to 75 minutes, or $0.90 to $1.40. This is not in the table of section 4.

**Rehearsal on stub engines (it says nothing about the model):** all six runs finished. The worth policy used fewer tokens for each solved task than the fixed swarm, but more than one agent. A stub does not gain from a short context, so only the GPU can show if a division is worth its extra tokens. The gateway refused some background plans while live latency was over the target. That is the intended rule.

**Limits:** the wide tasks are made from separate bugs, so they show what a good division can give, and not how often real work can be divided. The model has probably seen both libraries in training. With 32 tasks, only a large difference in solved tasks can be significant.

## Progress

| Part | Status |
|---|---|
| 1 | Done. The memory values are those of the rented card. |
| 2 | Overflow done (C5). It records the decision and sends nothing when only `OVERFLOW_MODEL` is set. Tested on stub engines. The GPU test is part of A1. |
| 3 | Guardrail counter (first half of C2) and rules script (first half of C7) done, and tested on stub engines. The GPU test is A1. |
| 4 | Slow worker rule and three comparison policies done, and tested on stub engines. The GPU test is part of A1. The comparison is P1. |
| 5 to 8 | Not started |
| Second experiment | Built, and tested on stub engines only. The GPU runs are open. |

Found in Part 3:

- Fixed: after a bad overload, the wait estimate stayed high and every call was refused with `deadline_unmeetable`. The 15 runs had no such refusal.
- Fixed: a new gateway read the old TTFT history of an engine as current, and could refuse with `p99_spread`.
- Fixed: a frozen worker made every call and `/metrics` wait for the full timeout. Now one call waits.
- Fixed in Part 4: `p99_spread` refused all calls while one worker was still fast. Now live calls go to the other worker, and only background calls are refused.
- `no_headroom` cannot occur when the gateway controls are on, because the request then waits for KV in our queue. `kv_free` comes from Place, when every worker is full and nothing runs that could free memory. No run or test has met it.
