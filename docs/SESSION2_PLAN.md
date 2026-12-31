# SwarmServe: final plan

**Status:** all of sessions A and B ran on 2026-12-29. The results are in `report/RESULTS2.md`. Section Progress says what is left.

**Goal:** close the gaps after the 15 GPU runs. Keep the architecture, the model settings and all 15 results. Do not run the full benchmark again. V2 (section 6) is a separate experiment with new tasks and eight runs.

**Setup:** one RTX A6000 (Lambda, $1.09 per hour), two vLLM 0.36.0 workers, Qwen3-4B-Instruct-2507 in BF16.

**GPU memory for all calculations:** the rented card reported 46,068 MiB = 48.306 GB. Each worker gets 42.5% = 19,579 MiB = 20.530 GB. The full KV pool is 73,378 tokens on paper and 76,288 to 79,680 measured. The 40% test pool is 30,464 tokens (measured). Check `nvidia-smi` again on the next card, and stop if the value is different.

## 1. Architecture

All parts ran on the GPU: `[now]` in the first session, `[GPU]` in the second one.

```
 LAYER 1  APP: SwarmServe coding agents                               [now]
          Agent scheduler: 1 to 5 agents for each task
          V2: task manager + task graph, agents, results board      [GPU]
          V2: adaptive agent scheduler                              [GPU]
                 |                                    ^
                 | requests                           | answers, refusals
                 v                                    |
 LAYER 2  GATEWAY :8080
          Guardrails -> Admit -> Place (chooses the worker)           [now]
          Request scheduler, one queue for each worker:
            deadline, priority, aging, KV reserve                     [now]
          Tenant limit, KV over 90%, stale metrics                    [GPU]
          Slow worker: live work avoids it, background is refused     [GPU]
          Slow start for a returned worker (off by default)            [GPU]
             |                      |                      |
          Queue A                Queue B            503 / 529 only
             |                      |                      v
             v                      v               OVERFLOW     [GPU]
 LAYER 3  Worker A :8000         Worker B :8001     decision is recorded,
          vLLM scheduler         vLLM scheduler     nothing is sent, max 20
          prefill + decode       prefill + decode
          KV 30,464 tokens       KV 30,464 tokens   (40% test limit)  [now]
             |                      |
             v                      v
 LAYER 4  1x RTX A6000, 48 GB, shared by both workers                 [now]

 NOT IN THE REQUEST PATH
 HAMi     Scheduler + device plugin on k3s. Limits the GPU memory     [GPU]
          and compute of Worker A and Worker B. Tested alone, without the agents.
 METRICS  Workers -> gateway: used by Admit and Place                 [now]
          All layers -> Prometheus -> Grafana, notebook               [now]
          Prometheus -> four alerts                                   [GPU]
```

| Scheduler | It decides | Status |
|---|---|---|
| Agent scheduler | How many agents work on a task | Now |
| Gateway request scheduler | Which request goes next, after Place chose the worker | Now |
| vLLM scheduler | Which sequences run in the next GPU step | Now |
| HAMi | How much GPU memory and compute each worker can use | Tested alone on the GPU. The memory limit works, the compute limit did not help |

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

All of them are done. Section Progress names the files.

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

`bash cluster/scripts/box.sh a` runs A1 to A7 and then V2. It goes on where it stopped. `RUNBOOK.md` has every step.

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

## 6. V2: collaborative swarms

**Message:** SwarmServe does not only make a wasteful swarm faster. It finds the agent work that is worth doing, and then serves that work efficiently. This is the goal. It is not a result before the GPU runs show it.

**New tasks:** in the first 60 tasks, more agents could only repeat the same work. V2 has 32 new tasks on 10,044 source lines (1,208 before). `mistune` and `sqlparse` (BSD-3-Clause) are the added code.

| Shape | Tasks | What it tests |
|---|---|---|
| Small | 8 | One bug. One agent is enough. |
| Coupled | 6 | One problem in two files. Nobody must divide it. |
| Wide | 10 | 3 or 4 separate bugs. Agents can work at the same time. |
| Ordered | 8 | A feature in 2 or 3 steps. A later step needs the code of an earlier one. |

**How it works (`app/collaborate.py`):**

| Part | What it does | S4, S5 | S6, S8 |
|---|---|---|---|
| Task manager | One short call lists the parts and their order. Code checks it. A bad plan means one agent. | yes | yes |
| Task graph | A part starts when the parts it needs are done. The agent library runs the graph. | yes | yes |
| Results board | The state, the files and a one-line report of each finished part. The parts that need it get them. | yes | yes |
| File owner | The first agent to change a file owns it. | yes | yes |
| Repair | One more agent if a visible test fails | if 25% of the time is left | also only if the GPU has room, never for batch work |
| Adaptive scheduler | Starts an agent only if the gateway has room. First the part that most others wait for. No part whose need has failed. Stops an agent that repeats itself. | no | yes |

The board is not a chat. Agents cannot send free messages, because each message costs tokens in a window of 8,192.

**The eight runs (`experiments/v2.yaml`):** the same 32 tasks, tests, model settings and limits in each run.

| Run | Configuration | Purpose |
|---|---|---|
| S1 | Single agent, controls off | New workload baseline |
| S2 | Single agent, controls on | Infrastructure without swarms |
| S3 | Competitive swarm of five, controls on | Redundant parallel exploration |
| S4 | Collaborative swarm, controls off | Task decomposition |
| S5 | Collaborative swarm, controls on | Application and infrastructure |
| S6 | S5 and the adaptive scheduler | Smarter work selection |
| S7 | S2 again | The single-agent baseline again |
| S8 | S6 again | The collaborative result again |

    python benchmarks/run_all.py --config experiments/v2.yaml --output results/v2

S7 and S8 use another task order and sampling seed (8, not 7). The same seed would mostly repeat the same answers and show no noise.

**Batch work (every 8th task):** if the gateway refuses it, the client asks again until the time limit of the task. In the first rehearsal it gave up after four refusals, and each run with controls lost four tasks for that reason only.

**The report gives:** solved tasks for each shape, parts that are right, total tokens (cancelled work included), manager tokens and time, GPU time, and each task against itself.

**The V2 claim holds only if** S6 and S8, against S2 and S7, (1) solve at least as many tasks, and (2) use fewer tokens for each solved task or solve more for each GPU-hour. Report anything else as it is.

**Estimated time:** 8 runs of 6 to 10 minutes and a trial of about 15 minutes, so 65 to 95 minutes, or $1.20 to $1.75. Setup is extra. This is not in the table of section 4.

**Rehearsal on stub engines (it says nothing about the model):** all eight runs finished. S6 and S8 solved the same number of tasks as S2 and S7, and used 59% more tokens. The stub does not gain from a short context or from help, so it can only show the cost of the coordination: the manager used 2% of the tokens, and the extra agents and about 15 repairs in each run used the rest. On the GPU, V2 must solve enough extra tasks to pay for this.

**Limits:**

- We made the wide and ordered tasks. They show what a good division can give, and not how often real work can be divided.
- The ordered tasks name the functions, so an agent could write a later step without the earlier one. Its test would still fail alone.
- Three of the eight ordered tasks have no visible test that fails at the start, so a repair cannot start from it.
- The model has probably seen both libraries in training.
- S1, S3, S4 and S5 run once. With 32 tasks, only a large difference in solved tasks can be significant.

## Progress

| Part | Status |
|---|---|
| 1 | Done. The memory values are those of the rented card. |
| 2 | Done. A1 recorded the overflow decisions on the GPU and sent nothing. |
| 3 | Done. A1 passed on the GPU, after one wrong test prompt was corrected. |
| 4 | Done. A1 tested the slow worker rule. The comparison of placement policies (P1) did not run. |
| 5 | Done. A5 showed the queue order. A7 showed that the slow start does not help, so it is off. |
| 6 | Done. Ten restarts: ready after 39 s, first answer 0.26 s. |
| 7 | Done. The smoke test passed 11 of 11 on the GPU. |
| 8 | Done. Dashboards and alerts recorded both sessions. Locust and HAMi ran on the GPU. |
| V2 | Done. It passed its rule, with much noise. |

Left to do:

- More seeds for S1, S2, S4 and S6. This needs a GPU, about 10 minutes for each run.
- A small fixed share for background work, then one GPU run to test it.
- Session C (P1 to P3) is optional.
- The user pushes the repository and rotates the keys.

Found in Part 3:

- Fixed: after a bad overload, the wait estimate stayed high and every call was refused with `deadline_unmeetable`. The 15 runs had no such refusal.
- Fixed: a new gateway read the old TTFT history of an engine as current, and could refuse with `p99_spread`.
- Fixed: a frozen worker made every call and `/metrics` wait for the full timeout. Now one call waits.
- Fixed in Part 4: `p99_spread` refused all calls while one worker was still fast. Now live calls go to the other worker, and only background calls are refused.
- `no_headroom` cannot occur when the gateway controls are on, because the request then waits for KV in our queue. `kv_free` comes from Place, when every worker is full and nothing runs that could free memory. No run or test has met it.

Found in Parts 5 to 8:

- Fixed: the notebook said that requests in our queue waited for KV. They could also wait for the shared prefill budget, and the 15 runs did not record which. The gateway now counts the wait by reason.
- Fixed: a refusal from Place reached the client without its reason code.
- In the 15 runs, 141 answers started and then met their 60-second limit. The gateway log calls this `no_eligible_pod`, which is a poor name.
- `KVFullAndPreempting` is true in the overloaded runs without controls (30% to 95% of the scrapes) and in no run with controls.
- The slow start can make the wait longer, because the other worker carries more load in that time. A7 confirmed it, and it is now off by default.

Found in the second GPU session:

- Fixed: the terminal label of the trial counted five agents for each swarm. V2 had one.
- Fixed: a test started by hand did not set the model name, and vLLM refused every call with 404.
- Fixed: two tests had a wrong setup (context window, background order). Both passed when repeated on the GPU.
- Background work can starve while live users are over the target.
