# SwarmServe: many coding agents on one small GPU

I built a control plane in front of vLLM that lets many coding agents share **one RTX A6000 (48 GB)**. It decides which
agent work enters the GPU, which worker runs it and when, and it refuses work that cannot finish in time. I then ran
**28 agent runs** with graded coding tasks on the GPU, and separate tests of the queue, failures, HAMi and Locust load. The
results that did not help are here too.

**Three terms that this page uses:**

- **Gateway rules:** the checks between the agents and vLLM. They refuse work that cannot finish, reserve KV memory, hold requests in a queue, and send each
  agent to the worker that has its prompt in the cache.
- **Full system:** the gateway rules are on, **and** the number of agents for each task follows the load (1 to 5, about 2 on average).
- **Rules off:** the comparison. Each request goes directly to a vLLM worker, in turn, and the number of agents is fixed.

> **Main result, about two times more solved tasks on the same GPU, without agents that repeat the same work:** when 5 agents tried the
> same small task, they solved 16 and 16 tasks. The full system, with about 2 agents for each task, solved 31 and 34. Most of this gain
> comes from the smaller teams, and not from the gateway rules.
>
> **This does not mean that fewer agents are always better:** an extra agent can help when it has different work to do and the GPU has room for it.
> The [V2 runs](#session-2-v2-32-larger-tasks-and-divided-work) test this with larger tasks. The first result is good, but the noise is large.

[![Run 3 and run 5 side by side: agents, gateway, KV memory and solved tasks](replay/runs-3-and-5.gif)](replay/runs-3-and-5.mp4)

**What the video shows:** two recorded runs, one after the other on the same GPU, played side by side ([video, 32 s](replay/runs-3-and-5.mp4)).
In both runs, nine teams of agents work through the same task list at the same time. Each column of dots is one team, and each dot is one agent.

| | Left: run 3, rules off | Right: run 5, full system |
|---|---|---|
| **Agents for each task** | Always 5. All 5 try the **same** task alone, and the first one to finish stops the others | 1 to 5, about 2 on average. It starts fewer agents when the GPU is busy |
| **Gateway rules** | Off. Each request goes directly to a worker, in turn | On. The gateway checks each request, reserves KV memory, holds it in a queue if there is no room, and sends the agent to the worker that has its prompt in the cache |
| **Result** | 16 tasks solved, 34 requests stopped partway by vLLM | 31 tasks solved, 0 requests stopped. The gateway refused 51 background requests |

Final project for *Inference Engineering and System Design* (Maven). Track B: a tool-using agent.

## Contents

1. [About the project](#1-about-the-project)
2. [What I did](#2-what-i-did)
3. [What I built](#3-what-i-built)
4. [The experiments](#4-the-experiments)
5. [What I found](#5-what-i-found)
6. [What I learned](#6-what-i-learned)
7. [Limits and next steps](#7-limits-and-next-steps)

Reference: [Try it on a laptop](#try-it-on-a-laptop-no-gpu) · [Run it on a GPU](#run-it-on-a-gpu) ·
[Repository layout](#repository-layout) · [Course questions](DESIGN.md#part-8-the-course-questions-with-scrapes)

## 1. About the project

A coding agent does not send one question. It sends many model calls for one task, and each call contains the conversation
so far. When many agents work at the same time, their prompts fill the KV memory of a small GPU. Then vLLM stops some
requests and computes their prompts again later, so the GPU does the same work twice.

The project asks: **how can many coding agents share one small GPU, so that it solves more tasks?**

## 2. What I did

1. **Calculated the memory first:** weights, KV bytes for each token, and how many agents fit ([DESIGN.md](DESIGN.md)).
2. **Built the gateway:** admission, a queue for each worker, KV reservations and prefix-first routing. Most parts can be turned off, so I
   can measure them alone.
3. **Built real traffic:** agents that fix bugs, add features and answer questions. Hidden tests grade each task.
4. **Ran two GPU sessions:** 15 runs on 2026-12-28, then 13 runs and the separate tests on 2026-12-29.
5. **Wrote the rule for the second experiment before its runs** ([plan](docs/SESSION2_PLAN.md)), and reported what failed.

## 3. What I built

![SwarmServe architecture: agents, gateway, two vLLM workers, KV pools, one GPU and monitoring](docs/images/architecture.png)

### Techniques, layer by layer

The layers are the same as in the picture. "Measured" is what the GPU runs showed, also when a technique did not help.

| Layer | Technique | Why | Measured |
|---|---|---|---|
| **1. App** | [Team size that follows the load](app/workload.py) | Too many agents repeat the same work and fill the GPU | **Largest gain:** 31 tasks solved, against 16 with teams of 5 and the same gateway (runs 5 and 11) |
| | [Divided work and an adaptive scheduler (V2)](app/collaborate.py) | Agents do different parts, and a new agent starts only when the GPU has room | 20% fewer tokens, and 4 and 8 tasks solved, against 0 and 4. Much noise |
| **2. Gateway** | [Guardrails](app/guardrails.py) | A bad request must not use GPU time | Correct in the rule tests. No agent sent a bad request in the runs |
| | [Admission control](control/gateway/admission.py) | Refuse early what cannot finish in time, and stop background work first | Live users came first, but background users starved. Locust test: 65% of the live calls and 0.4% of the background calls got an answer |
| | [KV reservation](control/gateway/reserve.py) | Keep room for the prompt and the expected answer before vLLM gets the request | With the other gateway rules, 34 preemptions became 0 (runs 3 and 11) |
| | [Prefix-aware routing, then power of two choices](control/router/router.py) | An agent goes back to the worker that has its prompt in the cache, unless that worker is too busy | Cache share 68% to 86%. No clear gain in solved tasks (runs 7 and 5) |
| | [Priority and deadline queue](control/gateway/workerqueue.py) | Live work and urgent steps go first | Correct order in 5 of 5 tries. No clear gain in solved tasks (runs 10 and 5) |
| | [Slow start after a restart](control/gateway/admission.py) | Protect a new worker from a sudden load | **It made the wait longer,** so it is off |
| **3. Engine** (vLLM) | Continuous batching | New requests join the running batch at each step | Always on, so not measured alone |
| | Chunked prefill | A long prompt is cut into parts, so it does not block the other answers | Always on. With 8 long users, the p99 pause in live answers went from 0.09 to 0.44 s, and they did not stop |
| **4. KV memory** (vLLM) | Prefix caching | Do not compute the same prompt text again | Computed prompt tokens: 1.54 million without it, 0.24 million with it (runs 8 and 5) |
| | Paged KV blocks | A request uses only the memory that it needs | Up to 10 requests ran on one worker. Fixed slots of 8,192 tokens would allow 3 |
| **5. GPU** | Memory split for two workers | Two caches, so routing and the failure of one worker can be tested | Not faster than one worker (runs 22 and 23) |
| | [HAMi limits](cluster/hami/), tested alone | Limit the memory and compute of each worker | The memory limit works. The compute limit did not protect a quiet user |
| **6. Monitoring** | [Prometheus, six Grafana dashboards, four alerts](cluster/monitoring/) | See where requests wait, and why | All four alerts fired in the second session |

The agent loop is in [`app/harness/agent.py`](app/harness/agent.py), with six tools and hidden tests. The teams use the agent library [tinyharness](https://github.com/anujdutt9/tinyharness).

vLLM still owns batching, KV blocks and preemption. The gateway only decides what enters, where and when.

**The setup:** one RTX A6000 on Lambda ($1.09 an hour), two vLLM 0.36.0 workers on this GPU, and Qwen3-4B-Instruct-2507. Most runs use
40% of the KV memory, so that memory is scarce.

## 4. The experiments

The wait is the p95 time to the first token for live users.

### Session 1: teams that race on the same task

| Run | Setup | Solved / tried | Wait | Preemptions |
|---|---|---|---|---|
| 1 | One team only | 2 / 7 | 1.07 s | 0 |
| 2 | 5 agents, rules off, one large worker | 18 / 40 | 11.64 s | 51 |
| 3, 4 | 5 agents, rules off | **16 / 39, 16 / 37** | 14.44, 18.01 s | 34, 30 |
| 5, 6 | **Full system:** rules on, adaptive team size | **31 / 63, 34 / 69** | 4.13, 2.54 s | 0, 0 |
| 7 | Full system, round robin routing | 31 / 66 | 4.30 s | 0 |
| 8 | Full system, no prefix cache | 24 / 60 | 3.64 s | 0 |
| 9 | Full system, reserve the maximum answer | 27 / 63 | 5.77 s | 0 |
| 10 | Full system, first come first served | 29 / 63 | 3.65 s | 0 |
| 11 | 5 agents, rules on | 16 / 49 | 17.07 s | 0 |
| 12 | 5 agents, rules off, 15% of the KV memory | 10 / 30 | 44.08 s | 37 |
| 13 | 2 agents, rules off | 28 / 56 | 3.24 s | 8 |
| 14 | 2 agents, rules on | 30 / 68 | 4.20 s | 0 |
| 15 | 1 agent, rules off | 28 / 65 | 0.92 s | 0 |

### Session 2: the same tasks again

There are no runs 16 to 20.

| Run | Setup | Solved / tried | Wait | Preemptions |
|---|---|---|---|---|
| 21 | 5 agents, rules off, full KV memory | 22 / 43 | 3.43 s | 5 |
| 22 | 5 agents, rules on, full KV memory | 25 / 54 | 4.32 s | 0 |
| 23 | Run 22 with one worker | 31 / 59 | 5.85 s | 0 |
| 24, 25 | **1 agent, rules on** | **28 / 61, 34 / 62** | **0.88, 0.74 s** | 0, 0 |

### Session 2: V2, 32 larger tasks and divided work

| Run | Setup | Solved of 32 | Tokens | Wait |
|---|---|---|---|---|
| S1 | One agent, rules off | 5 | 2.95 M | 3.86 s |
| S2, S7 | One agent, rules on | 0, 4 | 2.66, 2.77 M | 3.28, 3.42 s |
| S3 | Five agents on the same work, rules on | 2 | 4.52 M | 45.46 s |
| S4 | Divided work, rules off | 6 | 3.19 M | 2.61 s |
| S5 | Divided work, rules on | 4 | 3.34 M | 1.79 s |
| S6, S8 | **Divided work, rules on, adaptive scheduler** | **4, 8** | **2.08, 2.28 M** | 1.61, 1.77 s |

All tables, methods and mistakes: [session 1](report/RESULTS.md), [session 2](report/RESULTS2.md).

## 5. What I found

**1. Without repeated work, the GPU solved about two times more tasks:** With 5 agents on the same small task, most of the work was repeated, and the agents filled the GPU.
Runs 13 to 15, with one or two agents, solved 28 to 30 tasks with or without the rules. So small teams explain most of the gain.

![Solved tasks and wait for each run of session 1](plots/summary.png)

**2. The gateway rules protected the memory, but did not clearly solve more tasks:** With the rules off, up to 27 and 28 requests waited inside vLLM (runs 3 and 4).
With the rules on, almost all of them waited in the gateway (at most 4 inside vLLM in any run), and no run had a preemption. Run 3 and run 11 both solved 16 tasks.

![Requests that wait inside vLLM and in the gateway](plots/queue_depth.png)

**3. The prefix cache removed most of the prompt work:** Without it, vLLM computed 1.54 million prompt tokens. With it, the number was 0.24 and
0.27 million. Prefix-first routing raised the cache share from 68% (round robin) to 86% and 87%.

![KV use and computed prompt tokens, with and without the prefix cache](plots/prefix_kv.png)

**4. Divided work with the adaptive scheduler passed its rule, with much noise:** S6 and S8 solved 4 and 8 tasks, against 0 and 4 for one agent with the same rules, and
used 20% fewer tokens. The same setup differed by 4 tasks between two runs. Against one agent without the rules (5 tasks), the gain is not proven.

![Solved tasks and tokens of the eight V2 runs](plots/v2.png)

**5. Live users came first, and background users starved:** With 40 Locust users, 423 of 655 live calls got an answer (65%), but only 14 of 3,339 background calls (0.4%).
Locust showed 0 failures, because it did not count a refusal as a failure.

**6. Three things did not help:** A slow start after a worker returned made the wait longer (9.5 and 10.3 s, against 4.8 and 6.5 s). The 50/50 compute limit of HAMi
did not protect a quiet user. A second worker on the same GPU was not faster than one.

The Grafana and Locust screenshots of the runs: [plots/dashboards/](plots/dashboards/README.md).

## 6. What I learned

| Rule | Evidence |
|---|---|
| Start one agent for each task, and add an agent only when it has different work and the GPU has room | Runs 3, 4, 11 against 13 to 15, 24, 25 |
| Reserve KV memory before a request goes to vLLM | Up to 51 preemptions with the rules off, 0 with the rules on |
| Send the agent to its cache, and do not move the cache | Cache share 68% to 86%. Only 8 of 632 steps changed worker in run 5 |
| Give background work a small fixed share | 14 of 3,339 background calls answered |
| Count refusals, and not only failures | 87% of the Locust calls were refused, and the page showed 0% failures |
| Measure a protection before you keep it | The slow start made the wait longer |

## 7. Limits and next steps

- **Few repeats:** The main setups ran twice, and most others ran once. I do not claim statistical significance.
- **A small model:** Qwen3-4B solves few of the larger tasks. A larger model could change each comparison.
- **One GPU:** No KV moved between workers, and routing over many GPUs is not tested.
- **Overflow is only a recorded decision:** Nothing was sent to another model.
- **HAMi was tested alone:** the agents and the gateway were not part of that test.
- **Next:** more seeds for V2, a small fixed share for background work, and a shared prefix index for more than one gateway.

## Reference

### Try it on a laptop (no GPU)

You need Python 3.11 or later. Stub engines take the place of vLLM. **They show that the code works, and nothing about speed.**

| Step | Command |
|---|---|
| 1. Install | `make setup && source .venv/bin/activate` |
| 2. Send requests through the gateway to two stub engines | `make smoke-stub` |
| 3. Run the tests (about 3 minutes) | `make test` |
| 4. See the recorded GPU runs side by side | Open [`replay/index.html`](replay/index.html) from your clone in a browser |
| 5. Draw the queue and KV plots again | `python3 plots/make_plots.py` (needs `matplotlib`) |

To watch one team of agents in the browser, use two terminals:

```bash
source .venv/bin/activate && python -m benchmarks.serve --stub
```

```bash
source .venv/bin/activate && pip install -r ui/requirements.txt && streamlit run ui/app.py
```

### Run it on a GPU

[docs/RUNBOOK.md](docs/RUNBOOK.md) has each step, from the rental to the termination of the machine. The steps are for Lambda and one RTX A6000.
Copy `.env.example` to `.env` and set the address and the SSH key path. On the machine, this command runs the main experiments of session 2:

```bash
bash cluster/scripts/box.sh a
```

### Repository layout

```
app/           the agents, their tasks and hidden tests, guardrails, Locust users
control/       the gateway: admission, queue, KV reservation, routing, metrics
cluster/       how the two vLLM workers start, monitoring, HAMi, setup scripts
benchmarks/    one program for each experiment, and the report builder
experiments/   the settings of every run
metrics/gpu/   the last gateway metrics of each of the 28 runs
notebook/      part5_queue.ipynb: the queue questions, from the saved metrics
plots/         queue depth, KV, result charts and the dashboard screenshots
replay/        the side-by-side replay of recorded runs, and the video
report/        results of both sessions, with the tables
docs/          the GPU runbook and the plan of session 2
ui/            a page to watch one team of agents
tests/         the tests, which need no GPU
DESIGN.md      the memory math, the decisions, and the answers to the course questions
```

### Notes

- **Raw run data** (`results/`) is too large for Git. The summaries, the last metrics of each run and the plot data are here. The notebook has its output saved, but you
  need `results/` to run it again.
- **Course code:** parts of `control/` and `cluster/` started from the course labs. [cluster/README.md](cluster/README.md) lists the files that my runs did not use.
- **Other people's code:** the agents also work on copies of two open-source libraries, `mistune` and `sqlparse` (BSD-3-Clause). Their licenses are in `app/repos/`.
