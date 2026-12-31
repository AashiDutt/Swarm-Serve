# SwarmServe

A control plane that lets many coding agents share **one small GPU**. It decides which agent work
runs, where it runs and when, and it refuses work that the GPU cannot do in time.

Final project for *Inference Engineering and System Design*. Track B: a tool-using agent.

![Solved tasks and tokens of the eight V2 runs](report/images/v2.png)

## Results

Measured on one RTX A6000 (Lambda, $1.09 an hour) with two vLLM 0.36.0 workers and
Qwen3-4B-Instruct-2507, on 2026-12-28 and 2026-12-29.

| Question | Answer |
|---|---|
| Does the full system beat a plain proxy on a full GPU? | Yes: 31 and 34 solved tasks, against 16 and 16. **Small teams give most of that gain**, and not the gateway rules. |
| What do the gateway rules do? | They stop preemption and raise the cache hit rate (64% to 87%). They did not clearly solve more tasks. |
| Is divided work with the adaptive scheduler better than one agent (V2)? | It solved 4 and 8 of 32, against 0 and 4, with 20% fewer tokens. The noise is large. Against one agent without the rules (5 of 32), the gain is small. |
| Are five agents on the same work useful? | No. 2 of 32 solved, with 66% more tokens than one agent. |
| What did not help? | The slow start after a restart, the 50/50 compute limit of HAMi, and a second worker on the same GPU. |
| What is still wrong? | Background work can starve while live users are over their latency target. |

All numbers, limits and mistakes: [first session](report/RESULTS.md), [second session](report/RESULTS2.md).

## How it works

```
 coding agents ──► gateway :8080 ──► queue for each worker ──► vLLM A :8000 ┐
 task manager      guardrails        deadline, priority,       vLLM B :8001 ┴► one GPU
 task graph        admit             aging, KV and prefill
 adaptive          place             reservations
 scheduler            │
                      └► 503 / 529 only: overflow decision (recorded, nothing is sent)

 metrics from every layer ──► Prometheus ──► Grafana (6 dashboards), 4 alerts
 HAMi (k3s) limits the memory of each worker. It was tested alone, without the agents.
```

| Part of the project | Code | Proof |
|---|---|---|
| 1. Capacity on paper | `control/capacity.py` | [DESIGN.md](DESIGN.md), [RESULTS.md](report/RESULTS.md) section 8 |
| 2. Overflow | `control/router/overflow.py` | A1: decisions recorded up to the limit, nothing sent |
| 3. Guardrails and admission | `app/guardrails.py`, `control/gateway/admission.py` | A1: every rule triggered on the GPU |
| 4. Placement | `control/router/` | Runs 5 to 7, A1 (slow worker) |
| 5. Queue | `control/gateway/workerqueue.py`, `reserve.py` | [part5_queue.ipynb](notebook/part5_queue.ipynb), A5 |
| 6. Warm-up and failure | `control/router/warmup.py`, `benchmarks/followup.py` | A5 (ten restarts), A7 |
| 7. Wiring | `control/gateway/serve.py`, `benchmarks/smoke.py` | 11 of 11 smoke checks on the GPU |
| 8. Proof | `benchmarks/`, `cluster/monitoring/` | [The course questions](DESIGN.md#part-8-the-course-questions-with-scrapes), dashboards, alerts, Locust, 28 runs |
| V2: divided work | `app/collaborate.py`, `app/tasks/larger/` | [RESULTS2.md](report/RESULTS2.md) section 2 |

## Try it on a laptop

No GPU is necessary. Stub engines take the place of vLLM. **They show that the code works, and nothing about speed.**

```bash
make setup
```

```bash
make smoke-stub
```

```bash
make test
```

To watch one swarm in the browser, use two terminals:

```bash
PYTHONPATH=. .venv/bin/python -m benchmarks.serve --stub
```

```bash
.venv/bin/pip install -r ui/requirements.txt && .venv/bin/streamlit run ui/app.py
```

## Run it on a GPU

[RUNBOOK.md](RUNBOOK.md) has each step. On the box, `bash cluster/scripts/box.sh a` runs the main experiments.

## Files

| File | Content |
|---|---|
| [report/](report/) | Results of both sessions, with the raw tables |
| [DESIGN.md](DESIGN.md) | Capacity, decisions, and the answers to the course questions |
| [plots/](plots/) | Queue depth, KV with and without the prefix cache, result charts, and [30 dashboard screenshots](plots/dashboards/README.md). `python3 plots/make_plots.py` draws the first two |
| [NEXT.md](NEXT.md) | The final plan, the architecture and what is left |
| [RUNBOOK.md](RUNBOOK.md) | The steps of a GPU session |
| [CONCEPTS.md](CONCEPTS.md), [STACK.md](STACK.md) | Background |

The raw files of each run (`results/`) are not in git.
