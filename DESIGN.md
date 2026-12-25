# DESIGN.md

Written layer by layer. A section appears here once its layer is built.
Every number is labelled **predicted** (paper) or **measured** (a scrape from
our GPU). Nothing is measured yet.

## Part 0. The application

Track B, a tool-using agent. A small swarm of agents fixes bugs, adds
features and answers questions in two toy Python repositories
(`app/repos/`, 60 tasks in `app/tasks/`).

| tokens | shared or unique |
|---|---|
| system prompt and tool schema | shared by every agent |
| task description | shared by the agents on one task |
| tool results and conversation | unique, and longer at every step |

Interactive traffic is a user's task. Batch traffic is background tasks, sent
as a separate tenant.

## Part 1. Capacity on paper

Reproduce with `python -m control.capacity`.

    kv_bytes_per_token = 2 (K and V) x 36 layers x 8 KV heads x 128 dim x 2 bytes
                       = 147,456 bytes = 144 KiB

    KV pool per worker = 48.0 GiB x 0.425 - 7.5 weights - 1.55 overhead
                       = 11.4 GiB = 82,662 tokens              (predicted)

The layer, head and dtype figures come from the model's `config.json`, and
the weight size from its safetensors index. The 1.55 GiB overhead is an
estimate.

Two vLLM workers share one RTX A6000. Sequences that fit (predicted):

| KV pool | per worker at `max_len` 8,192 | per worker at 4,500 | same, 1,500-token prefix shared | both workers |
|---|---|---|---|---|
| 100% (normal) | 10 | 18 | 27 | 36, or 54 with sharing |
| **40% (constrained)** | 4 | 7 | 10 | **14, or 20 with sharing** |
| 15% (severe) | 1 | 2 | 3 | 4, or 6 with sharing |

The main experiment uses the 40% pool with 5, 15 and 25 agents: one load that
fits, one that fits only with prefix sharing, and one that never fits.

**Assumed, not known:** the 4,500 and 1,500 token figures. Real agent traces
must replace them before the main experiment.

**What the second worker costs:** a second copy of the weights and overhead.
One worker would hold 231,174 tokens, and two hold 165,324 together, 29% less.
We pay that for a real routing choice and a spare worker.

**If we switched model:** Qwen2.5-3B-Instruct has 2 KV heads instead of 8, so
it costs 36 KiB per token, a quarter as much. We pay four times more for a
model we expect to call tools more reliably. The model pilot tests that.

### Which limiter comes first?

**Prediction: KV.** KV and seats run out together when the average sequence
holds `pool / seats` tokens. With 32 seats per worker that is 2,583 tokens at
the full pool and 1,033 at the 40% pool, well under our assumed 4,500.

The full pool with prefix sharing is the closest call: 27 sequences against 32
seats. Shorter agents or a longer shared prefix would make seats run out first
there.

Seats stay at 32 in every profile. They used to shrink with the pool, which
changed two things at once.

## Rules set before the run

- **Overloaded means both**, with controls off, over a steady 5 minutes: live-user p95 `orch_ttft_seconds` is at least 2x its 5-agent value, **and** vLLM reports waiting requests in at least half the scrapes. If 25 agents fail this, add 2 swarms at a time up to 45, and report the count used.
- **`p99_spread` target:** live-user p99 at 5 agents, times the slowdown measured on our own curve at 80% load. Frozen before the 25-agent runs. Cv² explains the number, and the baseline anchors it.
- **Noise:** show all three repeats and their range, never the mean alone. If two settings' ranges overlap, we say no difference was shown. Three repeats is a small sample, and we say that too.

## Scope

- **Optimizer: cut.** The final doesn't ask for it, and GPU hours go to required proof. The project is no longer "a recurrently self-improving agent harness". It is **a control plane that lets many coding-agent swarms share one small GPU**. Adaptive swarm size stays, because that reacts to load and doesn't tune itself.
- **Retry storms: not handled.** Clients back off, but the gateway doesn't remove duplicate requests.
- **Gray failure: not handled.** We detect dead or silent workers, not slow ones.
- **Two workers, one GPU.** We read "at least two workers" as two separate
  vLLM processes, each with its own KV pool, queue and `/metrics`.
