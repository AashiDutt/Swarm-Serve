# DESIGN.md

Written layer by layer. A section appears here once its layer is built.
Every number is labelled **predicted** (paper) or **measured** (a scrape from
our GPU). The measured results are in `report/RESULTS.md` (15 runs) and
`report/RESULTS2.md` (second session, with V2 and HAMi).

**The course questions of Part 8 are answered in [Part 8](#part-8-the-course-questions-with-scrapes).**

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

> **Correction, 2026-12-28.** The numbers in this part are the prediction from
> before the runs, and they stay as they were. They used 48.0 GiB, but the
> rented card reported 46,068 MiB (45.0 GiB). `python -m control.capacity` now
> uses that value, and gives:
>
> | KV pool | tokens | at `max_len` 8,192 | at 4,500 | same, prefix shared | both workers |
> |---|---|---|---|---|---|
> | 100% | 73,378 | 8 | 16 | 23 | 32, or 46 with sharing |
> | 40% | 29,351 | 3 | 6 | 9 | 12, or 18 with sharing |
> | 15% | 11,006 | 1 | 2 | 3 | 4, or 6 with sharing |
>
> One worker would hold 212,606 tokens, and two hold 146,756 together, 31%
> less. KV is still the predicted first limiter. The logs of the runs show a
> full pool of 79,680 tokens per worker. See `report/RESULTS.md` section 8.

### Original prediction: old memory value, do not use

Every token count from here to "Which limiter comes first?", and the counts in
that section, use 48.0 GiB. Use the corrected table above for the real card.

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
(On the real card: 212,606 and 146,756, 31% less.)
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

## Part 2. What is built, and what it cost on a laptop

Steps 2 to 7 of the build order are done. Everything below ran against two
`cluster/scripts/fake_vllm.py` stubs, with no card in the machine.

**The gate: 25 agents, five swarms, open arrivals.** 75 turns, 75 served, 0
refused, 0 failed, every reply judged and usable. Nothing was lost on any
path.

Run twice. The second time through the real command line - two
`fake_vllm.py` processes, `python -m control.gateway.serve`, `python -m
app.loadrunner`, `python -m control.observability.analyse`, and the Part 5
notebook executed end to end - rather than through an in-process harness.
That rehearsal found four things the in-process version did not:

1. **56% of engine calls were wasted.** The router picked prefill and decode
   independently from the same pool, so about half of all requests warmed one
   worker and generated on the other: the warm thrown away, the prompt
   prefilled twice. 210 engine generations for 135 requests. Two co-located
   workers are not a disaggregated pair, and `Router.colocated()` now says
   so. After the fix: 135 for 135.
2. **82% of requests went to one of the two engines,** every tenant pinned to
   it. `_sticky` returned the first qualifying worker in pool order, which is
   a list index and not a decision, and each win recorded the prefix again so
   the pin was permanent. This is the 88% sticky rate the class 6 run saw.
   It now picks the least loaded holder. After the fix: 86 / 49.
3. **`orch_ttft_cv2` read 3.45 across a session** whose phases were each
   between 0.3 and 1.9. A lifetime sample list measures the difference
   between phases, not the burstiness inside one. It is now a sliding window
   of 512, and the per-run figure from `analyse` is the authoritative one.
4. **The notebook could not import the project,** and its queue section read
   every gauge as zero because a gauge scraped after a phase has ended is
   zero. It now prints the counters that survive the phase.

**Load is still not even: 86 / 49 after the fix.** With five tenants and
prefix affinity, the split follows wherever each tenant's first request
landed, and three of five landed on the same worker. Engine-0's queue made
requests wait 27.5 ms on average while engine-1's queue never waited at all.
Whether the escape valve opens under real load is a GPU question.

**Then: were the requests ever different from each other?** They were not.
Every turn of every run so far sent 277 prompt tokens and reserved 64, so
the workload Cv2 was exactly 0.000000. The capacity predictions above are
about 4,500-token agents; the runs testing them sent 341 tokens in total,
against an 82,662-token pool. Three things could not have been measured:
the queueing result needs the variance to come from the work, KV never came
near binding, and a long request cannot take a seat hostage if every request
is the same size.

The load runner now draws from a weighted mix - `quick` 1,200 + 128 at 55%,
`standard` 4,500 + 512 at 35%, `deep` 7,000 + 1,024 at 10%, all carrying the
1,500-token shared prefix - with `--mix uniform` kept so a run can be
compared against one where only the scheduler varies. Four more defects
followed from asking for it:

5. **The 75-of-75 pass was an artefact of the toy size.** Against the real
   mix the same arrivals were refused 59 times out of 75 as
   `rate_limit_error`. The default per-tenant budget was 20,000 tokens a
   minute; one swarm is five agents, and at the mix's mean of about 5,000
   tokens a turn the fifth agent of the first round is already over. The
   constant immediately above it in the source warns about exactly this bug
   one level down. The default is 100,000 now, settable per run with
   ORCH_TENANT_TOKENS_PER_MIN, and `analyse` says plainly when the bucket
   refused more than the fleet served, because such a run measures the
   bucket and not the GPU.
6. **`max_tokens` was a hint after all.** `app/guardrails.py` silently
   clamped any reservation over 512 down to 512: no refusal, no warning,
   nothing in the record. The caller got a truncated answer and could not
   tell, `parse_ok` would fail on a diff cut in half and blame the model, and
   admission planned with a number nobody had asked for. It refuses now.
7. **`MAX_MODEL_LEN` was defined and used nowhere.** A request too long for
   the context window travelled through guard, admit, place and queue and
   came back as the engine's own 400. The gateway refuses it at the door as
   `over_model_len`, counting prompt plus reservation, because the
   reservation is one the engine must honour.
8. **Refusals did not say which refusal they were.** The body carried only
   the OpenAI-shaped category, so `over_model_len`, `bad_max_tokens` and
   `empty_prompt` all read as one `invalid_request_error`. It carries `code`
   now.

**What the mix changed, at identical arrivals.** Workload Cv2 0.000 to 0.222.
TTFT p50 0.086s to 0.105s, p99 0.250s to 0.223s - the percentiles moved less
than the p50 did, which against a stub is what should be expected, because a
stub's service time barely depends on the token count. On a GPU it will.
`deep` was refused 5 times out of 5: with a 1,500-token shared prefix and an
8,192-token window, a 7,000-token file does not fit, and no amount of
capacity changes that.

**The measured workload Cv2 is 0.22, and it cannot be pushed far past that.**
With a 1,500-token floor and an 8,192-token window the achievable ratio
between the largest and smallest request is about 4.8, and a two-point
distribution at those extremes tops out near 0.75 whatever the weights. So
burstiness in this system cannot come from request size. It has to come from
arrivals and from queueing, and a measured TTFT Cv2 above 1 on the GPU would
be evidence of head-of-line blocking rather than of a heavy-tailed workload.

**A procedure bug, not a product one.** The first mixed run put three phases
through one gateway process. Token buckets are per minute and per tenant, so
the later phases spent the earlier ones' budget and read as refusals the load
had not caused. Each phase gets a fresh gateway now.

**Then: could the comparison arm be run at all?** It could not. `should_shed`,
the deadline check and the seat queue had no switch, so every arm was a
controls-on arm, and a result with nothing to compare it against says nothing
about whether the plane helps. `ORCH_CONTROLS` now selects three arms - `off`
(never refuse, never queue, round robin: a plain reverse proxy), `admit`
(admission and the seat queue, still round robin) and `on` (everything,
including prefix-aware placement). Three rather than two, because with
admission and placement both on and both off a win could come from either and
the artefact would not say which. The arm is written onto every join-log row.
`over_model_len` is still refused at `off`, because the engine refuses it too
and letting it through would measure the engine's error path.

Verified against the stubs: `off` and `admit` split 35/35 by round robin, `on`
splits 49/21 by prefix.

**Read nothing into the stub arms' latencies.** `on` measured a WORSE p99
than `off` there - 0.405s against 0.347s - and that is an artefact, not a
finding. The stub simulates prefill arithmetically and caches nothing, so
prefix affinity buys it no compute while still concentrating load on one
worker. On a real engine the reuse is real. Whether it pays for the imbalance
is the GPU question, and the stub cannot answer it in either direction.

**`docs/RUNBOOK.md`** holds the command sequence, laptop and box, phase by phase.
The one step that had no command - turning the engine's measured KV pool into
the profile pins - is now `cluster/scripts/calibrate_pins.py`. It reads
`num_gpu_blocks` and `block_size` from each worker's own
`vllm:cache_config_info`, takes the smaller of the two pools because the
second process on a shared card may be left with less, and writes the derived
numbers into `profiles.toml` by line so the file keeps its comments. It
touches `pins.toml` never, and prints what a human must still supply.

**Three of the ship scripts pointed at the wrong directory.** All inherited
from the class 6 lab, where `cluster/` was the whole project rather than one
directory of it. `sync_to_lambda.sh` copied `cluster/` alone, so `control/`,
`app/`, `tests/` and `notebook/` would not have reached the box at all and
`python -m control.gateway.serve` would have failed there with a
`ModuleNotFoundError`. `ssh.sh` landed in `~/class6`. `lambda_setup.sh` built
its virtual environment in `cluster/` and looked for `requirements.txt`
there, which does not exist, so it would have stopped at "Could not open
requirements file". Each one would have failed on the meter rather than on
the laptop. All three now resolve the repository root, and `docs/RUNBOOK.md`
marks every step `[laptop]`, `[box]` or `[your hands]`.

424 tests pass.

**Measured spans, two swarms against stubs:**

| span | mean | shape |
|---|---|---|
| admit | 0.55 ms | 34 of 40 under 0.5 ms |
| queue | 22.05 ms | dominates under load |
| engine | 3.54 ms | the stub, not a model |

The admit tail is real and belongs to a real request: once per scrape
interval per worker, the first request through pays a synchronous `/metrics`
round trip inside its own admit span. The split is what makes that visible.
vLLM's own TTFT histogram starts after all three spans and can see none of
it.

**Cv² against the stub came out at 0.3 to 1.3,** so the Kingman multiplier
read *better* than Poisson. That is the stub, not a finding: its service
time is nearly constant, and constant service is the one case where
queueing theory is kind. A real model with variable output lengths is the
only thing that can produce the burstiness the project is about. **No claim
about Cv² is made until the GPU run.**

**What the dry run cannot show:**

- Nothing about answer quality. The stub returns a fixed patch.
- Nothing about contention. Two stubs are two processes; two vLLM workers
  share SMs on one card, and nothing here separates them.
- Nothing about KV pressure. The stub models the pool arithmetically and
  never actually runs out.

**Faults found by reading everything once more before the rental
(2026-12-28).** All of these passed the test suite.

- The second worker was pinned to GPU 1. A 1x A6000 box has only GPU 0.
- The budget guard sent form data to an API that takes JSON, and discarded
  the error. The cap would have fired and stopped nothing.
- Every prompt was the same filler at a different length, so the engine could
  cache nearly all of each request and KV would not have come under pressure.
  Each prompt now starts with a unique line. Earlier stub numbers in this file
  predate that.
- The gateway loaded its tokenizer inside the first request, before the timer
  started. Against stubs that gave a client p99 near 3 s; loading at startup
  gives 0.04 s. None of our own spans showed it.
- All agents sent at the same instant. Each now has its own seeded phase.
- 0.5 turns a second per agent asks 25 agents for about 45,000 prompt tokens a
  second, which is more than one A6000 can prefill. The default is now 0.1.
  `box.sh trial` checks the rate before the full run.
- Python 3.11 or later is needed, so the image must be Lambda Stack 24.04.

## Part 3. Revision after two reviews (2026-12-28)

Two outside reviews of the plan came before any GPU was rented. This is what
changed, and what did not.

**Admission reserves before it sends.** One request takes two leases together
or none: KV tokens on its worker, and prefill work on the GPU. The second is
shared by both workers, because the chip is one. No capacity means wait, not
refuse. Every ending gives the leases back in one place.

**The reservation is what the answer should take.** It is the rolling p95 per
agent role and kind of task, plus a fifth. The tenant quota still charges the
maximum, because a quota is a price and a reservation is a prediction.

**Prefixes are tracked as the engine tracks them:** a chain of token blocks of
the rendered prompt. The old key was a hash of all messages but the last, and
it changed on every turn, so an agent never matched its own last turn. Each
answer reports `cached_tokens`; fewer than expected is a ghost, and the record
is corrected. A new engine process clears its worker's records.

**Agents are real, and their work is graded.** They use six tools through the
gateway. A task counts only if its hidden test passes, the repository's own
suite still passes from a clean copy, and both are inside the SLO. The clock
starts when a swarm takes the task. Refused, expired and unfinished tasks are
failures. Model-written code runs without credentials, with limits and with no
network; each run records which network block was in force.

**The turn loop is ours, and the team is the agent library's.** Its default prompt is
2,515 tokens, 30% of the window, and it contains the working directory, so two
agents would share no prefix. `SwarmController` still runs the team.

**A swarm is a race.** Several agents try the same task alone and the first to
finish stops the others. Adaptive size is 5, 3, 2 or 1 by the share of KV that
is promised, and 1 when anything waits. More agents may solve more tasks or may
only use more GPU. Run 11 against runs 5 and 6 is there to show which.

**Not adopted:** a physical CUDA out-of-memory. Run 12 shrinks the pool inside
vLLM instead, which causes preemption without a crash. Also out: Kubernetes, a
second GPU or model, KV transfer, a five-point load curve, and the optimizer.

**Corrected.** Kingman gives the wait, so the response time at utilisation ρ is
`1 + ρ/(1-ρ) × (Ca² + Cs²)/2`. The old code multiplied the whole `1/(1-ρ)`, and
gave 16.75x where the course says 14.4x. Both needed Cs² of the service time;
we had used the Cv² of TTFT, which already contains the waiting.

**Faults the rehearsal found.** Every test passed before each of these.

- **All controls on served nothing.** The deadline check assumed the longest
  allowed answer until it had evidence. That was 61 s against a 60 s limit, so
  it refused every request and never got evidence. It now uses the median
  length seen, and refuses on length only once there is evidence.
- Requests without an `id` all got the same one and pushed each other out of
  the queue. An OpenAI `user` field had the same effect.
- An engine that died in the middle of an answer looked like a short answer.
- A body that was not JSON closed the connection without a reply.
- The flag to turn prefix caching off was spelled for another vLLM version.
  Read from the 0.36.0 documentation, not from a run.

**What a stub cannot show:** answer quality, contention between two workers on
one chip, real KV behaviour, and whether vLLM stops work when a client leaves.
Proof V3 tests the last one on the GPU.

**Changed after the first GPU trial (2026-12-28), before any measured run.**
That trial used 25 agents and passed the overload rule on one preemption, with
requests waiting in 22% of scrapes. It also sent a task every 20 s, while the
runs sent one every 45 s, so the runs would have had less load than the trial
that approved it. Both now use 20 s, and one preemption no longer counts as
overload. In the same trial 109 of 545 replies had no valid tool call, 90 of
them in question tasks where agents repeated one reply for ten turns. After
such a turn the engine must now return a tool call.

**Changed after the second trial and part of run 1 (2026-12-28).** 9 of the
first 13 tasks in run 1 expired. The only swarm was busy with one hard task, and
the 20 s spacing filled its line, so 8 of the 9 started with only 20 to 32 s of
their 120 s left. (An earlier version said that these never reached the GPU. That
was wrong: each made 10 to 43 model calls.) Such a
count measures the harness and not the serving system. A swarm now takes its
next task when it is free, and the 120 s start then. The number of tasks tried
therefore differs between runs, so the score is tasks solved and not a share.
This is a closed loop: slow serving also lowers the load that is offered, so a
gain from the controls may look smaller than it is. In the same run an agent that
finished without a change stopped four that were still at work. That no longer
ends a task. The incomplete run 1 is not used.

**Added after runs 1 to 12 (2026-12-28), before runs 13 to 15.** Runs 5 and 6
solved 31 and 34 tasks, runs 3 and 4 solved 16 and 16, and run 11, with every
gateway rule on but teams of five, solved 16. So the gain needs small teams, and
nothing yet shows that it also needs the gateway. The mean team in runs 5 and 6
was 1.6 and 1.8 agents. Runs 13 (teams of 2, controls off), 14 (teams of 2,
controls on) and 15 (one agent, controls off) use the same tasks, seed, load and
frozen target. Runs 13 and 14 differ in the gateway only. If run 13 does as well
as run 14 and runs 5 and 6, small teams explain the gain, and the report must
say so. These runs were chosen after seeing results, and each runs once.

**What the runs showed.** See `report/RESULTS.md`. In short: the full system
solved 31 and 34 tasks against 16 and 16. Small teams explain most of that gain.
At the same team size, the gateway rules stopped preemption and raised the cache
hit rate, and did not clearly solve more tasks (28 off, 30 on, one run each).

## Part 4. After the second GPU session (2026-12-29)

The numbers are in `report/RESULTS2.md`. These are the decisions that follow.

| Decision | Reason |
|---|---|
| **Slow start: off by default.** `ORCH_SLOW_START=on` starts it. | After a worker returned, the p95 TTFT was 9.5 and 10.3 s with it, and 4.8 and 6.5 s without it. A new process is only 0.03 s slower for its first answer. |
| **Priority queue: keep.** | A live request passed a background one, and a short step with less time passed a long prompt, in 5 of 5 tries each. |
| **HAMi: not in the default setup.** | Its memory limit works, but vLLM already limits its own memory. The 50/50 compute limit did not protect a quiet user. The agents did not run on it. |
| **Two workers: keep, because the project asks for them.** | They let us test placement and failure. They were not faster than one worker (run 23, and run 2 before). |
| **V2 (divided work, adaptive scheduler): keep.** | It passed the rule from before the runs. The noise is large, and more seeds are the next step. |

**Still open: background work can starve.** The latency rule has no lower limit for it. In V2 no background task was solved
with controls on, and Locust got 14 of 3,339 background calls answered. A small fixed share is the next change. We did not
add it now, because no GPU run would have tested it.

**A mistake in our trial.** The V2 trial ran one agent for each swarm and the old tasks, so it did not find an overload, and
its target of 0.706 s was strict. A trial must use the same tasks and the same number of agents as the runs. The code does this now.
It has local tests only, and the V2 results still have the old target.

## Part 8. The course questions, with scrapes

Every number here is **measured** on the RTX A6000. "First session" is runs 1 to 15, and "second session" is
runs 21 to 25 and V2 (S1 to S8). The last gateway scrape of each run is in `metrics/gpu/`. The full scrapes
(one each 5 seconds) are in `results/`, which git ignores.

"Rules on" is `ORCH_CONTROLS=on`. "Rules off" is a plain proxy with round robin.

### 1. What is the app, and which tokens are shared?

Coding agents that fix bugs, add features and answer questions in small Python repositories (`app/harness/agent.py`).
The app talks only to our gateway on port 8080.

| Shared | Unique |
|---|---|
| Agent rules and six tool schemas, for all agents | Tool results: files, searches, test output |
| Task text, for the agents of one task | The conversation, which grows at each step |

Run 5, from `metrics/gpu/capstone/run-05-overload-controls-a.txt`:

```
orch_prefix_tokens_total{kind="cached"} 1510336
orch_prefix_tokens_total{kind="prompt"} 1750525
```

So 86% of the prompt tokens came from the prefix cache. This count includes an agent's own earlier steps, and not only
the text that agents share. Run 8 had the prefix cache off:

![KV use and computed prompt tokens, with and without the prefix cache](plots/prefix_kv.png)

### 2. What dies at guardrails, admit, place and queue?

| Stage | What stops there | First session | Second session | Code |
|---|---|---|---|---|
| Guardrails | A bad request (`empty_prompt`, `prompt_too_long`, and others), 400 | 0 | 0 | `app/guardrails.py:47` |
| Admit | `over_model_len`, 400 | 95 | 1,229 | `control/gateway/admission.py:246` |
| Admit | `ttft_slo`, 503: background work, while live users wait too long | 762 | 1,755 | `control/gateway/admission.py:284` |
| Admit | `queue_depth`, 503: the gateway or vLLM has too many requests | 156 | 787 | `control/gateway/admission.py:519`, `signals.py:349` |
| Admit | `deadline_unmeetable`, 429 | 0 | 13 | `control/gateway/admission.py:291` |
| Admit | `tenant_tokens`, 429 | 0 | 0 | `control/gateway/admission.py:258` |
| Place | `no_eligible_pod`, 503: no worker can take it | see below | see below | `control/router/router.py:426` |
| Queue | `timeout_queue`, 503: the time ended while it waited | 0 | 1 | `control/gateway/workerqueue.py:260` |

`no_eligible_pod` was counted 141 and 110 times. **This name is not exact:** it also appears when a call to vLLM reaches
its 60 s limit. So we cannot say how many of these died at Place.

Run S3 used the most rules, from `metrics/gpu/v2/run-03-s3-competitive-on.txt`:

```
orch_shed_total{reason="deadline_unmeetable",code="429"} 13
orch_shed_total{reason="no_eligible_pod",code="503"} 10
orch_shed_total{reason="over_model_len",code="400"} 252
orch_shed_total{reason="queue_depth",code="503"} 151
orch_shed_total{reason="timeout_queue",code="503"} 1
orch_shed_total{reason="ttft_slo",code="503"} 839
```

A separate test on the GPU triggered each rule on purpose: `report/session2/rules.json`. In it, 31 of 32 checks passed.
The `over_model_len` check failed because its test prompt was too short. It passed in the repeat, `rules-repeat.json`.

### 3. Where do we prevent work that will time out?

- **Admit:** we estimate the full time of the request. If it is more than the time limit, the answer is
  `deadline_unmeetable` (`admission.py:291`).
- **Queue:** if the time ends while the request waits, the answer is `timeout_queue` (`workerqueue.py:260`).

In both rule tests, vLLM got 0 calls for the refused request.

### 4. Where do we protect KV?

Before we send a request, we reserve KV for its prompt and its expected answer (`control/gateway/reserve.py:129`). If there
is no space, the request waits in our queue. If all workers are above 90% KV use, `kv_pressure` refuses it (`signals.py:347`).

| | Run 3, rules off | Run 11, rules on | Run 5, rules on |
|---|---|---|---|
| Agents for each task | 5 | 5 | adaptive, 1.6 on average |
| Preemptions | 34 | 0 | 0 |
| Highest KV use | 100% | 76% | 78% |
| Solved tasks | 16 | 16 | 31 |

The rules stopped preemption. They did not fix an out-of-memory error, because vLLM limits its own memory. Runs 3 and 11 also
show that the rules alone did not solve more tasks.

### 5. Where do we put interactive traffic first?

- **In our queue:** less time left goes first, and background work gets a penalty of 10 seconds (`signals.py:392`).
  A live request passed a background one in 5 of 5 tries.
- **At admit:** `ttft_slo` refuses background work while the live p95 TTFT is over its target.
- **When one worker is slow:** `p99_spread` refuses background work, and live work goes to the other worker
  (`admission.py:286`). It acted only in the rule test: 15 background calls refused, and 15 of 15 live calls served.
- **In vLLM:** we send a priority, and vLLM runs with `--scheduling-policy priority`.

**Known problem:** background work can starve. No V2 run with the rules on solved a background task.

### 6. Where do we stop one tenant from owning the GPU?

Each tenant has a token limit for each minute (`admission.py:258`, `_over_cap`). The limit was too high to act in the runs.
In the rule test, one tenant got a 429 and another tenant got a 200 (from `results/rules/tenant/gateway-metrics.txt`):

```
orch_shed_total{reason="tenant_tokens",code="429"} 3
```

### 7. Where do we hop, and what is not copied?

Nowhere. Prefill and decode of a request run on the same worker, so no KV must move. The same line is in all 28 runs:

```
orch_kv_transfer_total 0
orch_kv_transfer_tokens 0
```

`control/router/kvbus.py` can write a hop record (source, target, tokens, prefix, backend). It writes **only the record**. It moves
no KV tensor, also with the NCCL and NIXL names. We tested it locally only. In place of a hop, we send an agent to the worker that has its prefix
(`router.py`, `_sticky`): in run 5, only 8 of 632 steps changed worker.

### 8. Where do we evict, and what becomes a ghost?

vLLM evicts its own blocks, and our gateway evicts none (`orch_kv_evict_total 0`). If vLLM drops a prefix and our record still
has it, the record is a ghost, and the router sends work to a cache that is not there. We correct it in two places:

- vLLM reports `cached_tokens` for each answer, and `verify` compares them with our record (`control/router/prefix_index.py:94`).
- When a worker restarts, we delete all its records (`admission.py:536`).

```
orch_prefix_ghost_total 517            # S3, five agents on the same work
orch_prefix_ghost_tokens_total 1515904
orch_prefix_ghost_total 0              # S8, adaptive
```

### 9. Where is the engine scheduler?

```
guardrails -> admit -> place -> our queue  ->  | vLLM: waiting -> running (or preempted) |
```

vLLM owns the batch, the KV blocks and preemption. We decide only which requests enter, where, and when. The two queues at the same moment:

| Scrape | Worker | Waiting in our queue | Waiting in vLLM | Running | KV use |
|---|---|---|---|---|---|
| Run 3, 117 s | engine-0 | no queue | 19 | 9 | 93% |
| Run 3, 117 s | engine-1 | no queue | 8 | 9 | 90% |
| Run 5, 30 s | engine-0 | 2 | 0 | 5 | 78% |
| Run 5, 30 s | engine-1 | 2 | 0 | 8 | 55% |

![Requests that wait in our queue and inside vLLM, for runs 3, 11 and 5](plots/queue_depth.png)

More detail is in `notebook/part5_queue.ipynb`.

### 10. What limited concurrency on this GPU?

**KV memory**, which we set to 40% of the pool for the experiment. In run 3 it was 100% full, with at most 28 of 32 seats in use
on one worker. With the rules on and one agent for each task, KV was not full, and compute was the next limit.

### 11. Four alerts

They are in `cluster/monitoring/alerts.yml`, and all four fired in the second session. Most worker alerts were our own restarts.

| Alert | It fires when | First action |
|---|---|---|
| `LiveTTFTOverTarget` | The live p95 TTFT is over the target for 1 minute | See why requests wait. Run fewer agents |
| `KVFullAndPreempting` | KV use is over 90% and vLLM preempts | Check that the rules are on |
| `WorkerDownOrStale` | A worker is down, or its metrics are older than 15 seconds | Restart this worker |
| `SolvedTasksFall` | Fewer than 35% of tasks are solved in the last 5 minutes | Compare "too late" with "wrong" |

### 12. If we scale, which pool?

**Decode, with its KV.** The cache supplied 86% of the prompt tokens in run 5 and 70% in S8, so little prefill work was left. In S8, about 95% of
the time in vLLM was decode. If most prompts were new, prefill would come first. Our workers do both jobs, so today we would add one full worker on a new
GPU. We did not scale and did not use KEDA.

### 13. What changes at 10 times the traffic?

This is a plan, and not a measured result.

1. Start one agent for each task, and add agents only when they help.
2. Set a real token limit for each tenant, and give background work a small fixed share.
3. Use the full KV pool. It is about 2.5 times larger on the same GPU.
4. Measure the limit again. Here, the TTFT target failed at 32 live users.
5. Add GPUs, with one full worker on each.

**Three wrong next moves:**

- **A higher `max-num-seqs`.** KV is the limit, so more seats cause more preemption.
- **Another worker on the same GPU.** It needs a second copy of the weights and leaves less KV.
- **More agents for each task.** Teams of 5 solved 16 tasks, and adaptive teams solved 31 and 34.

### Overflow and TTFT, to be exact

- **Overflow:** only a 503 or a 529 can overflow, and a 429 never does (`control/router/overflow.py:60`). The limit is the number of overflow requests. The target model
  is Qwen3-4B-Instruct-2507. In the GPU test, 3 decisions were recorded and **0 requests were sent**.
- **Cold TTFT is not our SLO.** The first answer after a restart took 0.26 s, and the next ones 0.23 s (median of ten restarts). The target of the first session, 1.793 s, is two times the live p95 TTFT
  of a full trial with one team, and not one first answer.

### Dashboards

The definitions are in `cluster/monitoring/dashboards/`. The pictures are from the GPU runs.

| The course asks for | Our dashboard | Runs 3 and 5 | Runs 21 to 25 | V2 |
|---|---|---|---|---|
| Cluster | `hardware.json` | [picture](plots/dashboards/runs-03-05/1-hardware.png) | [picture](plots/dashboards/runs-21-25/1-hardware.png) | [picture](plots/dashboards/v2-s1-s8/1-hardware.png) |
| Success and failures | `success.json` | not built yet | [picture](plots/dashboards/runs-21-25/6-success.png) | [picture](plots/dashboards/v2-s1-s8/6-success.png) |
| Gateway, admission, sheds by reason | `gateway.json` | [picture](plots/dashboards/runs-03-05/2-gateway.png) | [picture](plots/dashboards/runs-21-25/2-gateway.png) | [picture](plots/dashboards/v2-s1-s8/2-gateway.png) |
| Router | `routing.json` | [picture](plots/dashboards/runs-03-05/3-routing.png) | [picture](plots/dashboards/runs-21-25/3-routing.png) | [picture](plots/dashboards/v2-s1-s8/3-routing.png) |
| Queue depth by pod | `gateway.json`, "Our queue, for each worker" | total only | [picture](plots/dashboards/runs-21-25/2-gateway.png) | [picture](plots/dashboards/v2-s1-s8/2-gateway.png) |
| vLLM | `inference.json` | [picture](plots/dashboards/runs-03-05/4-inference.png) | [picture](plots/dashboards/runs-21-25/4-inference.png) | [picture](plots/dashboards/v2-s1-s8/4-inference.png) |
| Mooncake KV, or a hop store | None. No KV moved | | | |
| Pods, replicas, KEDA | None. The number of workers was fixed. Restarts are in `routing.json` | | | |
| Not asked: agents and their tasks | `agents.json` | [picture](plots/dashboards/runs-03-05/5-agents.png) | [picture](plots/dashboards/runs-21-25/5-agents.png) | [picture](plots/dashboards/v2-s1-s8/5-agents.png) |

Run 3 (rules off) is on the left of each panel until 13:00, and run 5 (full system) is on the right. Preemptions and ghost tokens fall, and the cache hit rate
rises. Run 5 also had fewer agents, so the change does not come from the gateway rules alone.

![Routing and KV cache dashboard, run 3 and then run 5](plots/dashboards/runs-03-05/3-routing.png)

All 30 pictures, with HAMi and Locust, are in [plots/dashboards/](plots/dashboards/README.md).

## Rules set before the run

- **Overloaded means both**, with controls off, over a steady 5 minutes: live-user p95 TTFT, counted from the first try of each turn, is at least 2x its 5-agent value, **and** vLLM reports waiting requests in at least half the scrapes. The trial uses 90 seconds of arrivals at the same rate as the runs, on the 8 pilot tasks, which the runs never use. If 25 agents fail this, add 2 swarms at a time up to 45, and report the count used.
- **Latency target:** 2x the 5-agent live p95 TTFT from the trial, never under 0.5 s, then frozen. The gate acts on a rolling p95 with at least 30 samples and reopens below 80% of the target. p99 is reported and never acted on, because a minute here holds too few requests.
- **Main score:** tasks solved inside the SLO, for each hour of the one physical GPU.
- **Noise:** two repeats for the main arms and one for each ablation. The report lists every repeat. It calls a difference visible only outside the range of the repeats, and claims no significance.
- **Overflow is off** in every measured run. The proof session alone turns it on.

## Scope

- **Optimizer: cut.** The final doesn't ask for it, and GPU hours go to required proof. The project is no longer "a recurrently self-improving agent harness". It is **a control plane that lets many coding-agent swarms share one small GPU**. Adaptive swarm size stays, because that reacts to load and doesn't tune itself.
- **Retry storms: not handled.** Clients back off, but the gateway doesn't remove duplicate requests.
- **Gray failure: partly handled, as of the control-plane build.** A slow
  worker is now detected. `signals.tail_spread` compares the slowest
  replica's mean TTFT over one scrape interval against the median of the
  others, and admission refuses with `p99_spread` above a ratio of 3.0. The
  interval matters: vLLM exports TTFT as a running sum and count, so a
  lifetime mean would lag by the whole run and a worker that went bad a
  minute ago would still read as healthy. The baseline excludes the slowest
  replica, because against a whole-fleet median two replicas can never
  exceed a ratio of 2.0 and two workers is this project's own shape.

  What is still NOT handled: a worker that is slow in a way that produces no
  first tokens at all reports no interval and is invisible to this. The
  3.0 threshold is a decision, not a measurement, and the GPU run is where
  it gets checked against real contention between two co-located workers.
- **Two workers, one GPU.** We read "at least two workers" as two separate
  vLLM processes, each with its own KV pool, queue and `/metrics`.
- **The budget guard needed a credential it treated as optional.** Without
  `LAMBDA_CLOUD_API_KEY` it ran `sudo shutdown -h now`, on the belief that
  halting the OS stopped the spend. Lambda's own documentation warns against
  that command by name: the instance enters Alert status and billing
  continues. The fallback therefore produced the worst available outcome, an
  unreachable box with the meter running, while reporting that the spend had
  stopped. There is no local action that stops it; only a terminate call to
  the provider does. The guard now refuses and says so.
- **Modal: considered and declined.** Checked on 2026-12-27, after the
  control plane was built and rehearsed. Modal offers no RTX A6000; its
  nearest 48 GB card is the L40S at $0.000553 a second, which is $1.99 an
  hour against the $1.09 assumed for a Lambda A6000. Per-second billing with
  no idle charge would have removed the largest cost risk in this project,
  which is a forgotten instance rather than the compute, and both cards being
  48 GB means the capacity arithmetic would have survived the move. Against
  that: Modal's own documentation says `nonpreemptible` is not supported for
  GPU functions, so a five-minute steady-state measurement can be cut short
  and silently retried under the same label, and the project's whole claim
  rests on tail latency measured over a steady window. The ship path stays on
  Lambda. Modal remains the overflow target only, through
  `OVERFLOW_BASE_URL`.
