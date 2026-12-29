# The second GPU session

SwarmServe, 2026-12-29. The same card, engine and model as the
[first session](RESULTS.md): one RTX A6000 (46,068 MiB), vLLM 0.36.0,
Qwen3-4B-Instruct-2507. The raw tables are in [session2/](session2/).

**The question:** can SwarmServe find the agent work that is worth doing, and serve it well?

**The answer:** the V2 claim passed the rule that we wrote before the runs. Divided work with
the adaptive scheduler solved more tasks than one agent with the same gateway rules, and used
fewer tokens. The noise is large, and against one agent *without* gateway rules the gain in
solved tasks is small.

![Solved tasks and tokens of the eight V2 runs](images/v2.png)

## 1. The findings

1. **V2 against one agent, controls on:** 4 and 8 solved, against 0 and 4 (of 32). Tokens 20%
   lower, GPU time 12% lower. Six tasks were better and none was worse (p = 0.03).
2. **Five agents on the same work were wasteful.** S3 solved 2 tasks with 66% more tokens.
   Its live p95 wait was 45 s.
3. **One agent for each task is still the best setup for the first task list.** With the gateway
   rules it solved 28 and 34 tasks, with a p95 wait of 0.88 and 0.74 s (runs 24 and 25).
4. **A full KV pool did not remove the limit.** With 45 agents and no controls, KV use still
   reached 99%, with 5 preemptions and a p95 wait of 3.4 s (run 21).
5. **Three things did not help:** the slow start after a restart, the 50/50 compute limit of HAMi,
   and a second worker on the same GPU.
6. **The gateway can starve background work.** With controls on, no V2 run solved a background task.

## 2. V2: eight runs with 32 larger tasks

| Run | Setup | Solved of 32 | Parts right of 69 | Tokens | GPU minutes | Live p95 TTFT |
|---|---|---|---|---|---|---|
| S1 | One agent, controls off | **5** | 13 | 2.95 M | 8.7 | 3.86 s |
| S2 | One agent, controls on | **0** | 1 | 2.66 M | 10.2 | 3.28 s |
| S3 | Five agents on the same work, controls on | **2** | 2 | 4.52 M | 16.0 | 45.46 s |
| S4 | Divided work, controls off | **6** | 18 | 3.19 M | 11.8 | 2.61 s |
| S5 | Divided work, controls on | **4** | 15 | 3.34 M | 12.2 | 1.79 s |
| S6 | S5 and the adaptive scheduler | **4** | 11 | 2.08 M | 8.6 | 1.61 s |
| S7 | S2 again, other seed | **4** | 9 | 2.77 M | 10.0 | 3.42 s |
| S8 | S6 again, other seed | **8** | 20 | 2.28 M | 9.1 | 1.77 s |

**The rule from before the runs:** S6 and S8, against S2 and S7, must solve at least as many tasks,
and use fewer tokens for each solved task or solve more for each GPU-hour.

| | S2 and S7 | S6 and S8 |
|---|---|---|
| Solved, both runs | 4 | 12 |
| Tokens for each solved task | 1.36 M | 0.36 M |
| GPU minutes, both runs | 20.2 | 17.7 |

**How strong is this?**

- The same setup gave 0 and then 4, and 4 and then 8. So one run can move by 4 tasks.
- Against S1, the average gain is from 5 to 6 solved tasks. That proves nothing. The tokens were 26%
  lower than in S1.
- We tested seven comparisons. Only this one is under 0.05, and we did not correct for that.
- S4 (controls off) solved 6 and S5 (controls on) solved 4. So the gateway rules did not add solved
  tasks here either.
- No run solved an ordered task.

**Why S2 solved nothing.** The gateway refused no live call because of load. Two of the five tasks
that S1 solved were background tasks, and the latency rule held them back until their time was over.
The other three were live tasks that ended without an answer. The same setup solved 4 live tasks in S7.

**Faults of our setup, found during the runs:**

- **The trial was too light.** It ran one agent for each swarm and the old short tasks, so it never met
  the overload rule. The terminal showed "45 agents", but there were 9. The label is corrected.
- **So the latency target was strict:** 0.706 s, against 1.793 s in the first session. With controls on,
  background work was often refused. All of S2, S3, S5, S6, S7 and S8 had this target, so the
  main comparison is fair. S1 against S2 and S4 against S5 are weaker.
- **10% to 22% of the calls did not fit** in the window of 8,192 tokens and came back with status 400. The
  agent then drops old tool output and asks again. The tasks are large for this model.

## 3. Runs 21 to 25: the first task list again

The tasks, seed, load and target of the first session.

| Run | Setup | KV pool | Solved / tried | Live p95 TTFT | Preemptions | KV peak | Cache hits |
|---|---|---|---|---|---|---|---|
| 21 | Teams of 5, controls off | full | **22** / 43 | 3.43 s | 5 | 99% | 68% |
| 22 | Teams of 5, controls on | full | **25** / 54 | 4.32 s | 0 | 67% | 84% |
| 23 | Teams of 5, controls on, **one worker** | full | **31** / 59 | 5.85 s | 0 | 65% | 86% |
| 24 | One agent, controls on | 40% | **28** / 61 | 0.88 s | 0 | 68% | 84% |
| 25 | Run 24 again | 40% | **34** / 62 | 0.74 s | 0 | 71% | 86% |

- **More KV memory helps teams of 5:** 22 and 25 solved, against 16 with the small pool (runs 3, 4 and 11).
- **The next limit is the compute.** With controls on, KV use stayed at 67%, and requests waited only 17 s in
  total for KV and 5 s for the prefill budget. The GPU was 99% busy, and the p95 wait was still over the target.
- **One worker did better than two** (31 against 25, one run each). Run 2 of the first session agrees.
- **One agent and the gateway rules work together.** Runs 24 and 25 had no refusal and no preemption. Run 15
  without the rules solved 28, with a p95 of 0.92 s, so the rules add little when the load is this light.

## 4. The queue and the limits

**A1, every admission rule.** 31 of 32 checks passed. The failed check had a wrong test prompt: it fitted in the
window, so the gateway was right to serve it. We corrected the test, and the group of 17 checks passed again on the GPU.

**A3, long prompts beside eight live users.** The longest normal pause between two pieces of an answer (p99) went from
0.09 s to 0.33 s with one long user, and to 0.44 s with eight. vLLM computes at most 2,048 tokens in one step, so a
long prompt slows the others and does not stop them.

**A3, load in steps.** With 32 users, the live p95 passed the target. With 64, the gateway began to refuse live
requests. Up to 160 users there was no preemption. At 160 users, 10 requests failed. Back at 8 users, the p95 was
0.90 s, against 0.71 s before.

**A5, which request starts first.** One seat, five tries for each case.

| Case | Priority queue | First come, first served |
|---|---|---|
| Long prompt first, then a short step with less time | the short step, 5 of 5 | the long prompt, 5 of 5 |
| The same time limit | the older one, 5 of 5 | the older one, 5 of 5 |
| Background first, then live | the live one, 5 of 5 | the background one, 5 of 5 |

In the first try the third case had no result, because the latency rule refused the background request. The table is
from the repeat with that rule off.

**A5, ten restarts.** A worker is ready after 39 s. Its first answer takes 0.26 s, and the next ones 0.23 s.

**A7, the slow start does not help.** Live p95 TTFT after a worker returned:

| Slow start | First run | Second run |
|---|---|---|
| on | 9.5 s | 10.3 s |
| off | 4.8 s | 6.5 s |

A new process is almost as fast as an old one, so there is nothing to protect, and the seats that are held back only
make requests wait. The slow start is now **off** by default.

## 5. HAMi: limits below the workers

One quiet user on worker B, and 24 users on worker A. There were no agents and no gateway, so only the limits change.
**We did not run the agents on HAMi**, so we cannot say what it does for solved tasks.

| Setup | Memory that a worker sees | Quiet user alone, gap | Beside the busy worker, gap | Busy worker |
|---|---|---|---|---|
| H1 no limits (2 runs) | 46,068 MiB | 16 ms | 36 ms | 240 and 238 tokens/s |
| H2 memory limit | 20,610 MiB | 16 ms | 36 ms | 240 tokens/s |
| H3 memory and 50/50 compute (2 runs) | 20,610 MiB | 16 ms | 36 ms | 240 and 235 tokens/s |

- The memory limit works, and it costs no speed that we can see.
- The compute limit did not protect the quiet user. In H3 the p95 of the first token, alone, was 0.74 s against 0.18 s.
  Each value comes from 11 or 12 answers.

## 6. Locust: 40 users for 5 minutes

| Users | Calls | Answered | Refused | First token p50 | p95 |
|---|---|---|---|---|---|
| Live | 655 | 423 | 232 | 4.5 s | 9.4 s |
| Long prompts | 176 | 101 | 75 | 6.7 s | 10.0 s |
| Background | 3,339 | 14 | 3,325 | 7.4 s | 11.7 s |

No call failed in another way. "0% failures" on the Locust page does not mean that all calls were served: 87% were
refused. The live refusals came in the first minutes only. After that the live users were served and the background users
got nothing. These users ask again within a second, and do not obey `Retry-After`. So the 87% shows clients that push
too hard, and not a normal load. Our agents waited at most 5 s, also when the latency rule asked for 10 s.

## 7. Alerts

Prometheus recorded 85 periods with an alert on this day: 47 `WorkerDownOrStale`, 18 `LiveTTFTOverTarget`, 13
`KVFullAndPreempting` and 7 `SolvedTasksFall`. Most of the first kind are our own restarts between tests, so this alert
needs a planned-restart switch before real use.

## 8. Limits

- Few repeats: two for the main V2 setups and for runs 24 and 25, one for all others.
- We made the wide and ordered tasks. They do not show how often real work can be divided.
- The 4B model solves few of these tasks. A larger model could change every comparison.
- Overflow is a recorded decision. Nothing was sent to a remote model.
- One GPU, so there is no KV transfer between machines and no test of placement over many GPUs.

## 9. Corrected after the runs

These corrections have local tests only. **The results above come from the code before them.**

- **Retry:** the agents and the Locust users now wait as long as `Retry-After` asks, plus a random part of up to 25%.
- **V2 trial:** it now uses the V2 tasks and their time limit, in another order than the runs.
- **Routing panel:** "Share sent to a worker that should hold the prefix" could pass 100%. The counter of all requests
  started with the first request of each worker, so Prometheus missed that one. The gateway now has a counter that
  starts at zero. The saved counters were always correct.
- **Gateway queue:** a lock now protects it. Run 22 lost one call without it.

## 10. Next

1. Repeat S1, S2, S4 and S6 with more seeds. The noise is the weak point of the V2 claim.
2. Give background work a small fixed share, for example one request at a time, so that it does not starve.
3. Run the corrected V2 trial, and set the V2 target from it.
