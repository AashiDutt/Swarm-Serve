# What the runs showed

This is the first session. The second one, with V2 and HAMi, is in [RESULTS2.md](RESULTS2.md).

TinyHarness, 2026-12-28. One RTX A6000 (48 GB) on Lambda, vLLM 0.36.0, Qwen3-4B-Instruct.

**The question:** can a control plane let many teams of coding agents share one small GPU?

**The answer:** yes, but not for the reason we expected. On a full GPU, the number of
agents for each task had the largest effect. The gateway rules kept the GPU healthy,
but at the same team size they did not clearly solve more tasks.

![Solved tasks and waiting time for each run](images/summary.png)

## 1. The findings

1. **The full system solved about two times more tasks than no controls.** It solved
   31 and 34 tasks, against 16 and 16. The live p95 wait for the first word (TTFT) was
   4.1 and 2.5 s, against 14.4 and 18.0 s.
2. **Small teams explain most of that gain.** With all gateway rules on but teams of 5,
   run 11 solved 16 tasks. With no gateway rules but teams of 2, run 13 solved 28.
3. **At the same team size, the gateway rules gave no clear gain in solved tasks.** Run 14
   (on) solved 30 and run 13 (off) solved 28. Two equal runs, 5 and 6, differ by 3.
4. **The gateway rules did protect the GPU.** Preemptions went from 8 to 0, the peak KV
   memory from 100% to 76%, and the prefix cache hit rate from 64% to 87% (run 13 to 14).
5. **One agent for each task was enough to fill this GPU.** Run 15 solved 28 tasks with
   a p95 wait of 0.92 s. It is the only busy run that met the 1.79 s target.

## 2. How to read the numbers

- A **team** (swarm) is a group of agents that race on the same task. Busy runs have 9 teams.
- A task is **solved** if a hidden test passes and the project's own tests still pass, inside 120 s.
- **TTFT** counts from the first try of a turn. It includes the wait in our gateway and all refusals.
- **Controls off** is a plain proxy in front of vLLM. vLLM's own batching, cache and preemption stay on.
- **Full system** is all gateway rules, and teams that choose 1 to 5 agents from the gateway's load.
- A team takes its next task when it is free. So a faster system tries more tasks, and the
  score is the number of solved tasks and not the share.

## 3. All runs

| Run | What it was | Agents per team | Solved / tried | Live p95 TTFT | Preemptions | Cache hits | Tokens per solved task |
|---|---|---|---|---|---|---|---|
| 1 | Calm day: 1 team, controls off | 5.0 | **2** / 7 | 1.07 s | 0 | 77% | 450 k |
| 2 | One large worker, controls off | 5.0 | **18** / 40 | 11.64 s | 51 | 40% | 192 k |
| 3 | Busy day, controls off | 5.0 | **16** / 39 | 14.44 s | 34 | 40% | 169 k |
| 4 | Repeat of run 3 | 5.0 | **16** / 37 | 18.01 s | 30 | 40% | 161 k |
| 5 | Busy day, full system | 1.6 | **31** / 63 | 4.13 s | 0 | 86% | 63 k |
| 6 | Repeat of run 5 | 1.8 | **34** / 69 | 2.54 s | 0 | 87% | 68 k |
| 7 | Full system, simple routing | 1.8 | **31** / 66 | 4.30 s | 0 | 68% | 72 k |
| 8 | Full system, no prefix cache | 1.9 | **24** / 60 | 3.64 s | 0 | off | 72 k |
| 9 | Full system, maximum reservation | 1.5 | **27** / 63 | 5.77 s | 0 | 83% | 75 k |
| 10 | Full system, first come first served | 1.7 | **29** / 63 | 3.65 s | 0 | 86% | 77 k |
| 11 | All gateway rules, teams of 5 | 5.0 | **16** / 49 | 17.07 s | 0 | 59% | 142 k |
| 12 | 15% of the memory, controls off | 5.0 | **10** / 30 | 44.08 s | 37 | 42% | 148 k |
| 13 | Teams of 2, controls off | 2.0 | **28** / 56 | 3.24 s | 8 | 64% | 78 k |
| 14 | Teams of 2, controls on | 2.0 | **30** / 68 | 4.20 s | 0 | 87% | 75 k |
| 15 | One agent per task, controls off | 1.0 | **28** / 65 | 0.92 s | 0 | 74% | 58 k |

Every run also has its full table in [tables.md](tables.md). The GPU was 99% busy in all
busy runs, so GPU use alone does not show which setup is good.

## 4. What each run revealed

**Run 1, the calm day.** One team, almost no waiting, and only 50% of the KV memory used.
It solved 2 of 7 tasks. The GPU was not the limit here: the small model fails many hard tasks.

**Runs 3 and 4, the busy day without controls.** Memory was full, and requests waited inside
vLLM in 87% and 91% of the checks. There were 34 and 30 preemptions, and 32 and 35 answers
passed the 60 s limit. Both runs solved 16 tasks, so this result repeats well.

**Runs 5 and 6, the full system.** No preemptions, and no waiting inside vLLM. The wait moved
to our own queue. Both runs missed the latency target at p95, but 89% and 92% of the live turns
met it. Teams had 1.6 and 1.8 agents on average. The number of tasks with no answer rose from
0 to 14 and 13. Of these 27, 17 were background tasks. Most of their agents gave up after the
gateway refused them several times. So the latency rule has a real cost.

**Run 7, simple routing.** It solved 31 tasks, inside the range of runs 5 and 6. The cache hit
rate fell from about 87% to 68%. Smart routing saved work, but gave no clear gain in tasks.

**Run 8, no prefix cache.** It solved 24 tasks, below runs 5 and 6. The median wait rose from
0.5 to 1.3 s. The prefix cache is useful for agents, because they send the same text again.

**Run 9, maximum reservation.** The gateway reserved memory for the longest possible answer. It
solved 27 tasks, and the p95 wait rose to 5.8 s. The adaptive estimate may help a little.

**Run 10, first come first served.** It solved 29 tasks, with a wait inside the range of runs 5
and 6. The priority queue showed no clear benefit at this load.

**Run 11, all gateway rules with teams of 5.** This run changed our conclusion. It solved 16
tasks, the same as no controls. The p95 wait was 17.1 s, now in the gateway queue. The gateway
refused 436 requests, and 32 live turns were never served. Good scheduling could not repair
too much demand.

**Run 2, one large worker.** With the same total memory, it solved 18 tasks, against 16 and 16.
The wait was shorter (11.6 s), but there were 51 preemptions. Two workers on one GPU gave no
speed advantage in this test.

**Run 12, very little memory.** With 15% of the pool, it solved 10 tasks and the p95 wait was
44.1 s. Memory pressure alone can make the system almost unusable.

**Run 13, teams of 2 without controls.** 28 tasks and a 3.2 s wait. Only the team size differs
from runs 3 and 4, so this is the direct evidence for the team size effect. It is one run.

**Run 14, teams of 2 with controls.** 30 tasks and a 4.2 s wait. Compared with run 13, the GPU
was healthier, but the task count was about the same. The gateway refused 104 background requests,
and 13 of the 14 tasks with no answer were background tasks.

**Run 15, one agent without controls.** 28 tasks, a 0.92 s wait, no preemptions, and the fewest
tokens for each solved task (58 k). It also had 13 tasks with no answer. Here the usual cause was
an agent that used all its 14 steps. On a full GPU, extra agents on a task mostly repeated work.

## 5. The comparisons that matter

| Question | Runs | Solved | Answer |
|---|---|---|---|
| Does the full system help? | 3, 4 against 5, 6 | 16, 16 to 31, 34 | Yes, in both pairs |
| Do the gateway rules help with large teams? | 3, 4 against 11 | 16, 16 to 16 | Not in tasks. They stop preemption |
| Do small teams help without the gateway? | 3, 4 against 13 | 16, 16 to 28 | Yes. This is the largest single effect |
| Do the gateway rules help with small teams? | 13 against 14 | 28 to 30 | Not clearly in tasks. The GPU is healthier |
| Is an adaptive team better than a fixed team of 2? | 14 against 5, 6 | 30 to 31, 34 | Perhaps a little. Not proven |
| Does the prefix cache help? | 8 against 5, 6 | 24 to 31, 34 | Yes |
| Does smart routing help? | 7 against 5, 6 | 31 to 31, 34 | In cache hits, not in tasks |
| Are two workers better than one? | 2 against 3, 4 | 18 to 16, 16 | No |

This picture shows run 3 and then run 5. The change is at 13:00.

![Agents and tasks, run 3 and then run 5](images/run3-vs-run5-agents.png)

The "TTFT at the engine" panel below does not include the wait in our gateway. For run 5, the
real live p95 is 4.13 s, and not the 1 s that this panel suggests.

![Inference, run 3 and then run 5](images/run3-vs-run5-inference.png)

## 6. Decisions between the runs that shaped the result

**1. The first load was too low.** The first trial accepted 25 agents because of one single
preemption, with requests waiting in only 22% of the checks. The trial also sent tasks more
often than the runs would. We made both equal, and required waiting in at least half of the
checks. The final trial then chose 45 agents. *Without this, the "busy" runs would not have
been busy.*

**2. Agents repeated themselves.** In the first trial, 109 of 545 replies had no valid tool
call, and 90 of those were in question tasks. After such a reply, vLLM must now return a tool
call. With the same 25 agents, the next trial had 29 of 629.

**3. We stopped run 1 because it measured the wrong thing.** Its calm GPU solved only 3 of 15
tasks. One hard task held the only team, and the tasks behind it started 85 to 100 s late, with
about 20 s left. The cause was our own 20 s task spacing. A task's clock now starts when a team
takes it. *Without this, all runs would have measured our task list and not the GPU.*

**4. An empty finish no longer stops the team.** An agent that changed nothing could end the
work of four others. Now only a finish with a change, or an answer to a question, ends the race.

**5. A wrong error name.** 141 calls failed with `no_eligible_pod`, which reads as "no worker".
Both workers were healthy. All 141 ended at 60 s or a little later, so they are the time limit
for one answer. The same limit applies to all runs, so we did not change it.

**6. We did not trust the first good result.** Run 5 solved two times more tasks than run 3. But
it changed two things: the gateway rules and the team size. We waited for run 11 before we made a
claim, and run 11 showed that the gateway rules alone were not the cause.

**7. We added three runs before we closed the GPU.** After run 12, nothing showed what small
teams do *without* the gateway. We wrote the question into `DESIGN.md` first, and then ran 13,
14 and 15. They gave findings 2, 3 and 5 of this report.

The stopped trials are not in any table above.

## 7. The three proofs

These tests show that a function works. They do not measure speed.

| Proof | Result |
|---|---|
| **V1, cache** | A repeated prompt used 4,480 cached tokens of 4,508. The wait fell from 0.49 to 0.13 s. The gateway noticed when vLLM deleted the text. |
| **V2, overload** | 61 of 80 requests were refused, all with a time to try again. No refused request reached a worker. All reserved memory came back. |
| **V2, overflow to a remote server** | **Not tested.** No remote address was set. |
| **V3, failure** | A client left, and vLLM stopped its work. A killed worker gave clear errors, the other one continued, and the first one came back. |

## 8. The memory math

This is how many requests fit in the KV cache. All values are for one of the two workers, in
decimal GB. The rented card reported 46,068 MiB of memory. That is 45.0 GiB, or 48.3 GB. The
advertised size is 48 GiB. ECC memory protection is the probable reason, but we did not check it.

```
sequences = (memory budget - weights - runtime overhead) / (KV bytes per token x length)

KV bytes per token = 2 (K and V) x 36 layers x 8 KV heads x 128 dim x 2 bytes = 147,456

  48.3 GB x 0.425     = 20.5  GB  memory budget
- weights             =  8.05 GB  (bfloat16)
- runtime overhead    =  1.66 GB  (our estimate)
= KV cache            = 10.8  GB  = 73,378 tokens
```

| For each worker | KV memory | KV tokens | Sequences of 8,192 | Sequences of 4,500 |
|---|---|---|---|---|
| Paper value | 10.8 GB | 73,378 | 8 | 16 |
| Measured, full pool, setup step | 11.2 GB | 76,288 | 9 | 16 |
| **Measured, full pool, logs of the runs** | **11.7 GB** | **79,680** | **9** | **17** |
| Used in most runs (40% pool) | 4.5 GB | 30,464 | 3 | 6 |

- **The paper value was too low.** The measured pool is 4% to 9% larger. The memory that is not
  weights or KV was about 0.3 to 0.8 GB, and not 1.66 GB. We do not know why the two measured
  values differ.
- **The overhead is more than activations.** It also includes the CUDA context, CUDA graphs and work
  buffers. For one worker, vLLM reported 0.27 GiB for activations and 0.07 GiB for CUDA graphs.
- **The small pool was our choice.** Most runs used about 25 of the 45 GiB. The KV pool was full,
  and not the card. Together, the two workers had room for 6 long sequences, against up to 45 agents.
- **4,500 tokens is a large request here, and not a typical one.** We assumed it before the runs. In
  run 5, the median successful call had 2,338 tokens (prompt and answer), and 90% had 4,712 or fewer.
- **The count ignores the shared prefix.** Requests with the same first tokens share KV blocks, so
  more of them can fit.

## 9. Limits

- **Few repeats.** Only the two main setups ran twice. All others ran once. We claim no
  statistical significance, and a difference of 2 or 3 tasks means little.
- **Runs 13 to 15 were chosen after we saw results.** They answer a real question, but they were
  not in the first plan.
- **Tasks repeat inside a run.** The full system solved 22 and 24 *different* tasks. Runs 13, 14
  and 15 solved 23, 23 and 22. By this count, the small setups are about equal. Runs 3 and 4 solved
  15 and 16.
- **The model is small.** Over the 14 busy runs it solved 84% of the local bugs, 64% of the
  questions, 25% of the bugs across files and only 9% of the features. With a stronger model or
  harder tasks, extra agents could be worth more.
- **Background work did badly in every busy run.** The full system solved 1 of 11 and 2 of 12
  background tasks. The latency rule refuses this work first.
- **One GPU, one model and one load level.** On a GPU with free room, larger teams could help.
- **The restart counter gave one false alarm** in run 2. The worker did not restart. Run 2 has one
  worker and no smart routing, so this should not change its result.

## 10. What we recommend

1. On a busy GPU, start **one agent for each task**. Add agents only when there is free room.
2. Keep the prefix cache on.
3. Use the gateway for what it did well: it keeps memory free, refuses extra work clearly, and
   tells the agents how busy the GPU is.
4. Next, repeat runs 13 to 15, and test at which load a second agent starts to help.
