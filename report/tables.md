# Results: capstone

Load: 9 swarms of up to 5 agents. TTFT target: 1.793 s. Prefill rate: 9692 tokens/s. The overload rule was met in the trial.

## All runs

| Run | Solved in SLO | Per GPU-hour | TTFT p50 s | TTFT p95 s | TTFT p99 s | TPOT p95 s | TTLC p95 s | Unserved turns | Refusals | Preemptions | KV peak | Prefix hits | Agents/task | GPU util % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 two-workers-low | 2/7 | 20.7 | 0.47 | 1.07 | 1.49 | 0.040 | 18.19 | 0 | 0 | 0 | 0.50 | 0.77 | 5.0 | 93 |
| 2 single-worker | 18/40 | 176.8 | 3.86 | 11.64 | 13.46 | 0.094 | 21.48 | 0 | 0 | 51 | 1.00 | 0.40 | 5.0 | 99 |
| 3 overload-no-controls-a | 16/39 | 151.0 | 3.49 | 14.44 | 22.33 | 0.101 | 25.21 | 0 | 0 | 34 | 1.00 | 0.40 | 5.0 | 99 |
| 4 overload-no-controls-b | 16/37 | 157.2 | 3.70 | 18.01 | 20.86 | 0.101 | 28.07 | 0 | 0 | 30 | 1.00 | 0.40 | 5.0 | 99 |
| 5 overload-controls-a | 31/63 | 287.0 | 0.51 | 4.13 | 7.07 | 0.048 | 25.51 | 0 | 51 | 0 | 0.78 | 0.86 | 1.6 | 99 |
| 6 overload-controls-b | 34/69 | 317.3 | 0.52 | 2.54 | 4.45 | 0.048 | 22.17 | 0 | 51 | 0 | 0.71 | 0.87 | 1.8 | 99 |
| 7 round-robin | 31/66 | 280.8 | 0.62 | 4.30 | 8.53 | 0.058 | 17.29 | 0 | 70 | 0 | 0.76 | 0.68 | 1.8 | 99 |
| 8 no-prefix-caching | 24/60 | 207.8 | 1.33 | 3.64 | 6.27 | 0.088 | 19.62 | 0 | 92 | 0 | 0.86 | n/a | 1.9 | 99 |
| 9 maximum-reservation | 27/63 | 235.5 | 0.56 | 5.77 | 9.58 | 0.048 | 23.27 | 0 | 50 | 0 | 0.70 | 0.83 | 1.5 | 99 |
| 10 fifo-queue | 29/63 | 266.7 | 0.57 | 3.65 | 6.66 | 0.049 | 32.51 | 0 | 64 | 0 | 0.78 | 0.86 | 1.7 | 99 |
| 11 fixed-swarm | 16/49 | 157.1 | 2.91 | 17.07 | 27.41 | 0.064 | 28.83 | 32 | 436 | 0 | 0.76 | 0.59 | 5.0 | 99 |
| 12 severe-pool-no-controls | 10/30 | 93.6 | 5.69 | 44.08 | 51.52 | 0.068 | 49.88 | 0 | 0 | 37 | 1.00 | 0.42 | 5.0 | 99 |
| 13 small-teams-no-controls | 28/56 | 256.3 | 0.60 | 3.24 | 5.53 | 0.067 | 20.20 | 2 | 0 | 8 | 1.00 | 0.64 | 2.0 | 99 |
| 14 small-teams-controls | 30/68 | 276.7 | 0.60 | 4.20 | 8.13 | 0.048 | 22.04 | 0 | 104 | 0 | 0.76 | 0.87 | 2.0 | 99 |
| 15 single-agents-no-controls | 28/65 | 251.6 | 0.46 | 0.92 | 1.20 | 0.049 | 18.69 | 0 | 0 | 0 | 0.80 | 0.74 | 1.0 | 99 |

TTFT counts from the first try of a turn, so a refusal and its retry are inside it. Refused, expired, wrong and unfinished tasks are all in the denominator.

## Comparisons

Each cell lists every repeat. No significance is claimed: there are at most two.

### All controls against no controls

| Measure | Runs 3, 4 | Run 5, 6 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 16, 16 | 31, 34 | +16.50 |
| Live tasks solved | 15, 15 | 30, 32 | +16.00 |
| Live TTFT p95 (s) | 14.44, 18.01 | 4.13, 2.54 | -12.89 |
| Live turns never served | 0, 0 | 0, 0 | inside the repeats' range |
| Preemptions | 34.00, 30.00 | 0.00, 0.00 | -32.00 |
| Prefix hit rate | 0.40, 0.40 | 0.86, 0.87 | +0.47 |
| Tokens per solved task | 169263.75, 161028.94 | 63250.06, 67603.38 | -99719.62 |

### Run 7, round-robin (KV-aware routing)

| Measure | Runs 5, 6 | Run 7 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 31 | inside the repeats' range |
| Live tasks solved | 30, 32 | 30 | inside the repeats' range |
| Live TTFT p95 (s) | 4.13, 2.54 | 4.30 | +0.96 |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 0.00, 0.00 | 0.00 | inside the repeats' range |
| Prefix hit rate | 0.86, 0.87 | 0.68 | -0.18 |
| Tokens per solved task | 63250.06, 67603.38 | 72177.71 | +6750.99 |

### Run 9, maximum-reservation (adaptive reservation)

| Measure | Runs 5, 6 | Run 9 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 27 | -5.50 |
| Live tasks solved | 30, 32 | 27 | -4.00 |
| Live TTFT p95 (s) | 4.13, 2.54 | 5.77 | +2.43 |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 0.00, 0.00 | 0.00 | inside the repeats' range |
| Prefix hit rate | 0.86, 0.87 | 0.83 | -0.03 |
| Tokens per solved task | 63250.06, 67603.38 | 75464.56 | +10037.83 |

### Run 10, fifo-queue (priority and deadline queue)

| Measure | Runs 5, 6 | Run 10 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 29 | -3.50 |
| Live tasks solved | 30, 32 | 28 | -3.00 |
| Live TTFT p95 (s) | 4.13, 2.54 | 3.65 | inside the repeats' range |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 0.00, 0.00 | 0.00 | inside the repeats' range |
| Prefix hit rate | 0.86, 0.87 | 0.86 | -0.01 |
| Tokens per solved task | 63250.06, 67603.38 | 77446.03 | +12019.31 |

### Run 11, fixed-swarm (adaptive swarm size)

| Measure | Runs 5, 6 | Run 11 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 16 | -16.50 |
| Live tasks solved | 30, 32 | 16 | -15.00 |
| Live TTFT p95 (s) | 4.13, 2.54 | 17.07 | +13.73 |
| Live turns never served | 0, 0 | 32 | +32.00 |
| Preemptions | 0.00, 0.00 | 0.00 | inside the repeats' range |
| Prefix hit rate | 0.86, 0.87 | 0.59 | -0.28 |
| Tokens per solved task | 63250.06, 67603.38 | 142122.50 | +76695.78 |

### Run 8, no-prefix-caching (prefix caching)

| Measure | Runs 5, 6 | Run 8 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 24 | -8.50 |
| Live tasks solved | 30, 32 | 24 | -7.00 |
| Live TTFT p95 (s) | 4.13, 2.54 | 3.64 | inside the repeats' range |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 0.00, 0.00 | 0.00 | inside the repeats' range |
| Prefix hit rate | 0.86, 0.87 | n/a | n/a |
| Tokens per solved task | 63250.06, 67603.38 | 71524.83 | +6098.11 |

### Run 2, single-worker (one worker or two)

| Measure | Runs 3, 4 | Run 2 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 16, 16 | 18 | +2.00 |
| Live tasks solved | 15, 15 | 17 | +2.00 |
| Live TTFT p95 (s) | 14.44, 18.01 | 11.64 | -4.58 |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 34.00, 30.00 | 51.00 | +19.00 |
| Prefix hit rate | 0.40, 0.40 | 0.40 | -0.00 |
| Tokens per solved task | 169263.75, 161028.94 | 192362.44 | +27216.10 |

### Run 12, severe-pool-no-controls (preemption under memory pressure)

| Measure | Runs 3, 4 | Run 12 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 16, 16 | 10 | -6.00 |
| Live tasks solved | 15, 15 | 9 | -6.00 |
| Live TTFT p95 (s) | 14.44, 18.01 | 44.08 | +27.86 |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 34.00, 30.00 | 37.00 | +5.00 |
| Prefix hit rate | 0.40, 0.40 | 0.42 | +0.02 |
| Tokens per solved task | 169263.75, 161028.94 | 148350.50 | -16795.84 |

### Run 13, small-teams-no-controls (small teams without the gateway rules)

| Measure | Runs 5, 6 | Run 13 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 28 | -4.50 |
| Live tasks solved | 30, 32 | 27 | -4.00 |
| Live TTFT p95 (s) | 4.13, 2.54 | 3.24 | inside the repeats' range |
| Live turns never served | 0, 0 | 2 | +2.00 |
| Preemptions | 0.00, 0.00 | 8.00 | +8.00 |
| Prefix hit rate | 0.86, 0.87 | 0.64 | -0.23 |
| Tokens per solved task | 63250.06, 67603.38 | 78488.86 | +13062.13 |

### Run 14, small-teams-controls (gateway rules at the same team size)

| Measure | Runs 13 | Run 14 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 28 | 30 | +2.00 |
| Live tasks solved | 27 | 30 | +3.00 |
| Live TTFT p95 (s) | 3.24 | 4.20 | +0.96 |
| Live turns never served | 2 | 0 | -2.00 |
| Preemptions | 8.00 | 0.00 | -8.00 |
| Prefix hit rate | 0.64 | 0.87 | +0.23 |
| Tokens per solved task | 78488.86 | 74647.20 | -3841.66 |

### Run 15, single-agents-no-controls (one agent per task without the gateway rules)

| Measure | Runs 5, 6 | Run 15 | Difference of means |
|---|---|---|---|
| Tasks solved in the SLO | 31, 34 | 28 | -4.50 |
| Live tasks solved | 30, 32 | 27 | -4.00 |
| Live TTFT p95 (s) | 4.13, 2.54 | 0.92 | -2.42 |
| Live turns never served | 0, 0 | 0 | inside the repeats' range |
| Preemptions | 0.00, 0.00 | 0.00 | inside the repeats' range |
| Prefix hit rate | 0.86, 0.87 | 0.74 | -0.13 |
| Tokens per solved task | 63250.06, 67603.38 | 58023.46 | -7403.26 |

## Proofs

### V1: cold and warm, and prefix ghosts

| Claim | Result | What was seen |
|---|---|---|
| A started worker answers | pass | ready after [42.0, 41.8] s; first answer began after 0.5242839570000797 s |
| A repeated prompt is served from the cache | pass | cached 0 then 4480 of 4508 tokens; TTFT 0.49155662299926917 s then 0.12800130400137277 s |
| The gateway notices that the engine dropped a prefix it had recorded | pass | engine reported 0 cached tokens; 4352 ghost tokens counted |

### V2: overload, refusal and overflow

| Claim | Result | What was seen |
|---|---|---|
| One such request alone is served | pass | status 200; the burst's deadline is 5.0 s |
| Overload is refused with an HTTP status | pass | 61 of 80 refused: 503 queue_depth, 503 timeout_queue |
| A refusal for lack of capacity tells the client when to retry | pass | 61 of 61 had Retry-After |
| A refused request never reached an engine | pass | 19 dispatches for 19 requests that were not refused |
| All reserved capacity came back | pass | 0 tokens still held |
| Refused requests overflow to the remote endpoint | not tested | OVERFLOW_BASE_URL is not set |

### V3: cancellation, worker failure and restart

| Claim | Result | What was seen |
|---|---|---|
| A client disconnect stops the work on the engine | pass | 1 running before; idle 0.0 s after the disconnect; 0 tokens generated after that |
| The cancelled request gives its capacity back | pass | 0 tokens still held |
| Requests on a killed worker end with an error, not a cut answer | pass | 6 answered, 6 failed: ['no_eligible_pod'] |
| The other worker carries on alone | pass | 8 of 8 answered |
| A restarted worker gets traffic again | pass | 0.6 s after it was ready; restart took 41.0 s |
| The gateway saw the restart and dropped that worker's prefix records | pass | 1 restarts counted |
