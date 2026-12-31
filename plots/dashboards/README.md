# Dashboard screenshots of the GPU runs

These are the original Grafana and Locust screenshots, not changed. The times come from the pictures and from the start
and end of each run.

| Folder | Time | What it shows | Where to look |
|---|---|---|---|
| [runs-03-05](runs-03-05/) | 2026-12-28, 12:54 to 13:07 | Run 3 (rules off, 5 agents per task) until 13:00, then run 5 (full system) | The change at 13:00: KV use, preemptions and TTFT fall, and the solved tasks rise from 16 to 31 |
| [runs-14-15](runs-14-15/) | 2026-12-28, about 14:43 to 14:57 | Run 14 (rules on, 2 agents per task) until 14:50, then run 15 (rules off, 1 agent) | No preemption in both runs. 30 and 28 tasks solved |
| [runs-21-25](runs-21-25/) | 2026-12-29, 13:29 to 14:45 | The end of the rule tests, runs 21 to 25 (13:36 to 14:13), then the follow-up tests | The load steps near 14:23, with up to about 50 refusals each second |
| [v2-s1-s8](v2-s1-s8/) | 2026-12-29, 14:45 to 16:28 | A follow-up test and the V2 trial, then S1 to S8 (from 14:57) | S3 (15:16 to 15:32): the longest queue and the most ghost tokens |
| [hami](hami/) | 2026-12-29, about 16:28 to 17:28 | Other tests until 16:45, then the five HAMi tests (16:58 to 17:27), without the gateway | "Mean gap between tokens" in `4-inference.png`: the quiet user goes from 16 to about 36 ms in all five |
| [locust](locust/) | 2026-12-29 | 40 users for 5 minutes | A refusal is not counted as a failure, so "0 failures" does not mean that all calls got an answer |

In each Grafana folder, the number is the number of the dashboard: 1 hardware, 2 gateway, 3 routing, 4 inference, 5 agents,
6 success and failures.

- The first session had no dashboard 6. We added it for the second session.
- `hami/5-agents.png` covers 3 hours and shows the agents of V2. The HAMi tests had no agents.
- Panels show a rate over 30 to 60 seconds, so a short peak looks lower than it was. The exact totals are in `metrics/gpu/`.
