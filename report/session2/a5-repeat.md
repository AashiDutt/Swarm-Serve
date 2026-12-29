# Follow-up experiments

## A5. Which request starts first

One seat, and it is busy. The number says which request got its first token first: 1 is the one that came first.

| Case | Priority queue | First come, first served |
|---|---|---|
| long prompt first, then a short agent step with less time | [2, 2, 2, 2, 2] | [1, 1, 1, 1, 1] |
| the same time limit: the older one | [1, 1, 1, 1, 1] | [1, 1, 1, 1, 1] |
| background first, then live | [2, 2, 2, 2, 2] | [1, 1, 1, 1, 1] |

## A5. After a restart

Medians of 0 restarts. Each request has a new prompt of 2,000 words, except the last column.

| Request 1 s | 2 s | 3 s | 4 s | 5 s | The same prompt again s |
|---|---|---|---|---|---|
| n/a | n/a | n/a | n/a | n/a | n/a |
