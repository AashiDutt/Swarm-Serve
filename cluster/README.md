# cluster/

How the two vLLM workers, the gateway and the monitoring start. Both workers run on **one GPU**.
The steps of a GPU session are in [docs/RUNBOOK.md](../docs/RUNBOOK.md).

| path | what it is |
|---|---|
| `pins.toml` | everything that must not move between the first measurement and the last. Blank means UNPINNED, and `app.harness.pins.require()` refuses to run |
| `profiles.toml` | the three GPU resource profiles. A skeleton until `derive()` fills it from a measurement on the box |
| `engines/vllm-gpu{0,1}.yaml` | the settings of the two vLLM workers. The names say gpu0 and gpu1, but both use the same GPU |
| `gateway/orch-serve.yaml` | the gateway, :8080, metrics `orch_*` |
| `scripts/launch_engine.py` | renders a replica's command from manifest + pins + profile, and refuses to render an unpinned one |
| `scripts/` (measurement) | `measure_calibration`, `verify_engine_capabilities`, `declare_warm`, `cancellation_proof`, `characterise_tasks`, `scrape_loop`, `checkpoint`, `budget_guard` |

The workers listen on ports 8000 and 8001, and the gateway on port 8080.

## How the profiles are actually made scarce

`--max-num-seqs` limits concurrent sequences, not KV. Halving it leaves a
full-size pool, so KV never becomes the binding constraint and a
"constrained" profile behaves exactly like a normal one. Lowering
`--gpu-memory-utilization` does shrink the pool, but it also shrinks
activation and graph space, so two profiles would differ in more than the one
variable under study.

So the KV pool is set directly with `--num-gpu-blocks-override`, and
utilisation stays at 0.425 per worker, with 32 seats, in all three profiles. The memory layout is then
identical and the KV pool is the only difference.

A flag that vLLM accepts and ignores would make all three profiles the same, so
`verify_engine_capabilities.py` checks the block count that vLLM reports. On the GPU,
the 40% profile gave 30,464 tokens for each worker, against a full pool of 76,288 to 79,680.

## Course files that our runs did not use

These files come from the course code. The tests still check them, but **they are not part of any experiment here**:

| path | status |
|---|---|
| `k8s-config/` | unused. The Kubernetes setup of the course: other models, HAMi slices, Mooncake, KEDA |
| `scripts/lambda_k3s_hami.sh`, `scripts/day2_observability.sh` | unused. `hami/install.sh` and `monitoring/` replace them |

HAMi was tested separately with `hami/install.sh` and `benchmarks/hami.py`. No KV moved between workers in any run.
