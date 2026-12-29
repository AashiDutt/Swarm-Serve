# cluster/

> One GPU now holds both workers (PLAN.md). The engine manifests still say one
> GPU each. Layer 7 changes them.

Two separately named boxes, and the files that pin them.

| path | what it is |
|---|---|
| `pins.toml` | everything that must not move between the first measurement and the last. Blank means UNPINNED, and `app.harness.pins.require()` refuses to run |
| `profiles.toml` | the three GPU resource profiles. A skeleton until `derive()` fills it from a measurement on the box |
| `engines/vllm-gpu{0,1}.yaml` | one aggregated vLLM replica per physical GPU |
| `gateway/orch-serve.yaml` | the gateway, :8080, metrics `orch_*` |
| `scripts/launch_engine.py` | renders a replica's command from manifest + pins + profile, and refuses to render an unpinned one |
| `scripts/` (measurement) | `measure_calibration`, `verify_engine_capabilities`, `declare_warm`, `cancellation_proof`, `characterise_tasks`, `scrape_loop`, `checkpoint`, `budget_guard` |

## A correction to §3 of the plan

The plan sketches both engines on `:8000`. That is right for two Kubernetes
pods and impossible for two processes on one machine, which is the locked
topology. They are **:8000 and :8001**, and `gateway/orch-serve.yaml` tells
the gateway both.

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

**This is an unverified assumption.** A flag the engine accepts and ignores
would leave three profiles that are all the normal profile, and nothing in
the resulting artefacts would say so. `verify_engine_capabilities.py` checks
it against the engine's own reported block count, in blocks, not against the
flag being accepted. On the laptop the answer is `unknown`, because
`FakeWorker` has no block table.

## Inherited class 6 files that this topology does not use

The class 6 lab was k3s with HAMi GPU slicing, Mooncake and KEDA. This
project runs the engines without k3s, except in one experiment: `hami/install.sh`
and `benchmarks/hami.py` test HAMi limits for our two workers (session B). These
files are kept because the inherited tests pin them and because the Mooncake
manifest is the starting point for the P/D stretch, but they are **not part
of any experiment in §10**:

| path | status |
|---|---|
| `k8s-config/hami/*.yaml` | unused. Other models and limits. `benchmarks/hami.py --print H3` shows ours |
| `scripts/lambda_k3s_hami.sh` | unused. `hami/install.sh` replaces it |
| `scripts/lambda_sliced.sh`, `scripts/lambda_apply_slices.sh` | unused. GPU slicing |
| `scripts/smoke_sliced.sh` | **retired** by §12 of the plan |
| `k8s-config/mooncake/mooncake.yaml` | stretch only. A real KV connector is the one major stretch, cut at the first sign that mandatory work or E8 is at risk |
| `k8s-config/router/keda-*.yaml`, `k8s-config/keda` | unused. Two replicas, fixed; nothing autoscales |
| `k8s-config/gateway/orch-serve.yaml` | unused. The inherited Kubernetes Deployment. `gateway/orch-serve.yaml` is this project's |

Only the P/D stretch may emit `orch_kv_transfer_total`. Prefix warming is
never reported as a KV transfer, and the harness dashboard has a panel whose
job is to stay at zero.
