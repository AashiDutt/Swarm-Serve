# Runbook: one end-to-end run

Every command, in order, with what to look for and what to do when it does
not appear. Phases 0 and 7 cost nothing. The meter runs from phase 1 to
phase 7, so everything that can be done off the clock is in phase 0.

## Where to run everything

Two machines are involved.

**[laptop]** is this repository on your Mac. Every laptop command assumes you
are in its root. Start every laptop terminal with:

    cd ~/Desktop/tinyharness-lab

Relative commands such as `python3 -m pytest tests/ -q` and
`python -m control.gateway.serve` only resolve from there. The course
materials live in a different repository, `~/Desktop/jigglypuff-code`, and
running a lab command from it fails with a `ModuleNotFoundError` that reads
like a broken install.

**[box]** is a shell on the rented GPU instance. `cluster/scripts/ssh.sh`
lands you in `~/tinyharness-lab`, which is where
`cluster/scripts/sync_to_lambda.sh` puts the project. Every box command
assumes that directory. If a box command fails with `No module named
control`, you are in the wrong place:

    cd ~/tinyharness-lab

Two exports belong in every box terminal, set once:

    export PYTHONPATH=~/tinyharness-lab
    export PATH=~/tinyharness-lab/.venv/bin:$PATH

`lambda_setup.sh` builds that `.venv` at the repository root. It used to
build it in `cluster/` and look for `requirements.txt` there, which does not
exist, so it failed on the box with "Could not open requirements file".

**The load runner runs on the box, not on the laptop.** `class5/README.md`
in the course repository puts the app and the gateway on the laptop and
reaches vLLM through an SSH tunnel. That is right for class 5, which is
measuring an engine. It is wrong here. Every turn's TTFT would then include
the laptop-to-Lambda round trip, which is tens of milliseconds of home
broadband against the 4 to 20 ms of gateway time this project exists to
measure, and it varies with the WiFi rather than with the load. The whole
claim rests on tail latency, so the measurement cannot sit on the far side
of a tunnel. `ssh.sh` still forwards 8000, 8001 and 8080 so the laptop can
read `/metrics` and curl the gateway by hand; nothing timed goes over them.

A note on what this run does NOT use. `lambda_k3s_hami.sh` and
`day2_observability.sh` build a k3s cluster with Helm, and
`lambda_vllm.sh` launches one worker at `--gpu-memory-utilization 0.85`.
`DESIGN.md` fixes the topology as two plain vLLM processes at 0.425 each, so
none of those three is on this path. They cost GPU hours and prove nothing
the design asks for.

---

## Phase 0 - before you rent (laptop, $0, about 30 minutes)

### 0.1 Fix the key and the ignore rule

**[laptop]**

Both halves of this are already done, so this step only confirms them. Check
rather than repeat: the `printf` this step used to carry appends
unconditionally, and running it twice duplicated the rules once already.

    ls -l ~/.ssh/ABI-COURSE.pem
    cd ~/Desktop/jigglypuff-code && git check-ignore -v some-key.pem

Want `-rw-------` from the first, and a rule from the second. If either is
missing, add what is missing and nothing else:

    chmod 600 ~/.ssh/ABI-COURSE.pem
    grep -qxF '*.pem' ~/Desktop/jigglypuff-code/.gitignore \
      || printf '\n*.pem\n*.key\n' >> ~/Desktop/jigglypuff-code/.gitignore

The key lives in `~/.ssh/`, not beside the code. A private key in a working
tree is one `git add -f`, or one repository that does not ignore `*.pem`,
away from being published. Moving it costs nothing: the path is not part of
the key, and Lambda registers the public half against the account.

### 0.2 Rotate the exposed credentials

**[laptop]**

`class2/inside-vllm-anatomy-of-a-high-throughput-llm-inference-system.ipynb`
cell 3, in the `jigglypuff-code` repository, holds three live values in a
tracked file: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` and `HF_TOKEN`. Rotate
all three at their providers, then blank the cell. Rotating is the step that
matters: the values are in shell history and in a transcript, so blanking
alone leaves them valid.

Checking without printing them:

    cd ~/Desktop/jigglypuff-code && grep -c "MODAL_TOKEN_SECRET" \
      class2/inside-vllm-anatomy-of-a-high-throughput-llm-inference-system.ipynb

This is not on the GPU path, so it does not block the run. It is here because
it is the one item in this runbook with a cost that does not stop when the
instance does.

### 0.3 Write the connection file

**[laptop]**

`ssh.sh` and `sync_to_lambda.sh` both read `$ROOT/.env`, where `$ROOT` is now
the repository root. So the file is `~/Desktop/tinyharness-lab/.env`, not
`cluster/.env`: that was its home while those scripts resolved `$ROOT` to
`cluster/`, which is the same class 6 inheritance the three path fixes
removed. Git ignores it either way.

The file does not exist yet. This step creates it. Leave `LAMBDA` as the
placeholder for now and fill the address in at phase 1.1, once the instance
has one.

`.env` sits at the repository root, and git ignores it. The variable is
`LAMBDA`, not `LAMBDA_HOST`: that is the name `ssh.sh` and
`sync_to_lambda.sh` both test for, and a misspelt one makes them exit with
"Set LAMBDA and LAMBDA_SSH_KEY in .env".

    cd ~/Desktop/tinyharness-lab
    cat > .env <<'EOF'
    LAMBDA_SSH_KEY=/Users/aashidutt/.ssh/ABI-COURSE.pem
    LAMBDA=ubuntu@PUT_THE_IP_HERE
    LAMBDA_CLOUD_API_KEY=
    LAMBDA_INSTANCE_ID=
    EOF
    chmod 600 .env

### 0.4 Confirm the laptop side still passes

**[laptop]**

    cd ~/Desktop/tinyharness-lab && python3 -m pytest tests/ -q

Expect `418 passed, 1 skipped`. If anything fails, stop. Do not rent a GPU
to debug the laptop.

---

## Phase 1 - rent, and start the guard first (box, 10 minutes, your hands)

### 1.1 Settle which SSH key Lambda knows

**[laptop]**

There are two candidates on this laptop and they are different keys. Only
the one registered in Lambda will let you in, and `.env` must point at that
one. Compare these fingerprints against Lambda's **SSH keys** page:

    ssh-keygen -lf ~/.ssh/ABI-COURSE.pem
    ssh-keygen -lf ~/.ssh/id_ed25519_lambda

| key | fingerprint |
|---|---|
| `ABI-COURSE.pem` | `SHA256:17SMXdxRdeDLGQ0LJwvv/hMWehTB1EYNlyBBPt/Ghjg` |
| `id_ed25519_lambda` | `SHA256:6Zefgc/Ituzi0CvU4R/EMu9O7NIfXOQsW8oAeFD6LD4` |

Neither registered? Register one, following `class5/README.md` steps 1 and 2
in the course repository. The public line to paste comes from:

    ssh-keygen -y -f ~/.ssh/ABI-COURSE.pem

Then set `LAMBDA_SSH_KEY` in `.env` to whichever one Lambda lists. Both are
already mode 0600, which `ssh` requires.

**Or let Lambda generate one at launch.** The console offers this, and it
downloads a `.pem` once - there is no second chance to download it, and
Lambda cannot show it again. Three things to do with it, in order:

    mv ~/Downloads/THE_NEW_KEY.pem ~/.ssh/
    chmod 600 ~/.ssh/THE_NEW_KEY.pem
    ssh-keygen -lf ~/.ssh/THE_NEW_KEY.pem

A browser download arrives mode 0644 and `ssh` refuses a private key that
other local users can read, with `UNPROTECTED PRIVATE KEY FILE` - the first
failure anyone hits on this path. `~/.ssh/` rather than a repository folder
is deliberate: both repositories ignore `*.pem` now, but a key that never
sits in a working tree cannot be committed by a future `git add -A` in a
repository that does not.

Then point `.env` at it:

    cd ~/Desktop/tinyharness-lab
    sed -i '' 's|^LAMBDA_SSH_KEY=.*|LAMBDA_SSH_KEY='"$HOME"'/.ssh/THE_NEW_KEY.pem|' .env

### 1.2 Launch the instance

**[your hands, in the provider console]**

From `class5/README.md` in the course repository, which is the authority on
these choices:

1. **Instances** then **Launch instance**.
2. **GPU: 1x A6000.** `DESIGN.md`'s whole capacity argument is about that
   card: 48 GB, about 768 GB/s, compute capability 8.6, bf16 and no FP8. A
   different card is a different experiment, and the run has to say so.
3. **Base image: Lambda Stack 24.04** or **22.04**, labelled **Lambda
   Stack 2** in some consoles. It carries the NVIDIA driver, CUDA and
   Python. **Do not pick plain Ubuntu Server**, which carries none of them
   and turns bring-up into a driver installation on a running meter.
4. **Filesystem: do not attach.** Persistent storage is billed separately,
   per GB per month, and nothing here needs to outlive the instance: the
   artefacts come down over rsync in phase 6.1.
5. **Firewall: inbound SSH on port 22 only.** Ports 8000, 8001 and 8080 do
   not go to the internet. `cluster/scripts/ssh.sh` already forwards all
   three to the laptop over the SSH tunnel, which is both safer and less to
   configure.
6. **SSH key:** select the one from step 1.1.
7. **Launch**, and wait for **Running**. You are not billed while the status
   reads Booting.
8. Copy the public IP.

### 1.3 Put the address in .env

**[laptop]**

`LAMBDA` is the name both scripts test for, and it is passed straight to
`ssh`, so it needs the `ubuntu@` prefix:

    cd ~/Desktop/tinyharness-lab
    sed -i '' 's|^LAMBDA=.*|LAMBDA=ubuntu@THE_IP|' .env
    grep LAMBDA= .env

### 1.4 Read the real price

**[your hands, in the provider console]**

Read the hourly rate off the console. `budget_guard.sh` assumes `1.09`, and
that assumption was wrong once already: it held `2.18`, a two-GPU price,
applied to a one-GPU run.

### 1.5 Open the shell

**[laptop]**

    cd ~/Desktop/tinyharness-lab && bash cluster/scripts/ssh.sh

### 1.6 Start the budget guard before anything else

**[box]**

On the box, in its own terminal. Replace the rate with the one you just read.

    export LAMBDA_CLOUD_API_KEY=... LAMBDA_INSTANCE_ID=...
    bash cluster/scripts/budget_guard.sh --rate 1.09 --cap 30

It prints a spend line on each tick and terminates the instance at the cap.
Starting it after the work, or not at all, is how a forgotten instance costs
more than the whole experiment.

**The API key is required, not optional.** A terminate call to the provider
is the only thing that stops the spend. Lambda bills an instance until it is
terminated in the dashboard or through the API, and its documentation warns
by name against `sudo shutdown -h now`: the instance enters Alert status and
billing continues. Nothing the guard can do from inside the box helps. It
used to attempt that shutdown, which gave the worst of both - the box
unreachable, so nobody could log in and fix it, and the meter still running.
It now refuses and tells you to terminate by hand.

Get the key from the Lambda dashboard under API keys. The instance id is on
the instance's own page, and also comes back from:

    curl -u "$LAMBDA_CLOUD_API_KEY:" https://cloud.lambdalabs.com/api/v1/instances

Check the arithmetic before trusting the guard with the cap. This bills
nothing and starts nothing:

    bash cluster/scripts/budget_guard.sh --once --dry-run \
      --rate 1.09 --cap 30 --started-at "$(date +%s)"

`--started-at` is not optional either: without it the guard refuses rather
than assume when the meter started, because a guard that guesses what has
been spent is worse than none. For the real run, pass the second the
instance began billing, not the second you started the guard.

Keeping them in `.env` instead of exporting them by hand means
`sync_to_lambda.sh` will not carry them to the box, since it excludes
`.env` - so set them in the box shell as above, or source the file there.

---

## Phase 2 - bring-up (box, 1 to 2 hours)

### 2.1 Copy the repository up

**[laptop]**
and `notebook/` included. It used to copy `cluster/` alone, inherited from
the class 6 lab where that directory was the whole project; the gateway would
then not have been on the box at all.

    cd ~/Desktop/tinyharness-lab && bash cluster/scripts/sync_to_lambda.sh

### 2.2 Environment and dependencies

**[box]**

    bash cluster/scripts/lambda_setup.sh

On Lambda Stack the driver, CUDA and Python are already there, so this only
builds the virtual environment at the repository root and installs
`requirements.txt` and vLLM. Note that it installs `vllm>=0.28`, which is
unpinned on purpose: there is no way to know the right version before seeing
the box. What makes that safe is that `pins.toml` demands `engine.version`
before any run, and step 3.2 fills it from `vllm --version` on the engine
that actually ran. Install unpinned, record exactly. On
plain Ubuntu Server it would fail, which is why step 1.2 says not to pick it.

Look for the GPU line naming an A6000 with 49140 MiB. A different card means
every capacity figure in `DESIGN.md` is about different hardware, and the run
must say so.

If `nvidia-smi` is missing or reports no GPU, do not try to repair it with
`apt install`. The instance is CPU-only or on the wrong image. Terminate it
and launch again from step 1.2 - that is cheaper than debugging it, and the
course `class5/README.md` says the same.

### 2.3 Launch one worker with defaults, only to measure

**[box]**

Two workers at 0.425 each is the experiment. This first launch is at the
default so the engine reports what one process actually gets.

    .venv/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 \
      --host 127.0.0.1 --port 8000 \
      --max-model-len 8192 --dtype bfloat16 \
      --enable-prefix-caching --gpu-memory-utilization 0.425

In the log, find:

    GPU KV cache size: N tokens

That `N` is the only honest capacity figure. `control.capacity` predicts
165,324 across two workers; if the engine disagrees, the engine is right and
the prediction gets recorded as wrong.

### 2.4 Start the second worker

**[box]**

In another terminal, same flags, `--port 8001`. Both must be up together
before calibration, because the second process on a shared card may be left
with a smaller pool.

### 2.5 Check what the engine actually supports

**[box]**

    python cluster/scripts/verify_engine_capabilities.py --engine http://127.0.0.1:8000

This probes rather than assumes. A gate resting on a capability the engine
lacks looks like it is working while measuring nothing.

---

## Phase 3 - calibration (box, 30 to 40 minutes)

### 3.1 Derive the profiles from the measured pool

**[box]**

    python cluster/scripts/calibrate_pins.py \
      --engine http://127.0.0.1:8000 --engine http://127.0.0.1:8001 \
      --seats 32 --print

Read the derivation. It uses the **smaller** of the two pools and says so.
When it looks right:

    python cluster/scripts/calibrate_pins.py \
      --engine http://127.0.0.1:8000 --engine http://127.0.0.1:8001 \
      --seats 32 --write

### 3.2 Fill the pins by hand

**[box]**

`calibrate_pins.py` prints the list and where each value comes from. Blank
means unpinned, deliberately: a plausible default would pass a glance and pin
nothing. Then:

    python -c "from app.harness.pins import require; require()"

Silence means pinned. An exception names the field that is still missing.

### 3.3 Fit the timing

**[box]**

    python cluster/scripts/measure_calibration.py \
      --engine http://127.0.0.1:8000 --profile normal --repeats 3

This fits prefill rate, inter-token latency and queueing from measurement, so
every threshold can be traced to a number rather than a guess.

### 3.4 Relaunch both workers through the launcher

**[box]**

Kill the two default-launched workers first. The launcher refuses any value
it cannot resolve from the pins and the profile, which is what stops a
"constrained" run from quietly being a normal one.

    python cluster/scripts/launch_engine.py \
      --engine cluster/engines/vllm-gpu0.yaml --profile normal --print

Review the command, then drop `--print` to run it. Repeat for `vllm-gpu1.yaml`.

### 3.5 Prove the override was honoured

**[box]**

    python cluster/scripts/verify_engine_capabilities.py \
      --engine http://127.0.0.1:8000 --expect-blocks <kv_blocks from the profile>

vLLM can ignore `--num-gpu-blocks-override`. If it did, the profile is a
label and not a configuration, and the run must not be reported as
constrained.

---

## Phase 4 - the gateway and the recorder (box, 10 minutes)

### 4.1 Start the gateway

**[box]**

    PREFILL_URLS=http://127.0.0.1:8000,http://127.0.0.1:8001 \
    DECODE_URLS=http://127.0.0.1:8000,http://127.0.0.1:8001 \
    LOCAL_MODEL=Qwen/Qwen3-4B-Instruct-2507 \
    ORCH_SEATS=32 ORCH_MAX_MODEL_LEN=8192 \
    ORCH_TENANT_TOKENS_PER_MIN=400000 \
    ORCH_JOIN_LOG=results/join-normal-baseline.jsonl \
    SERVE_PORT=8080 python -m control.gateway.serve

`ORCH_TENANT_TOKENS_PER_MIN` must not be the first limiter. If
`rate_limit_error` dominates the refusals, the run measured the bucket and
not the GPU, and `analyse` will say so.

### 4.2 Confirm both workers are seen

**[box]**

    curl -s http://127.0.0.1:8080/metrics | grep -E "orch_replica_healthy|orch_kv_free"

Two healthy replicas. One means the fleet is half the size the run claims.

### 4.3 Start the scrape recorder

**[box]**

In its own terminal, for the whole run:

    python cluster/scripts/scrape_loop.py \
      --engine http://127.0.0.1:8000 --gateway http://127.0.0.1:8080 \
      --interval 5 --duration 0 --label run

This writes the scrapes as JSONL, so the record survives the instance being
terminated. The class 5 Prometheus volume was nearly lost; this is the
answer to that.

---

## Phase 5 - the runs (box, 3.5 to 4.5 hours)

**One fresh gateway per phase.** Token buckets are per minute and per tenant,
so phases sharing a process spend each other's budget and the later ones read
as refusals the load did not cause. Restart the gateway from 4.1, changing
`ORCH_JOIN_LOG`, between every run below.

### 5.1 The 5-agent baseline, three repeats per profile

**[box]**

Required: "overloaded" and the `p99_spread` target are both *defined*
relative to this, so it is not optional.

    python -m app.loadrunner --url http://127.0.0.1:8080 \
      --swarms 1 --turns 150 --mode open --rate-per-agent 0.5 \
      --mix agent --out results/base-normal-r1.jsonl

150 turns at 0.5 a second is 300 seconds, which is the steady five minutes
the rules in `DESIGN.md` require. 30 would have been one minute, and the
overload condition is defined over five.

Repeat with `r2`, `r3`. Then switch the profile (phase 3.4) and repeat for
`constrained` and `severe`.

### 5.2 Freeze the thresholds

**[box]**

Compute the `p99_spread` target from the baseline now, before any 25-agent
run, and write it into `DESIGN.md`. A threshold chosen after seeing the
result is not a prediction.

### 5.3 The 25-agent arms

**[box]**

Five swarms of five agents, controls on and off, three repeats, every
profile.

    python -m app.loadrunner --url http://127.0.0.1:8080 \
      --swarms 5 --turns 150 --mode open --rate-per-agent 0.5 \
      --mix agent --out results/arm-normal-on-r1.jsonl

For the other two arms, restart the gateway with `ORCH_CONTROLS` set, and
change `ORCH_JOIN_LOG` to match. The arm is written onto every join-log row,
so a file cannot be read as the wrong one.

| `ORCH_CONTROLS` | Admission and seat queue | Placement | What it isolates |
|---|---|---|---|
| `off` | none | round robin | a plain reverse proxy: what the plane must beat |
| `admit` | yes | round robin | what admission alone buys |
| `on` (default) | yes | prefix-aware | the whole plane |

Three arms rather than two, because with admission and placement both on and
both off a win could come from either and the artefact would not say which.
`over_model_len` is still refused at `off`: it is not a control, since the
engine refuses it too, and letting it through would measure the engine's
error path instead of the absence of a plane.

### 5.4 Check the overload condition

**[box]**

    python -m control.observability.analyse results/arm-normal-off-r1.jsonl

Overloaded means **both**: live-user p95 at least twice its 5-agent value,
**and** vLLM reporting waiting requests in at least half the scrapes. If 25
agents fail it, add two swarms at a time up to 45, and report the count used.

---

## Phase 6 - analysis (box then laptop, 20 minutes)

### 6.1 Bring the artefacts down

**[laptop]**

From the laptop:

    cd ~/Desktop/tinyharness-lab
    set -a && source .env && set +a
    rsync -av -e "ssh -i $LAMBDA_SSH_KEY" "$LAMBDA":~/tinyharness-lab/results/ results/

Read the key and the host from `.env` rather than typing either. They are
already correct there, and a second copy of a path in a runbook is a second
thing to update when the key moves - which is exactly what went wrong here.

### 6.2 Read every run

**[laptop]**

    cd ~/Desktop/tinyharness-lab
    for f in results/arm-*.jsonl; do echo "## $f"; python3 -m control.observability.analyse "$f"; done

Show all three repeats and their range, never the mean alone. Where two
settings' ranges overlap, the honest statement is that no difference was
shown.

### 6.3 Execute the notebook

**[laptop]**

    cd ~/Desktop/tinyharness-lab/notebook && python3 -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('part5.ipynb',as_version=4); NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':'.'}}).execute(); nbformat.write(nb,'part5.ipynb')"

---

## Phase 7 - tear down (your hands, 2 minutes)

### 7.1 Confirm the artefacts are down

**[laptop]**

    cd ~/Desktop/tinyharness-lab && ls -la results/ \
      && python3 -m control.observability.analyse results/arm-normal-on-r1.jsonl | head -5

### 7.2 Terminate the instance

**[your hands, in the provider console]**

In the provider console, by hand. Do not leave this to the budget guard: the
guard is the backstop for a run that overruns, not the plan. The instance
bills while it exists, idle included.

### 7.3 Record what the run did not show

**[laptop]**

In `DESIGN.md`, under its own heading. Null results, failed policies and
unexpected findings go in as they happened.
