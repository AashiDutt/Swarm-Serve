# Runbook

Run the steps in order. **[laptop]** is a terminal on the Mac. **[box]** is the
rented GPU instance. **[console]** is the Lambda web page.

One profile takes about 2 hours and $2 to $3. All three take about 5 hours and
$5 to $6. These are estimates at $1.09 an hour. Nothing has run on a GPU yet.

## 1. Get the GPU

**1.1 [laptop]** Print your public key.

    ssh-keygen -y -f ~/.ssh/ABI-COURSE.pem

**1.2 [console]** Open https://cloud.lambda.ai, then **SSH keys**. If that key
is not there, add it. Under **API keys**, create a key and keep it for step 2.3.

**1.3 [console]** Launch an instance:

| Setting | Value |
|---|---|
| GPU | 1x A6000 (48 GB) |
| Image | Lambda Stack 24.04. Not 22.04: its Python is too old |
| Filesystem | Do not attach |
| Firewall | Inbound SSH (port 22) only |
| SSH key | The key from 1.1 |

Wait for **Running**, then copy the IP address. Billing has started.

**1.4 [laptop]** Set the address. Replace `THE_IP`.

    cd ~/Desktop/tinyharness-lab
    sed -i '' 's|^LAMBDA=.*|LAMBDA=ubuntu@THE_IP|' .env

## 2. Set up the box

**2.1 [laptop]** Copy the project to the box.

    bash cluster/scripts/sync_to_lambda.sh

**2.2 [laptop]** Open a shell on the box. All **[box]** steps use this shell.

    bash cluster/scripts/ssh.sh

**2.3 [box]** Start the budget guard. Paste the API key at the blank prompt and
press Enter. The key does not show.

    read -rs LAMBDA_CLOUD_API_KEY && export LAMBDA_CLOUD_API_KEY
    nohup bash cluster/scripts/budget_guard.sh --rate 1.09 --cap 15 --started-at "$(date -d "$(uptime -s)" +%s)" > ~/guard.log 2>&1 &
    sleep 5; cat ~/guard.log

You must see `key accepted`. If the console shows another price, change
`--rate`. At $15 the guard terminates the instance, and all data on it is lost.

**2.4 [box]** Install vLLM. About 10 minutes.

    bash cluster/scripts/lambda_setup.sh

You must see an A6000, `cuda True` and `vllm 0.36.0`.

**2.5 [box]** Open a session that survives a lost connection.

    tmux new -s run

To leave it: Ctrl-b, then d. To return: `tmux attach -t run`.

**2.6 [box]** Measure the memory pool and record the versions. The first time
also downloads the model (about 8 GB).

    bash cluster/scripts/box.sh pin

## 3. Run the experiment

`constrained` is the main experiment, so do it first.

**3.1 [box]** Start the two vLLM workers.

    bash cluster/scripts/box.sh engines constrained

**3.2 [box]** Do a short trial with 5 agents and then 25 agents.

    bash cluster/scripts/box.sh trial constrained

| What you see | What to do |
|---|---|
| 25-agent p95 is at least 2x the 5-agent p95 | Continue |
| The two are about the same | Use `RATE=0.2 TURNS=60` |
| 5 agents already show `runner late` of seconds | Use `RATE=0.05 TURNS=15` |

Repeat the trial with the new value in front of the command. Use the same
value for every profile.

**3.3 [box]** Do the full set: 12 runs, about 70 minutes.

    bash cluster/scripts/box.sh run constrained

Each of 3 repeats has 5 agents as the baseline, then 25 agents with controls
`off`, `admit` and `on`.

**3.4 [box]** Optional. Repeat for the other two memory sizes.

    bash cluster/scripts/box.sh engines normal && bash cluster/scripts/box.sh run normal
    bash cluster/scripts/box.sh engines severe && bash cluster/scripts/box.sh run severe

## 4. Save the results, then stop the bill

**4.1 [laptop]** In a new terminal, copy the results down.

    cd ~/Desktop/tinyharness-lab && source .env
    for d in results metrics logs; do rsync -av -e "ssh -i $LAMBDA_SSH_KEY" "$LAMBDA:tinyharness-lab/$d/" "$d/"; done
    ls results/load-*.jsonl

You must see 12 files for each profile, plus the 2 trial files.

**4.2 [console]** **Terminate** the instance. Do this only after 4.1. A
shutdown from inside the box does not stop the bill.

## 5. Read the results

**5.1 [laptop]**

    for f in results/load-constrained-*.jsonl; do echo "## $f"; python3 -m control.observability.analyse "$f"; done

**5.2 [laptop]** Open `notebook/part5.ipynb` and run all the cells.

Show all three repeats, not only the mean. If the ranges of two arms overlap,
say that no difference was shown. Record null results in `DESIGN.md`.

`deep` requests (about 1 in 10) are longer than the 8,192-token window. The
gateway refuses them as `over_model_len`, and the report counts them under
`failed`. That is expected.

## If something fails

| Problem | Action |
|---|---|
| `Permission denied (publickey)` | The instance has a different key. Launch again with the key from 1.1 |
| `nvidia-smi` not found | Wrong image. Terminate and launch again |
| `torch cannot see the GPU` | The driver is older than this vLLM needs. Try `VLLM_VERSION=0.31.0 bash cluster/scripts/lambda_setup.sh` |
| A worker does not start | Read `logs/engine-0.log` or `logs/engine-1.log` |
| `results for ... exist` | Put `OVERWRITE=1` in front of the command |
