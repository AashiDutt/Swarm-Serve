# Runbook

Run the steps in order. **[laptop]** is a terminal on the Mac. **[box]** is the
rented GPU instance. **[console]** is the Lambda web page.

This is the **second GPU session**. The first one (15 runs, 2026-12-28) is done, and
its results stay as they are. This session has two parts:

| Part | What it runs | Planned time |
|---|---|---|
| Setup | Machine, vLLM, model, measurement | 45 min |
| A | Smoke test, each admission rule, 5 follow-up runs, load steps, queue order, restarts, the 8 V2 runs | 3.5 to 4 h |
| B | k3s and HAMi, then 5 short runs | 1 to 1.5 h |
| Copy | Results and dashboards to the laptop | 15 min |

That is 5.5 to 6.5 hours, or $6 to $7 at $1.09 an hour. These are estimates.
Part B is the one to leave out if the time is short.

## 0. Rehearse on the laptop

**0.1 [laptop]** The smoke test on fake engines takes 10 seconds. All tests take about 3 minutes.

    cd swarmserve        # your clone of this repository
    make smoke-stub
    make test
    make alerts

`make alerts` needs Docker.

## 1. Get the GPU

**1.1 [laptop]** Print your public key.

    ssh-keygen -y -f ~/.ssh/YOUR_KEY.pem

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

    cd swarmserve        # your clone of this repository
    sed -i '' 's|^LAMBDA=.*|LAMBDA=ubuntu@THE_IP|' .env

## 2. Set up the box

**2.1 [laptop]** Copy the project to the box.

    bash cluster/scripts/sync_to_lambda.sh

**2.2 [laptop]** Open a shell on the box. All **[box]** steps use this shell.

    bash cluster/scripts/ssh.sh

**2.3 [box]** Start the budget guard. Paste the API key at the blank prompt and
press Enter. The key does not show.

    read -rs LAMBDA_CLOUD_API_KEY && export LAMBDA_CLOUD_API_KEY
    nohup bash cluster/scripts/budget_guard.sh --rate 1.09 --cap 12 --started-at "$(date -d "$(uptime -s)" +%s)" > ~/guard.log 2>&1 &
    sleep 5; cat ~/guard.log

You must see `key accepted`. If the console shows another price, change
`--rate`. At $12 (11 hours) the guard terminates the instance, and all data on it is lost.

**2.4 [box]** Install vLLM. About 10 minutes.

    bash cluster/scripts/lambda_setup.sh

You must see an A6000, `cuda True` and `vllm 0.36.0`.

**2.5 [box]** Open a session that survives a lost connection.

    tmux new -s run

To leave it: Ctrl-b, then d. To return: `tmux attach -t run`.

**2.6 [box]** Measure the memory pool and record the versions. The first time
also downloads the model (about 8 GB).

    bash cluster/scripts/box.sh pin

The last lines must say `The same card, model and engine`. The KV pools of the
first session are then set. If it says `NOT the same setup`, stop: the new runs
could not be compared with the 15 old ones.

## 3. Part A

**3.1 [box]** Start the dashboards first. The alerts need Prometheus from the start.

    sudo docker compose -f cluster/monitoring/docker-compose.yml --profile gpu up -d

To see them, open a second terminal on the **[laptop]**, then
http://127.0.0.1:3000 for the dashboards and http://127.0.0.1:9090/alerts.

    source .env && ssh -i "$LAMBDA_SSH_KEY" -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 "$LAMBDA"

If Docker does not work on the box, go on without it. Every run also saves all
the metrics pages. Only the alerts are then missing.

**3.2 [box]** Run all of part A. It needs nobody beside it.

    bash cluster/scripts/box.sh a

| Step | Files in | Time |
|---|---|---|
| Smoke test. It stops everything if it fails | `results/smoke` | 5 min |
| A1 Each guardrail and admission rule | `results/rules` | 20 min |
| A2, A4 Runs 21 to 25 | `results/followup-runs` | 40 min |
| A3 Long prompts beside live answers, load in steps | `results/followup` | 12 min |
| A5 Queue order, ten restarts | `results/followup` | 15 min |
| A7 A worker returns, with and without slow start | `results/followup` | 12 min |
| V2 Trial, then S1 to S8 | `results/v2` | 65 to 95 min |

If it stops, give the same command again. Finished parts are kept. A line with
`!!` names a part that failed, and the other parts still run.

**3.3 [box]** Optional: Locust, while no run is active. One shell for each command.

    bash cluster/scripts/box.sh serve constrained
    mkdir -p results/locust && pip install -q -r requirements-load.txt
    python -m locust -f app/locustfile.py --web-host 127.0.0.1 --autostart -u 40 -r 4 -t 5m \
      --html results/locust/run.html --csv results/locust/run

Set `ORCH_TTFT_TARGET_S` and `ORCH_PREFILL_TOKENS_PER_S` in the first shell to
the values of the runs, or the gateway uses its own.

On the **[laptop]**, then http://127.0.0.1:8089.

    source .env && ssh -i "$LAMBDA_SSH_KEY" -N -L 8089:127.0.0.1:8089 "$LAMBDA"

**3.4 [laptop]** Copy the results now, before part B changes the machine: step 4.1.

## 3B. Part B: HAMi

**3B.1 [box]** Install k3s and HAMi. This downloads k3s, helm, HAMi and the vLLM
image (10 GB).

    bash cluster/hami/install.sh

**3B.2 [box]** Run H1, H3, H2, H3, H1.

    bash cluster/scripts/box.sh b

Look at `results/hami/hami.md`. In H2 and H3 each worker must see 20,610 MiB. If
it sees 46,068 MiB, the limit is not active, and the result says nothing about HAMi.

## 4. Save the results, then stop the bill

**4.1 [laptop]** Copy the results and check that the archive is whole. Do it
after part A, and again after part B.

    cd swarmserve && source .env && mkdir -p results
    scp -i "$LAMBDA_SSH_KEY" "${LAMBDA}:swarmserve/results/session2.tar.gz" results/
    tar -xzf results/session2.tar.gz -C results && ls results

You must see `smoke`, `rules`, `followup-runs`, `followup`, `v2` and, after part
B, `hami`. `results/capstone` is the first session, and nothing changes it.

**4.2 Save the dashboards.** Do this only after all runs end, because it stops
Prometheus for a moment.

    # box
    sudo bash cluster/monitoring/charts.sh save
    # laptop
    scp -i "$LAMBDA_SSH_KEY" "${LAMBDA}:swarmserve/results/charts.tar.gz" results/charts-session2.tar.gz
    bash cluster/monitoring/charts.sh close
    CHARTS=charts-session2.tar.gz bash cluster/monitoring/charts.sh open

Open http://127.0.0.1:3000 and set the time range to the time of the run. Check
that the charts have data before 4.3. `close` stops the local dashboards and
keeps the files. The charts of the first session are still in `results/charts.tar.gz`. Docker must run on the laptop.

**4.3 [console]** **Terminate** the instance. Do this only after 4.1 and 4.2. A
shutdown from inside the box does not stop the bill.

## 5. Read the results

**5.1 [laptop]** Run the notebook again. Section 13 reads all the new files.

    python3 -m nbconvert --to notebook --execute --inplace notebook/part5_queue.ipynb

Record null results in `DESIGN.md`. S6 and S8 against S2 and S7 decide the V2
claim, with the rule in `docs/SESSION2_PLAN.md` section 6.

## If something fails

| Problem | Action |
|---|---|
| `Permission denied (publickey)` | The instance has a different key. Launch again with the key from 1.1 |
| `nvidia-smi` not found | Wrong image. Terminate and launch again |
| `torch cannot see the GPU` | The driver is older than this vLLM needs. Try `VLLM_VERSION=0.31.0 bash cluster/scripts/lambda_setup.sh` |
| A worker does not start | Read `logs/engine-0.log` in the folder of that part, or `logs/engine-0.log` during `pin` |
| `something already answers on ...` | An older worker still runs. `bash cluster/scripts/box.sh stop`, then try again |
| One run says `FAILED` | Read its `error.txt`. The other runs go on. The same command tries it again |
| A HAMi worker does not start | `kubectl describe pod engine-0` with `KUBECONFIG=/etc/rancher/k3s/k3s.yaml`. Then leave part B out. It is not needed for the submission |
| Remove k3s | `bash cluster/hami/install.sh remove` |
