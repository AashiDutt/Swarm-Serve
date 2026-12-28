# Runbook

Run the steps in order. **[laptop]** is a terminal on the Mac. **[box]** is the
rented GPU instance. **[console]** is the Lambda web page.

Plan for 3 to 4 hours, which is about $3.30 to $4.40 at $1.09 an hour. Allow
5 hours. The guard stops everything at $20. These are estimates. Nothing has
run on a GPU yet.

## 0. Rehearse on the laptop

**0.1 [laptop]** All 12 runs and 3 proofs on fake engines, about 10 minutes.
The numbers mean nothing; the point is that every step works.

    cd ~/Desktop/tinyharness-lab
    python3 benchmarks/run_all.py --stub --output results/rehearsal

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
    nohup bash cluster/scripts/budget_guard.sh --rate 1.09 --cap 20 --started-at "$(date -d "$(uptime -s)" +%s)" > ~/guard.log 2>&1 &
    sleep 5; cat ~/guard.log

You must see `key accepted`. If the console shows another price, change
`--rate`. At $20 the guard terminates the instance, and all data on it is lost.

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

**3.1 [box]** Optional: start the dashboards.

    docker compose -f cluster/monitoring/docker-compose.yml --profile gpu up -d

To see them, open a second terminal on the **[laptop]**, then
http://127.0.0.1:3000.

    source .env && ssh -i "$LAMBDA_SSH_KEY" -N -L 3000:127.0.0.1:3000 "$LAMBDA"

If Docker does not work on the box, go on without it. Every run also saves all
the metrics pages and the GPU readings in its own folder.

**3.2 [box]** Do everything: trial, 12 runs, 3 proofs, report.

    bash cluster/scripts/box.sh run

| Stage | What it does | Time |
|---|---|---|
| trial | Finds the load that overloads the GPU, sets the latency target, freezes both | 10 to 20 min |
| runs | The 12 runs in `experiments/capstone.yaml`, 7 minutes each | about 100 min |
| proofs | Cold and warm, overload and overflow, failure and cancel | about 25 min |

If it stops, give the same command again. Finished runs are kept. No new run
starts after 3 hours, so the proofs and the export always have time.

Look at the trial before you leave it alone. If it prints `the overload rule
was NOT met`, stop with Ctrl-C and read `calibration.json` before you pay for the 12 runs.

**3.3 [box]** Optional: the overflow proof uses Modal only if
`OVERFLOW_BASE_URL` is set in this shell. Without it, that one claim reads
`not tested`. The measured runs never overflow.

**3.4 [box]** Optional: show the app. Stop with Ctrl-C.

    bash cluster/scripts/box.sh serve normal

On the **[laptop]**, in two terminals, then open http://localhost:8501.

    source .env && ssh -i "$LAMBDA_SSH_KEY" -N -L 8080:127.0.0.1:8080 "$LAMBDA"
    python3 -m streamlit run ui/app.py

## 4. Save the results, then stop the bill

**4.1 [laptop]** Copy the results and check that the archive is whole.

    cd ~/Desktop/tinyharness-lab && source .env && mkdir -p results
    scp -i "$LAMBDA_SSH_KEY" "${LAMBDA}:tinyharness-lab/results/capstone.tar.gz" results/
    tar -xzf results/capstone.tar.gz -C results && ls results/capstone

You must see 12 `run-` folders, `proofs`, `report.md` and `calibration.json`.

**4.2 Save the dashboards.** Do this only after all runs end, because it stops
Prometheus for a moment.

    # box
    sudo bash cluster/monitoring/charts.sh save
    # laptop
    scp -i "$LAMBDA_SSH_KEY" "${LAMBDA}:tinyharness-lab/results/charts.tar.gz" results/
    bash cluster/monitoring/charts.sh open

Open http://127.0.0.1:3000 and set the time range to the time of the run. Check
that the charts have data before 4.3. `close` stops the local dashboards and
keeps the file. Docker must run on the laptop.

**4.3 [console]** **Terminate** the instance. Do this only after 4.1 and 4.2. A
shutdown from inside the box does not stop the bill.

## 5. Read the results

**5.1 [laptop]** Open `results/capstone/report.md`. To make it again:

    python3 -m benchmarks.report --config experiments/capstone.yaml --output results/capstone

The main arms have two repeats and the others have one. That shows a
direction and never significance. Record null results in `DESIGN.md`.

## If something fails

| Problem | Action |
|---|---|
| `Permission denied (publickey)` | The instance has a different key. Launch again with the key from 1.1 |
| `nvidia-smi` not found | Wrong image. Terminate and launch again |
| `torch cannot see the GPU` | The driver is older than this vLLM needs. Try `VLLM_VERSION=0.31.0 bash cluster/scripts/lambda_setup.sh` |
| A worker does not start | Read `results/capstone/logs/engine-0.log`, or `logs/engine-0.log` during `pin` |
| `something already answers on ...` | An older worker still runs. `bash cluster/scripts/box.sh stop`, then try again |
| One run says `FAILED` | Read its `error.txt`. The other runs go on. The same command tries it again |
