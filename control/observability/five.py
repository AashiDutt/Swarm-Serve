"""The six dashboards of the experiment, as Grafana JSON.

    python -m control.observability.five        # writes cluster/monitoring/dashboards/

They read four Prometheus jobs: `vllm`, `gateway`, `app` and `dcgm`. Every
metric named here is checked by a test against the page that should export it.
"""

from __future__ import annotations

import json
from pathlib import Path

SOURCE = {"type": "prometheus", "uid": "prometheus"}
DEST = Path(__file__).resolve().parents[2] / "cluster/monitoring/dashboards"


def _rate(metric: str, by: str = "", window: str = "30s") -> str:
    return f"sum{f' by ({by})' if by else ''} (rate({metric}[{window}]))"


def _mean(name: str, by: str = "instance") -> str:
    return f"{_rate(name + '_sum', by)} / {_rate(name + '_count', by)}"


def _p(q: float, name: str, by: str = "") -> str:
    group = f"le, {by}" if by else "le"
    return f"histogram_quantile({q}, sum by ({group}) (rate({name}_bucket[1m])))"


#: title -> [(panel title, unit, [(query, legend)])]
DASHBOARDS: dict[str, tuple[str, list]] = {
    "hardware": ("1. Hardware and capacity", [
        ("GPU busy", "percent", [("DCGM_FI_DEV_GPU_UTIL", "GPU")]),
        ("GPU memory used", "decmbytes", [("DCGM_FI_DEV_FB_USED", "used"),
                                         ("DCGM_FI_DEV_FB_FREE", "free")]),
        ("Power", "watt", [("DCGM_FI_DEV_POWER_USAGE", "GPU")]),
        ("Temperature", "celsius", [("DCGM_FI_DEV_GPU_TEMP", "GPU")]),
        ("KV cache in use, per worker", "percentunit",
         [("vllm:kv_cache_usage_perc", "{{instance}}")]),
        ("KV tokens the gateway has promised", "short",
         [('orch_capacity_reserved_tokens{pod=~"engine.*"}', "waiting for a seat {{pod}}"),
          ('orch_capacity_inflight_tokens{pod=~"engine.*"}', "running {{pod}}"),
          ('orch_replica_kv_capacity_tokens{pool="prefill"}', "pool size {{pod}}")]),
    ]),
    "gateway": ("2. Gateway and admission", [
        ("Requests", "reqps", [(_rate("orch_requests_total"), "arrived"),
                               (_rate("orch_completed_total"), "completed")]),
        ("Refused, by reason", "reqps", [(_rate("orch_shed_total", "reason, code"),
                                          "{{code}} {{reason}}"),
                                         (_rate("orch_guard_rejected_total", "reason"),
                                          "guardrail {{reason}}")]),
        ("Our queue, for each worker", "short",
         [("orch_gateway_queue_depth", "{{pod}}")]),
        ("Why requests wait in our queue", "s",
         [(_rate("orch_gateway_queue_wait_reason_seconds_total", "reason"), "{{reason}}")]),
        ("Seats: in use, and open now (slow start)", "short",
         [("orch_gateway_queue_seats_held", "in use {{pod}}"),
          ("orch_gateway_queue_seats", "open {{pod}}")]),
        ("Mean wait in the queue", "s",
         [(f"{_rate('orch_gateway_queue_wait_seconds_total')} / "
           f"{_rate('orch_gateway_queue_admitted_total')}", "wait")]),
        ("Expired, late and cancelled", "reqps",
         [(_rate("orch_gateway_queue_expired_total"), "expired in the queue"),
          (_rate("orch_deadline_violations_total"), "answered late"),
          (_rate("orch_cancelled_total", "stage"), "cancelled in {{stage}}")]),
        ("Output tokens: asked, held, used", "short",
         [(_rate("orch_output_tokens_total", "kind"), "{{kind}}")]),
        ("Background work refused to protect the latency target", "short",
         [("orch_slo_gate_closed", "gate closed")]),
        ("Requests that outgrew their reservation", "reqps",
         [(_rate("orch_reserve_overrun_total"), "overruns")]),
    ]),
    "routing": ("3. Routing and KV cache", [
        ("Requests sent to each worker", "reqps",
         [(_rate("orch_dispatch_total", "pod, routing"), "{{pod}} {{routing}}")]),
        ("Share sent to a worker that should hold the prefix", "percentunit",
         # The second part reads recordings from before orch_dispatch_all_total. It can pass
         # 100% there, so it is cut at 1.
         [(f"clamp_max({_rate('orch_dispatch_warm_total')} / ({_rate('orch_dispatch_all_total')}"
           f" or {_rate('orch_dispatch_total')}), 1)", "warm")]),
        ("Prefix cache hit rate, from the engine", "percentunit",
         [(f"{_rate('vllm:prefix_cache_hits_total', 'instance')} / "
           f"{_rate('vllm:prefix_cache_queries_total', 'instance')}", "{{instance}}")]),
        ("Prompt tokens: expected in cache, really cached, all", "short",
         [(_rate("orch_prefix_tokens_total", "kind"), "{{kind}}")]),
        ("Ghost tokens: recorded, but the engine had dropped them", "short",
         [(_rate("orch_prefix_ghost_tokens_total"), "ghosts")]),
        ("Preemptions", "reqps", [(_rate("vllm:num_preemptions_total", "instance"),
                                   "{{instance}}")]),
        ("Worker restarts seen", "short", [("orch_worker_restarts_total", "restarts")]),
        ("Overflow: sent, or recorded only", "reqps", [(_rate("orch_overflow_total"), "sent"),
                                                      (_rate("orch_overflow_would_total"),
                                                       "recorded only")]),
    ]),
    "inference": ("4. Inference performance", [
        ("TTFT at the engine", "s",
         [(_p(q, "vllm:time_to_first_token_seconds"), f"p{int(q * 100)}") for q in (.5, .95, .99)]),
        ("Time per output token at the gateway", "s",
         [(_p(q, "orch_tpot_seconds"), f"p{int(q * 100)}") for q in (.5, .95, .99)]),
        ("Time to the last token at the gateway", "s",
         [(_p(q, "orch_ttlc_seconds"), f"p{int(q * 100)}") for q in (.5, .95, .99)]),
        ("Tokens per second", "short",
         [(_rate("vllm:prompt_tokens_total"), "prompt"),
          (_rate("vllm:generation_tokens_total"), "output")]),
        ("Sequences in the engine", "short",
         [("vllm:num_requests_running", "running {{instance}}"),
          ("vllm:num_requests_waiting", "waiting {{instance}}")]),
        ("Live TTFT p95 at the gateway, and its target", "s",
         [("orch_live_ttft_p95_seconds", "p95, last minute"),
          ("orch_ttft_target_seconds", "target")]),
        ("Mean gap between tokens", "s",
         [(_mean("vllm:inter_token_latency_seconds"), "{{instance}}")]),
        ("Where engine time goes", "s",
         [(_mean("vllm:request_queue_time_seconds"), "queue {{instance}}"),
          (_mean("vllm:request_prefill_time_seconds"), "prefill {{instance}}"),
          (_mean("vllm:request_decode_time_seconds"), "decode {{instance}}")]),
    ]),
    "agents": ("5. Agent swarms and tasks", [
        ("Active agents", "short", [("swarm_active_agents", "agents")]),
        ("Tasks finished, by outcome", "short",
         [("sum by (outcome) (swarm_tasks_total)", "{{outcome}}")]),
        ("Share of tasks solved inside the SLO", "percentunit",
         [('sum(swarm_tasks_total{outcome="solved_in_slo"}) / sum(swarm_tasks_total)', "solved")]),
        ("Model calls, by status", "reqps",
         [(_rate("swarm_calls_total", "status"), "{{status}}")]),
        ("Share of tool calls that are valid", "percentunit",
         [('sum(swarm_tool_calls_total{valid="true"}) / sum(swarm_tool_calls_total)', "valid")]),
        ("Tokens per solved task", "short",
         [('sum(swarm_tokens_total) / sum(swarm_tasks_total{outcome="solved_in_slo"})', "tokens")]),
    ]),
    "success": ("6. Success and failures", [
        ("Alerts that fire now", "short",
         [('sum by (alertname) (ALERTS{alertstate="firing"})', "{{alertname}}")]),
        ("Requests by how they end", "reqps",
         [(_rate("orch_completed_total"), "200 answered"),
          (_rate("orch_shed_total", "code"), "{{code}} refused"),
          (_rate("orch_guard_rejected_total"), "400 guardrail"),
          (_rate("orch_cancelled_total"), "499 client left")]),
        ("Failures that are not a refusal", "reqps",
         [('sum by (reason) (rate(orch_shed_total{reason=~"no_eligible_pod|slice_oom|engine_rejected|no_signal"}[30s]))',
           "{{reason}}")]),
        ("Refused to protect the system", "reqps",
         [('sum by (reason) (rate(orch_shed_total{reason!~"no_eligible_pod|slice_oom|engine_rejected|no_signal"}[30s]))',
           "{{reason}}")]),
        ("Workers that answer", "short", [('up{job="vllm"}', "{{instance}}")]),
        ("Answered after the time limit", "reqps",
         [(_rate("orch_deadline_violations_total"), "late")]),
        ("Tasks: solved, wrong, too late", "short",
         [("sum by (outcome) (swarm_tasks_total)", "{{outcome}}")]),
        ("Share of tasks solved, last 5 minutes", "percentunit",
         [('sum(increase(swarm_tasks_total{outcome="solved_in_slo"}[5m])) / sum(increase(swarm_tasks_total[5m]))',
           "solved")]),
    ]),
}


#: The top of a share axis. Without it, Grafana draws an empty panel up to 10,000%.
TOP = {"percentunit": 1, "percent": 100}


def build(name: str) -> dict:
    title, panels = DASHBOARDS[name]
    return {
        "uid": f"capstone-{name}", "title": title, "tags": ["capstone"], "schemaVersion": 39,
        "refresh": "5s", "time": {"from": "now-15m", "to": "now"}, "timezone": "browser",
        "panels": [
            {
                "id": i + 1, "type": "timeseries", "title": label, "datasource": SOURCE,
                "gridPos": {"x": 12 * (i % 2), "y": 8 * (i // 2), "w": 12, "h": 8},
                "fieldConfig": {"defaults": {"unit": unit, "min": 0,
                                             **({"max": TOP[unit]} if unit in TOP else {}),
                                             "custom": {"lineWidth": 2, "fillOpacity": 8}},
                                "overrides": []},
                "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                            "tooltip": {"mode": "multi"}},
                "targets": [{"refId": chr(65 + k), "expr": expr, "legendFormat": legend,
                             "datasource": SOURCE} for k, (expr, legend) in enumerate(queries)],
            }
            for i, (label, unit, queries) in enumerate(panels)
        ],
    }


def write(dest: Path = DEST) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name in DASHBOARDS:
        path = dest / f"{name}.json"
        path.write_text(json.dumps(build(name), indent=2) + "\n")
        out.append(path)
    return out


if __name__ == "__main__":
    for written in write():
        print(written)
