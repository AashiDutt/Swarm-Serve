"""GPU readings for Prometheus, from nvidia-smi, on 127.0.0.1:9400.

For a box where Docker has no NVIDIA runtime, so the DCGM exporter cannot
start. It uses DCGM's metric names, because the dashboard reads those. The
source is nvidia-smi and not DCGM.

    python3 cluster/monitoring/gpu_exporter.py
"""

from __future__ import annotations

import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FIELDS = {
    "utilization.gpu": "DCGM_FI_DEV_GPU_UTIL",
    "memory.used": "DCGM_FI_DEV_FB_USED",
    "memory.free": "DCGM_FI_DEV_FB_FREE",
    "power.draw": "DCGM_FI_DEV_POWER_USAGE",
    "temperature.gpu": "DCGM_FI_DEV_GPU_TEMP",
}


def page(csv: str) -> str:
    lines = []
    for gpu, row in enumerate(csv.strip().splitlines()):
        for name, value in zip(FIELDS.values(), row.split(",")):
            try:
                lines.append(f'{name}{{gpu="{gpu}",source="nvidia-smi"}} {float(value)}')
            except ValueError:
                continue            # "[N/A]": leave a gap, not a zero
    return "\n".join(lines) + "\n"


class Page(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        try:
            body = page(subprocess.run(
                ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4, check=True).stdout).encode()
        except (OSError, subprocess.SubprocessError):
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 9400), Page).serve_forever()
