"""Engines and gateway, all controls on, until Ctrl-C. For the UI and by hand.

    python -m benchmarks.serve --stub              # laptop, fake engines
    python -m benchmarks.serve --profile normal    # GPU box
"""

from __future__ import annotations

import argparse
import signal
import time
from pathlib import Path

from benchmarks.stack import GATEWAY, ROOT, Engines, Gateway


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--profile", default="normal", choices=("normal", "constrained", "severe"))
    args = ap.parse_args()
    out: Path = ROOT / "results/serve"
    env = {}
    if not args.stub:
        from app.harness.pins import read, require

        require()
        pin = read()["tokenizer"]
        env = {"ORCH_TOKENIZER": pin["repo"], "ORCH_TOKENIZER_REVISION": pin["revision"]}
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    engines = Engines(out / "logs", stub=args.stub)
    try:
        engines.use({"profile": args.profile, "workers": 2, "prefix_caching": True})
        with Gateway(out, engines.urls, {"controls": "on", "routing": "kv", "reserve": "adaptive",
                                         "queue": "priority"}, **env):
            print(f"gateway on {GATEWAY}. In another terminal: streamlit run ui/app.py")
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        return 0
    finally:
        engines.stop()


if __name__ == "__main__":
    raise SystemExit(main())
