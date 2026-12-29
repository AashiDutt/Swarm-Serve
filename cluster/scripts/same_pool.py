"""Use the KV pools of the first GPU session again, if this card is the same.

    python cluster/scripts/same_pool.py       # on the box, after `box.sh pin`

`pin` measures this card. The pool of a profile is a part of that measurement,
so a small difference would give new runs another pool than the 15 old ones.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.harness import pins  # noqa: E402

OLD = ROOT / "cluster/session1"
CARD_MIB = 46_068


def differences(card_mib: int, new_pins: Path, new_profiles: Path) -> list[str]:
    old, new = pins.read(OLD / "pins.toml"), pins.read(new_pins)
    out = [] if card_mib == CARD_MIB else [f"the card has {card_mib} MiB, the old one had {CARD_MIB}"]
    for section, key in (("engine", "version"), ("model", "repo"), ("model", "revision"),
                         ("model", "precision"), ("model", "max_model_len"), ("tokenizer", "revision")):
        if old[section][key] != new[section][key]:
            out.append(f"{section}.{key} is {new[section][key]!r}, it was {old[section][key]!r}")
    was, now = (pins.profiles(p)["normal"].kv_blocks for p in (OLD / "profiles.toml", new_profiles))
    if now < was:
        out.append(f"the full pool has {now} blocks here, and the old profile needs {was}")
    return out


def main() -> int:
    card = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.split()[0])
    found = differences(card, pins.PINS, pins.PROFILES)
    if found:
        print("NOT the same setup. The new runs cannot be compared with the 15 old ones:\n  "
              + "\n  ".join(found), file=sys.stderr)
        return 1
    shutil.copy(OLD / "profiles.toml", pins.PROFILES)
    print("The same card, model and engine. The KV pools of the first session are set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
