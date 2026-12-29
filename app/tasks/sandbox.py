"""Running a repository's tests when a model wrote part of the code.

What holds everywhere: a clean environment with no credentials, a wall-clock
limit, CPU, memory, file-size and process limits, and the whole process group
killed at the end. What depends on the machine is the network block, so it is
probed once and `isolation()` says which one is in force. A result records it
and does not assume it.
"""

from __future__ import annotations

import functools
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path

TIMEOUT_S = 30.0
CPU_S = 20
MEMORY_BYTES = 2 * 1024**3
FILE_BYTES = 10 * 1024**2

#: Writes only under the work tree and the system's scratch space.
_SEATBELT = (
    '(version 1)(allow default)(deny network*)(deny file-write*)'
    '(allow file-write* (subpath "{tree}") (subpath "/dev"))'
)


def _limits() -> None:
    os.setsid()
    for what, value in (
        (resource.RLIMIT_CPU, CPU_S),
        (resource.RLIMIT_FSIZE, FILE_BYTES),
        (resource.RLIMIT_AS, MEMORY_BYTES),
        (resource.RLIMIT_CORE, 0),
    ):
        try:
            resource.setrlimit(what, (value, value))
        except (ValueError, OSError):
            pass            # macOS does not enforce RLIMIT_AS


@functools.cache
def _wrapper() -> tuple[str, tuple[str, ...]]:
    """(name, command prefix) of the first network block that works here."""
    ids = (str(os.getuid()), str(os.getgid()))
    candidates = [
        ("seatbelt", ("sandbox-exec", "-p", _SEATBELT)),
        ("user namespace", ("unshare", "--user", "--map-current-user", "--net")),
        # Ubuntu 24.04 blocks the line above. The box has password-less sudo;
        # setpriv drops root again before any model-written code runs.
        ("network namespace", (
            "sudo", "-n", "unshare", "--net", "setpriv", "--reuid", ids[0], "--regid", ids[1],
            "--clear-groups", "--no-new-privs", "--inh-caps=-all",
        )),
    ]
    for name, prefix in candidates:
        probe = [p.format(tree="/private/tmp") for p in prefix] + ["true"]
        try:
            if subprocess.run(probe, capture_output=True, timeout=10).returncode == 0:
                return name, prefix
        except (OSError, subprocess.TimeoutExpired):
            continue
    return "none: the network is open", ()


def isolation() -> str:
    return _wrapper()[0]


def run_pytest(
    target: Path, worktree: Path, timeout_s: float = TIMEOUT_S, *, every_failure: bool = False,
) -> tuple[bool, str]:
    """(passed, the last lines of output). Stops at the first failure, unless
    `every_failure`."""
    worktree = Path(worktree).resolve()
    prefix = [p.format(tree=worktree) for p in _wrapper()[1]]
    env = {
        "PYTHONPATH": str(worktree), "PATH": "/usr/bin:/bin", "HOME": str(worktree),
        "TMPDIR": str(worktree), "PYTHONDONTWRITEBYTECODE": "1",
    }
    # `env -i` again inside: sudo resets the environment it is given.
    # The inner `timeout` is for Linux: sudo gives its child a new process
    # group, which the kill below cannot reach.
    inner = ["/usr/bin/timeout", "-s", "KILL", f"{timeout_s:g}"] if sys.platform == "linux" else []
    command = [
        *prefix, *inner, "/usr/bin/env", "-i", *(f"{k}={v}" for k, v in env.items()),
        sys.executable, "-m", "pytest", str(Path(target).resolve()),
        "-q", *(["--continue-on-collection-errors"] if every_failure else ["-x"]), "--tb=short", "--no-header", "-p", "no:cacheprovider",
        "--rootdir", str(worktree),
    ]
    proc = subprocess.Popen(
        command, cwd=worktree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", preexec_fn=_limits,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill(proc)
        return False, f"timed out after {timeout_s:g}s"
    finally:
        _kill(proc)
    return proc.returncode == 0, out.strip()


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    if proc.poll() is None:
        proc.kill()
        proc.wait()
