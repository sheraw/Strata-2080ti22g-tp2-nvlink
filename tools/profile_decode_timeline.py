#!/usr/bin/env python3
"""Capture an actual streamed desktop decode with Nsight Systems following the service's engine child."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from ab_q6_projection import CONFIG, CLIENT, LAUNCHER, ROOT, status

BASE = "http://127.0.0.1:8095"


def set_memlock():
    # Make child processes inherit a 32 GiB cap so --ple-io ram can mlock the table.
    resource = 32 << 30
    subprocess.run(["pkexec", "--disable-internal-agent", "/usr/bin/prlimit", "--pid", str(os.getpid()),
                    f"--memlock={resource}:{resource}"], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = a.out.resolve() if a.out else ROOT / "diagnostics" / f"nsys-desktop-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads(CONFIG.read_text())
    if original.get("layer_split") != "24" or original.get("gpu") != [0, 1]:
        raise RuntimeError("Expected current fixed two-card 24/24 configuration")
    current_moe = (original.get("env") or {}).get("STRATA_SM75_MOE_FUSED") == "1"
    if not current_moe:
        raise RuntimeError("Production engine config is not the current MoE experiment")
    if status()["activity"]["in_flight"]:
        raise RuntimeError("Production request is in flight")
    original_bytes = CONFIG.read_bytes()
    # Profile the exact engine and environment the user is currently testing; do not change the model configuration.
    profile_config = {**original, "log": str(out / "engine.log")}
    diag_path = out / "config.json"
    diag_path.write_text(json.dumps(profile_config, indent=2))
    restore_env = dict(os.environ, ENGINE=original["exe"], PLE_LOCK="0",
                       USER_ARGS=" ".join(original["user_args"]),
                       EXTRA_ENV=",".join(f"{k}={v}" for k, v in original.get("env", {}).items()))
    nsys = "/usr/local/cuda-13.2/bin/nsys"
    proc = None
    subprocess.run([LAUNCHER, "stop"], check=True)
    try:
        set_memlock()
        command = [nsys, "profile", "--force-overwrite=true", "--output", str(out / "decode.nsys-rep"),
                   "--trace=cuda,osrt", "--cuda-graph-trace=node", "--cuda-event-trace=false",
                   "--sample=none", "--cpuctxsw=none", "--trace-fork-before-exec=true", "--stats=false",
                   "--wait=all", sys.executable, "terminal/serve/server.py", "--engine", "strata",
                   "--config", str(diag_path), "--host", "127.0.0.1", "--port", "8095", "--parallel", "1"]
        with (out / "nsys-console.log").open("w") as capture:
            proc = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(), stdout=capture,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 720
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Nsight/server exited early ({proc.returncode})")
            try:
                st = status()
                if st.get("loaded") and st.get("activity", {}).get("in_flight", 0) == 0:
                    break
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(2)
        else:
            raise TimeoutError("profiled service failed to become ready")
        with (out / "client.log").open("w") as log:
            env = dict(os.environ, MAX_TOKENS=str(a.tokens), THINKING_BUDGET="0")
            subprocess.run([sys.executable, CLIENT], cwd=Path(CLIENT).parent, env=env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True)
        with urllib.request.urlopen(BASE + "/v1/status", timeout=5) as r:
            st = json.load(r)
        (out / "status.json").write_text(json.dumps(st, indent=2))
        print("captured", out, "timings", st.get("last_timings"), flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        subprocess.run([LAUNCHER, "start"], env=restore_env, check=True)
        if CONFIG.read_bytes() != original_bytes:
            raise RuntimeError("Original launch config changed")
        restored = status()
        print("production restored", restored.get("loaded"), restored.get("activity"), flush=True)


if __name__ == "__main__":
    main()
