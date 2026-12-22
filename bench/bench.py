#!/usr/bin/env python3
"""
bench.py - reproducible end-to-end LLM benchmark against a local inference server.

Backends
  ollama    Ollama's native API (default, http://127.0.0.1:11434)
  llamacpp  llama.cpp's llama-server native /completion API (http://127.0.0.1:8080)

The same script runs unchanged on Windows, WSL2 and Linux (standard library only),
so results are directly comparable across operating systems. It never installs or
downloads anything: models must already be available to the server.

Examples
  python bench.py --label windows
  python bench.py --models qwen3:4b-instruct --runs 5 --num-gpu 99
  python bench.py --backend llamacpp --host http://127.0.0.1:8080 --models local --label linux-llamacpp

Outputs bench-<label>-<timestamp>.csv and .json in --out-dir (default: next to this script).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

DEFAULT_MODELS = ["qwen3:4b-instruct", "phi4-mini:3.8b", "qwen4-35b-iq2m:latest"]

# Fixed ~600-token prompt so prompt-processing speed is measurable.
PARAGRAPH = ("Operating systems schedule processes, manage virtual memory, and mediate access to "
             "hardware such as GPUs, disks and network interfaces through drivers and system calls. ")
PROMPT = (PARAGRAPH * 25) + "\n\nIn about 200 words, explain how an OS scheduler decides which process runs next."
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 256, "num_ctx": 4096}

CSV_KEYS = ["model", "run", "model_gib", "pct_on_gpu", "prompt_tokens", "gen_tokens", "prompt_tps",
            "gen_tps", "ttft_s", "total_s", "gpu_util_avg", "vram_peak_mib", "gpu_temp_max_c",
            "sm_clock_avg_mhz", "gpu_power_avg_w"]


def api(host: str, path: str, payload: dict | None = None, timeout: float = 1800) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(host + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:  # surface the server's reason, e.g. "prompt exceeds context"
        body = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"{path}: HTTP {e.code}: {body}") from e


def unique_prompt(nonce: str) -> str:
    """A unique first line defeats the server's prompt (KV) cache so every run
    really processes the whole prompt and prompt tok/s stays honest."""
    return f"[run {nonce}]\n" + PROMPT


class GpuSampler(threading.Thread):
    """Samples GPU utilisation, VRAM, temperature, SM clock and power every 0.5 s via nvidia-smi.
    Temperature and clocks matter on this laptop: it throttles after ~1 minute of sustained load
    (docs/benchmarks/llamacpp-experiments-2026-12-19.md), so every result records them."""

    QUERY = "utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw"

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.util: list[float] = []
        self.mem: list[float] = []
        self.temp: list[float] = []
        self.clock: list[float] = []
        self.power: list[float] = []
        self.interval = interval
        self.stop = threading.Event()
        self.ok = shutil.which("nvidia-smi") is not None

    def run(self) -> None:
        while self.ok and not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={self.QUERY}",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.add(out.strip().splitlines()[0])
            except Exception:
                pass
            time.sleep(self.interval)

    def add(self, line: str) -> None:
        """Parse one nvidia-smi CSV line; fields the GPU does not report ('[N/A]') are skipped."""
        for series, raw in zip((self.util, self.mem, self.temp, self.clock, self.power), line.split(",")):
            try:
                series.append(float(raw))
            except ValueError:
                pass

    def stats(self) -> dict:
        avg = lambda xs: round(statistics.mean(xs), 1) if xs else None  # noqa: E731
        return {"gpu_util_avg": avg(self.util), "vram_peak_mib": max(self.mem) if self.mem else None,
                "gpu_temp_max_c": max(self.temp) if self.temp else None,
                "sm_clock_avg_mhz": avg(self.clock), "gpu_power_avg_w": avg(self.power)}


# ---------------------------------------------------------------- backends
class OllamaBackend:
    name = "ollama"

    def __init__(self, host: str, num_gpu: int | None = None):
        self.host = host
        self.options = dict(OPTIONS)
        if num_gpu is not None:
            self.options["num_gpu"] = num_gpu  # layers to offload; 99 = all

    def version(self) -> str:
        return api(self.host, "/api/version").get("version", "?")

    def installed(self) -> set[str]:
        return {m["name"] for m in api(self.host, "/api/tags").get("models", [])}

    def busy(self) -> list[str]:
        return [m["name"] for m in api(self.host, "/api/ps").get("models", [])]

    def warm_up(self, model: str) -> tuple[float, int | None]:
        api(self.host, "/api/generate", {"model": model, "prompt": "Hi", "stream": False,
                                         "options": {**self.options, "num_predict": 1}})
        split = next((p for p in api(self.host, "/api/ps").get("models", []) if p["name"] == model), {})
        size, vram = split.get("size", 0), split.get("size_vram", 0)
        return size / 2**30, (round(100 * vram / size) if size else None)

    def generate(self, model: str, prompt: str) -> dict:
        r = api(self.host, "/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                             "options": self.options})
        return parse_ollama(r)

    def unload(self, model: str) -> None:
        api(self.host, "/api/generate", {"model": model, "keep_alive": 0})


class LlamaCppBackend:
    """llama-server serves one model; --models is just a label for it."""
    name = "llamacpp"

    def __init__(self, host: str):
        self.host = host

    def version(self) -> str:
        try:
            props = api(self.host, "/props")
            return str(props.get("build_info") or props.get("model_path") or "llama-server")
        except Exception:
            return "llama-server"

    def installed(self) -> None:
        return None  # one model per server; nothing to check

    def busy(self) -> list[str]:
        return []

    def warm_up(self, model: str) -> tuple[float, int | None]:
        api(self.host, "/completion", {"prompt": "Hi", "n_predict": 1, "cache_prompt": False})
        return 0.0, None

    def generate(self, model: str, prompt: str) -> dict:
        r = api(self.host, "/completion", {"prompt": prompt, "n_predict": OPTIONS["num_predict"],
                                           "temperature": 0, "seed": OPTIONS["seed"],
                                           "cache_prompt": False})
        return parse_llamacpp(r)

    def unload(self, model: str) -> None:
        pass


def parse_ollama(r: dict) -> dict:
    ns = 1e9
    pn, pd = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0)
    gn, gd = r.get("eval_count", 0), r.get("eval_duration", 0)
    return {
        "prompt_tokens": pn,
        "gen_tokens": gn,
        "prompt_tps": pn / (pd / ns) if pd else 0.0,
        "gen_tps": gn / (gd / ns) if gd else 0.0,
        "ttft_s": (r.get("load_duration", 0) + pd) / ns,
        "total_s": r.get("total_duration", 0) / ns,
    }


def parse_llamacpp(r: dict) -> dict:
    t = r.get("timings", {})
    pms, gms = t.get("prompt_ms", 0.0), t.get("predicted_ms", 0.0)
    return {
        "prompt_tokens": t.get("prompt_n", 0),
        "gen_tokens": t.get("predicted_n", 0),
        "prompt_tps": t.get("prompt_per_second", 0.0),
        "gen_tps": t.get("predicted_per_second", 0.0),
        "ttft_s": pms / 1000,
        "total_s": (pms + gms) / 1000,
    }


# ---------------------------------------------------------------- environment
def on_ac_power() -> bool | None:
    """Best-effort power check; laptops throttle on battery. None = unknown/desktop."""
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Battery).BatteryStatus"],
                                 capture_output=True, text=True, timeout=15).stdout.strip()
            return None if not out else out.splitlines()[0].strip() == "2"
        base = "/sys/class/power_supply"
        if os.path.isdir(base):
            for name in os.listdir(base):
                f = os.path.join(base, name, "online")
                if os.path.exists(f) and name.upper().startswith(("AC", "ADP")):
                    return open(f).read().strip() == "1"
    except Exception:
        pass
    return None


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == model]
        out.append({"model": model, "pct_on_gpu": rs[0]["pct_on_gpu"],
                    "prompt_tps": statistics.median(r["prompt_tps"] for r in rs),
                    "gen_tps": statistics.median(r["gen_tps"] for r in rs),
                    "gen_tps_min": min(r["gen_tps"] for r in rs),
                    "gen_tps_max": max(r["gen_tps"] for r in rs)})
    return out


def write_results(base: str, env: dict, rows: list[dict]) -> None:
    with open(base + ".json", "w") as f:
        json.dump({"env": env, "results": rows, "summary": summarize(rows)}, f, indent=2)
    with open(base + ".csv", "w") as f:
        f.write(",".join(CSV_KEYS) + "\n")
        for r in rows:
            f.write(",".join(str(round(r[k], 3)) if isinstance(r.get(k), float) else str(r.get(k))
                             for k in CSV_KEYS) + "\n")


def run_once(backend, model: str, nonce: str) -> dict:
    s = GpuSampler()
    s.start()
    r = backend.generate(model, unique_prompt(nonce))
    s.stop.set()
    s.join()
    r.update(s.stats())
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "llamacpp"], default="ollama")
    ap.add_argument("--host", default=None, help="server URL (default depends on backend)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--num-gpu", type=int, default=None, help="Ollama only: layers to offload (99 = all)")
    ap.add_argument("--label", default=platform.system().lower())
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args(argv)

    if a.backend == "ollama":
        backend = OllamaBackend(a.host or os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434"), a.num_gpu)
    else:
        backend = LlamaCppBackend(a.host or "http://127.0.0.1:8080")

    env = {"label": a.label, "backend": backend.name, "server_version": backend.version(),
           "platform": platform.platform(), "python": platform.python_version(),
           "options": getattr(backend, "options", OPTIONS), "on_ac_power": on_ac_power(),
           "time": datetime.now().isoformat(timespec="seconds")}
    print(f"{backend.name} {env['server_version']} on {env['platform']} | AC power: {env['on_ac_power']}\n")
    if env["on_ac_power"] is False:
        print("WARNING: running on battery; results will not be comparable. Plug in and re-run.\n")
    busy = backend.busy()
    if busy:
        print("WARNING: server already has models loaded: " + ", ".join(busy) +
              ". Another job may be using it; results may be skewed.\n")
    env["busy_at_start"] = busy

    installed = backend.installed()
    rows: list[dict] = []
    for model in a.models:
        if installed is not None and model not in installed:
            print(f"skip {model}: not installed")
            continue
        print(f"== {model}: warm-up (loads model, not counted)")
        size_gib, gpu_pct = backend.warm_up(model)
        if size_gib:
            print(f"   loaded: {size_gib:.1f} GiB total, {gpu_pct}% on GPU")
        for i in range(a.runs):
            r = run_once(backend, model, f"{time.time_ns()}-{i}")
            r.update({"model": model, "run": i + 1, "model_gib": round(size_gib, 2), "pct_on_gpu": gpu_pct})
            rows.append(r)
            print(f"   run {i + 1}: prompt {r['prompt_tps']:.1f} tok/s | gen {r['gen_tps']:.1f} tok/s | "
                  f"GPU {r['gpu_util_avg']}% | VRAM peak {r['vram_peak_mib']} MiB | "
                  f"{r['gpu_temp_max_c']} C max | {r['sm_clock_avg_mhz']} MHz")
        backend.unload(model)
        time.sleep(3)

    if not rows:
        print("No results.")
        return 1
    print("\nSummary (median of runs)")
    print(f"{'model':28} {'gpu%':>5} {'prompt t/s':>11} {'gen t/s':>9}")
    for s in summarize(rows):
        print(f"{s['model']:28} {str(s['pct_on_gpu']):>5} {s['prompt_tps']:>11.1f} {s['gen_tps']:>9.1f}")

    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, f"bench-{a.label}-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    write_results(base, env, rows)
    print(f"\nSaved {base}.csv and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
