#!/usr/bin/env python3
"""
llamacpp_sweep.py - run a matrix of llama-bench configurations and tabulate the results.

Each configuration runs as its own llama-bench process, so an out-of-memory failure
in one configuration is recorded and the sweep keeps going. Peak VRAM is sampled
per configuration with nvidia-smi.

A profile is a JSON file:
  {
    "name": "e1-full-offload",
    "model": "qwen3:4b-instruct",          # Ollama name (resolved to its GGUF) or a .gguf path
    "common": ["-p", "512", "-n", "128", "-r", "3"],
    "configs": [
      {"label": "ngl0",  "args": ["-ngl", "0"]},
      {"label": "ngl99", "args": ["-ngl", "99"]}
    ]
  }

Usage
  python llamacpp_sweep.py --llama-bench path/to/llama-bench profiles/e1-full-offload.json
  python llamacpp_sweep.py --dry-run profiles/e2-moe-offload.json   # print the commands only
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import GpuSampler  # noqa: E402
import ollama_models  # noqa: E402


def resolve_model(model: str) -> str:
    """A .gguf path or any existing file is used as is; anything else is an Ollama model name."""
    if model.lower().endswith(".gguf") or Path(model).is_file():
        return model
    m = ollama_models.resolve(model)
    if m["split"]:  # llama.cpp needs the parts side by side under their split names
        links = Path(__file__).resolve().parents[1] / "models-hardlinks"
        return str(ollama_models.link_split(m, links, model.replace(":", "-").replace("/", "_")))
    return m["gguf"]


def parse_llama_bench_json(text: str) -> dict:
    """llama-bench -o json prints one record per test (pp = prompt, tg = generation).
    Returns {"pp_tps", "tg_tps", "pp_std", "tg_std", "meta"} for a single configuration."""
    start = text.find("[")
    records = json.loads(text[start:]) if start >= 0 else []
    out: dict = {"pp_tps": None, "tg_tps": None, "pp_std": None, "tg_std": None, "meta": {}}
    for r in records:
        if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
            out["tg_tps"], out["tg_std"] = r.get("avg_ts"), r.get("stddev_ts")
        elif r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
            out["pp_tps"], out["pp_std"] = r.get("avg_ts"), r.get("stddev_ts")
        for k in ("build_commit", "build_number", "model_type", "model_size", "model_n_params", "backends",
                  "gpu_info", "cpu_info", "n_threads", "n_gpu_layers", "flash_attn", "n_cpu_moe", "cpu_mask"):
            if k in r:
                out["meta"][k] = r[k]
    return out


def build_command(llama_bench: str, gguf: str, common: list[str], args: list[str]) -> list[str]:
    return [llama_bench, "-m", gguf, *common, *args, "-o", "json"]


def run_config(cmd: list[str], timeout: float) -> dict:
    sampler = GpuSampler(interval=0.5)
    sampler.start()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        ok, stdout, stderr = p.returncode == 0, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        ok, stdout, stderr = False, e.stdout or "", f"timeout after {timeout}s"
    finally:
        sampler.stop.set()
        sampler.join()
    res = {"ok": ok, "vram_peak_mib": max(sampler.mem) if sampler.mem else None}
    if ok:
        try:
            res.update(parse_llama_bench_json(stdout if isinstance(stdout, str) else stdout.decode()))
        except (ValueError, json.JSONDecodeError) as e:
            res.update({"ok": False, "error": f"could not parse output: {e}"})
    if not res["ok"]:
        tail = (stderr if isinstance(stderr, str) else (stderr or b"").decode()).strip().splitlines()[-5:]
        res.setdefault("error", " | ".join(tail))
    return res


def markdown_table(profile: dict, rows: list[dict]) -> str:
    lines = [f"### {profile['name']} ({profile['model']})", "",
             "| Config | Prompt tok/s | Generation tok/s | Peak VRAM (MiB) | Notes |",
             "| --- | --- | --- | --- | --- |"]
    for r in rows:
        f = (lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else "-")
        note = "" if r["ok"] else f"failed: {r.get('error', '')[:80]}"
        lines.append(f"| {r['label']} | {f(r.get('pp_tps'))} | {f(r.get('tg_tps'))} | "
                     f"{r.get('vram_peak_mib') or '-'} | {note} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile", type=Path)
    ap.add_argument("--llama-bench", default=shutil.which("llama-bench") or "llama-bench")
    ap.add_argument("--out-dir", type=Path, default=Path.cwd())
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    profile = json.loads(a.profile.read_text())
    gguf = profile["model"] if a.dry_run else resolve_model(profile["model"])
    rows = []
    for c in profile["configs"]:
        cmd = build_command(a.llama_bench, gguf, profile.get("common", []), c["args"])
        print("$ " + " ".join(cmd), flush=True)
        if a.dry_run:
            continue
        r = {"label": c["label"], "args": c["args"], **run_config(cmd, a.timeout)}
        rows.append(r)
        print(f"   {c['label']}: pp {r.get('pp_tps')} | tg {r.get('tg_tps')} | VRAM {r.get('vram_peak_mib')}"
              + ("" if r["ok"] else f" | FAILED {r.get('error')}"), flush=True)
    if a.dry_run:
        return 0

    a.out_dir.mkdir(parents=True, exist_ok=True)
    base = a.out_dir / f"sweep-{profile['name']}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    base.with_suffix(".json").write_text(json.dumps({"profile": profile, "gguf": gguf, "results": rows}, indent=2))
    md = markdown_table(profile, rows)
    base.with_suffix(".md").write_text(md)
    print("\n" + md + f"\nSaved {base}.json and .md")
    return 0 if all(r["ok"] for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
