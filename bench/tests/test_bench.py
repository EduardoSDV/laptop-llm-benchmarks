"""Tests for bench.py: parsing, cache-busting, summaries and an end-to-end run
against a fake Ollama server (no GPU or real model needed)."""
import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402


def test_parse_ollama_computes_rates():
    r = bench.parse_ollama({"prompt_eval_count": 600, "prompt_eval_duration": 3e9,
                            "eval_count": 256, "eval_duration": 8e9,
                            "load_duration": 1e9, "total_duration": 12e9})
    assert r["prompt_tps"] == 200
    assert r["gen_tps"] == 32
    assert r["ttft_s"] == 4
    assert r["total_s"] == 12


def test_parse_ollama_handles_missing_durations():
    r = bench.parse_ollama({})
    assert r["prompt_tps"] == 0 and r["gen_tps"] == 0


def test_parse_llamacpp_reads_timings():
    r = bench.parse_llamacpp({"timings": {"prompt_n": 600, "prompt_ms": 2000, "prompt_per_second": 300,
                                          "predicted_n": 256, "predicted_ms": 8000,
                                          "predicted_per_second": 32}})
    assert r == {"prompt_tokens": 600, "gen_tokens": 256, "prompt_tps": 300, "gen_tps": 32,
                 "ttft_s": 2.0, "total_s": 10.0}


def test_unique_prompt_defeats_cache():
    a, b = bench.unique_prompt("1"), bench.unique_prompt("2")
    assert a != b
    assert a[:10] != b[:10], "the difference must come first, or the prefix cache still matches"
    assert a.endswith(bench.PROMPT)


def test_summarize_takes_median_and_range():
    rows = [{"model": "m", "pct_on_gpu": 50, "prompt_tps": p, "gen_tps": g}
            for p, g in [(100, 13.6), (120, 8.9), (110, 9.0)]]
    s = bench.summarize(rows)[0]
    assert s["prompt_tps"] == 110 and s["gen_tps"] == 9.0
    assert s["gen_tps_min"] == 8.9 and s["gen_tps_max"] == 13.6


class FakeOllama(BaseHTTPRequestHandler):
    prompts: list = []
    options: list = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            self._send({"version": "0.0-test"})
        elif self.path == "/api/tags":
            self._send({"models": [{"name": "tiny:1b"}]})
        elif self.path == "/api/ps":
            self._send({"models": [{"name": "tiny:1b", "size": 4 * 2**30, "size_vram": 3 * 2**30}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "prompt" in req and req.get("prompt") != "Hi":
            FakeOllama.prompts.append(req["prompt"])
            FakeOllama.options.append(req.get("options", {}))
        self._send({"prompt_eval_count": 600, "prompt_eval_duration": 2e9, "eval_count": 256,
                    "eval_duration": 8e9, "load_duration": 0, "total_duration": 10e9})


def test_end_to_end_against_fake_server(tmp_path, monkeypatch):
    FakeOllama.prompts, FakeOllama.options = [], []
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    monkeypatch.setattr(bench, "on_ac_power", lambda: True)
    try:
        rc = bench.main(["--host", f"http://127.0.0.1:{srv.server_port}", "--models", "tiny:1b", "missing:7b",
                         "--runs", "3", "--num-gpu", "99", "--label", "test", "--out-dir", str(tmp_path)])
    finally:
        srv.shutdown()
    assert rc == 0
    assert len(FakeOllama.prompts) == 3 and len(set(FakeOllama.prompts)) == 3
    assert all(o.get("num_gpu") == 99 for o in FakeOllama.options)
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert data["env"]["on_ac_power"] is True
    assert data["summary"][0]["pct_on_gpu"] == 75
    assert data["summary"][0]["gen_tps"] == 32
    rows = list(csv.DictReader(next(tmp_path.glob("*.csv")).open()))
    assert [r["run"] for r in rows] == ["1", "2", "3"]


def test_gpu_sampler_parses_line_and_skips_na():
    s = bench.GpuSampler()
    s.add("63, 2307, 74, 1395, 33.10")
    s.add("60, 2310, 75, 885, [N/A]")
    st = s.stats()
    assert st["vram_peak_mib"] == 2310 and st["gpu_temp_max_c"] == 75
    assert st["sm_clock_avg_mhz"] == 1140 and st["gpu_power_avg_w"] == 33.1
