import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llamacpp_sweep as sw  # noqa: E402

SAMPLE = """ggml_cuda_init: found 1 CUDA devices
[
  {"build_commit": "abc123", "model_type": "qwen3 4B Q4_K - Medium", "n_threads": 6, "n_gpu_layers": 99,
   "n_prompt": 512, "n_gen": 0, "avg_ts": 812.5, "stddev_ts": 4.1},
  {"build_commit": "abc123", "model_type": "qwen3 4B Q4_K - Medium", "n_threads": 6, "n_gpu_layers": 99,
   "n_prompt": 0, "n_gen": 128, "avg_ts": 41.2, "stddev_ts": 0.3}
]"""


def test_parse_llama_bench_json_splits_pp_and_tg():
    r = sw.parse_llama_bench_json(SAMPLE)
    assert r["pp_tps"] == 812.5 and r["tg_tps"] == 41.2
    assert r["meta"]["n_gpu_layers"] == 99 and r["meta"]["build_commit"] == "abc123"


def test_build_command_order():
    cmd = sw.build_command("llama-bench", "m.gguf", ["-p", "512"], ["-ngl", "99"])
    assert cmd == ["llama-bench", "-m", "m.gguf", "-p", "512", "-ngl", "99", "-o", "json"]


def test_markdown_table_marks_failures():
    md = sw.markdown_table({"name": "x", "model": "m"},
                           [{"label": "ok", "ok": True, "pp_tps": 800.0, "tg_tps": 40.0, "vram_peak_mib": 3000},
                            {"label": "oom", "ok": False, "error": "CUDA error: out of memory"}])
    assert "| ok | 800.0 | 40.0 | 3000 |" in md
    assert "failed: CUDA error: out of memory" in md


def test_run_config_with_fake_binary(tmp_path):
    fake = tmp_path / "fake_bench.py"
    fake.write_text("import sys\nprint(" + repr(SAMPLE) + ")\n")
    r = sw.run_config([sys.executable, str(fake)], timeout=30)
    assert r["ok"] and r["tg_tps"] == 41.2


def test_run_config_records_failure(tmp_path):
    fake = tmp_path / "fail.py"
    fake.write_text("import sys\nsys.stderr.write('CUDA error: out of memory\\n')\nsys.exit(1)\n")
    r = sw.run_config([sys.executable, str(fake)], timeout=30)
    assert not r["ok"] and "out of memory" in r["error"]


def test_profiles_are_valid():
    for p in (Path(__file__).resolve().parents[1] / "profiles").glob("*.json"):
        prof = json.loads(p.read_text())
        assert {"name", "model", "configs"} <= prof.keys()
        assert all({"label", "args"} <= c.keys() for c in prof["configs"])


def test_dry_run_prints_commands(capsys):
    prof = Path(__file__).resolve().parents[1] / "profiles" / "e1-full-offload-qwen3-4b.json"
    assert sw.main(["--dry-run", "--llama-bench", "llama-bench", str(prof)]) == 0
    assert capsys.readouterr().out.count("$ llama-bench") == 4
