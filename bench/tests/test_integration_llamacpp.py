"""End-to-end tests against real llama.cpp binaries and a tiny random-weight GGUF.
Skipped unless LLAMA_CPP_BIN points at a llama.cpp bin directory (default /opt/llama.cpp/current/bin)
and the gguf Python package is importable (pip install gguf, or llama.cpp's gguf-py)."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bench  # noqa: E402
import llamacpp_sweep as sw  # noqa: E402
import ollama_models as om  # noqa: E402

BIN = Path(os.environ.get("LLAMA_CPP_BIN", "/opt/llama.cpp/current/bin"))
pytestmark = pytest.mark.skipif(not (BIN / "llama-bench").exists(), reason="llama.cpp binaries not found")


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory):
    pytest.importorskip("gguf")
    out = tmp_path_factory.mktemp("model") / "tiny.gguf"
    subprocess.run([sys.executable, str(HERE / "fixtures" / "make_tiny_gguf.py"), str(out)], check=True,
                   env={**os.environ})
    return out


def test_sweep_runs_real_llama_bench(tiny_gguf, tmp_path):
    prof = tmp_path / "p.json"
    prof.write_text(json.dumps({"name": "tiny", "model": str(tiny_gguf), "common": ["-p", "64", "-n", "16", "-r", "2"],
                                "configs": [{"label": "t1", "args": ["-t", "1"]},
                                            {"label": "t2", "args": ["-t", "2"]},
                                            {"label": "bad flag", "args": ["--no-such-flag"]}]}))
    rc = sw.main(["--llama-bench", str(BIN / "llama-bench"), "--out-dir", str(tmp_path), str(prof)])
    assert rc == 2, "one config is meant to fail"
    data = json.loads(next(tmp_path.glob("sweep-tiny-*.json")).read_text())
    ok = [r for r in data["results"] if r["ok"]]
    assert [r["label"] for r in ok] == ["t1", "t2"]
    assert all(r["pp_tps"] > 0 and r["tg_tps"] > 0 for r in ok)
    assert ok[0]["meta"]["n_threads"] == 1 and ok[1]["meta"]["n_threads"] == 2
    assert not data["results"][2]["ok"]


def test_sweep_resolves_ollama_name(tiny_gguf, tmp_path, monkeypatch):
    digest = "sha256:" + "ef" * 32
    (tmp_path / "blobs").mkdir()
    os.symlink(tiny_gguf, tmp_path / "blobs" / digest.replace(":", "-"))
    mdir = tmp_path / "manifests" / om.DEFAULT_REGISTRY / "library" / "tiny"
    mdir.mkdir(parents=True)
    (mdir / "1b").write_text(json.dumps({"layers": [{"mediaType": om.MODEL_MEDIA_TYPE, "digest": digest,
                                                     "size": tiny_gguf.stat().st_size}]}))
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    assert om.resolve("tiny:1b")["is_gguf"]
    assert sw.resolve_model("tiny:1b").endswith(digest.replace(":", "-"))


def test_bench_llamacpp_backend_against_real_server(tiny_gguf, tmp_path, monkeypatch):
    port = 18089
    srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(tiny_gguf), "--host", "127.0.0.1",
                            "--port", str(port), "-c", "8192", "-np", "1", "-t", "2"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        host = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                if json.loads(urllib.request.urlopen(host + "/health", timeout=1).read()).get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        else:
            pytest.fail("llama-server did not become healthy")
        monkeypatch.setattr(bench.time, "sleep", lambda s: None)
        monkeypatch.setattr(bench, "OPTIONS", {**bench.OPTIONS, "num_predict": 32})
        rc = bench.main(["--backend", "llamacpp", "--host", host, "--models", "tiny", "--runs", "2",
                         "--label", "it", "--out-dir", str(tmp_path)])
        assert rc == 0
        data = json.loads(next(tmp_path.glob("bench-it-*.json")).read_text())
        rows = data["results"]
        assert len(rows) == 2
        # cache_prompt=False + unique prompt: every run must process the full prompt
        assert all(r["prompt_tokens"] > 500 for r in rows)  # tiny byte-level vocab: ~5.5k tokens
        assert all(r["gen_tps"] > 0 and r["prompt_tps"] > 0 for r in rows)
    finally:
        srv.terminate()
        srv.wait(timeout=10)


def test_bench_reports_server_error_reason(tiny_gguf):
    """Parallel slots split the context (8192 / 4 = 2048 per slot), so the ~5.5k-token prompt
    must fail loudly with the server's reason, not a bare HTTP 400. See ADR 0010."""
    port = 18091
    srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(tiny_gguf), "--port", str(port),
                            "-c", "8192", "-np", "4", "-t", "2"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        host = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                urllib.request.urlopen(host + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        with pytest.raises(RuntimeError, match="exceeds the available context size"):
            bench.LlamaCppBackend(host).generate("tiny", bench.unique_prompt("x"))
    finally:
        srv.terminate()
        srv.wait(timeout=10)
