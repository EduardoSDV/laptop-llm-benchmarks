import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ollama_models as om  # noqa: E402


def make_store(root: Path, name: str, payload: bytes, ns="library", tag="latest") -> str:
    digest = "sha256:" + ("ab" * 32)
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    (root / "blobs" / digest.replace(":", "-")).write_bytes(payload)
    mdir = root / "manifests" / om.DEFAULT_REGISTRY / ns / name
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / tag).write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "cd" * 32, "size": 10},
        {"mediaType": om.MODEL_MEDIA_TYPE, "digest": digest, "size": 2**30}]}))
    return digest


@pytest.mark.parametrize("name,expected", [
    ("qwen3:4b", (om.DEFAULT_REGISTRY, "library", "qwen3", "4b")),
    ("phi4-mini", (om.DEFAULT_REGISTRY, "library", "phi4-mini", "latest")),
    ("someone/model:q4", (om.DEFAULT_REGISTRY, "someone", "model", "q4")),
    ("hf.co/org/repo:Q4_K_M", ("hf.co", "org", "repo", "Q4_K_M")),
])
def test_split_name(name, expected):
    assert om.split_name(name) == expected


def test_resolve_finds_gguf_layer(tmp_path):
    digest = make_store(tmp_path, "tiny", om.GGUF_MAGIC + b"\x00" * 16, tag="1b")
    m = om.resolve("tiny:1b", tmp_path)
    assert m["gguf"].endswith(digest.replace(":", "-"))
    assert m["exists"] and m["is_gguf"] and m["size_gib"] == 1.0


def test_resolve_flags_non_gguf(tmp_path):
    make_store(tmp_path, "weird", b"NOPE")
    assert om.resolve("weird", tmp_path)["is_gguf"] is False


def test_list_models(tmp_path):
    make_store(tmp_path, "tiny", om.GGUF_MAGIC, tag="1b")
    make_store(tmp_path, "model", om.GGUF_MAGIC, ns="someone", tag="q4")
    assert om.list_models(tmp_path) == ["someone/model:q4", "tiny:1b"]


def test_main_reports_missing_model(tmp_path, capsys):
    rc = om.main(["--models-dir", str(tmp_path), "nothere:7b"])
    assert rc == 1 and "ERROR" in capsys.readouterr().out


def test_split_model_lists_all_parts_and_links(tmp_path):
    (tmp_path / "blobs").mkdir()
    digests = ["sha256:" + c * 64 for c in "12"]
    for d in digests:
        (tmp_path / "blobs" / d.replace(":", "-")).write_bytes(om.GGUF_MAGIC + b"x")
    mdir = tmp_path / "manifests" / om.DEFAULT_REGISTRY / "library" / "big"
    mdir.mkdir(parents=True)
    (mdir / "latest").write_text(json.dumps({"layers": [
        {"mediaType": om.MODEL_MEDIA_TYPE, "digest": d, "size": 2**30} for d in digests]}))
    m = om.resolve("big", tmp_path)
    assert m["split"] and len(m["parts"]) == 2 and m["size_gib"] == 2.0
    first = om.link_split(m, tmp_path / "links", "big")
    assert first.name == "big-00001-of-00002.gguf"
    assert (tmp_path / "links" / "big-00002-of-00002.gguf").stat().st_ino == Path(m["parts"][1]).stat().st_ino
    assert om.link_split(m, tmp_path / "links", "big") == first  # idempotent


def test_manifests_v2_layout(tmp_path):
    """Newer Ollama keeps some models under manifests-v2/ollama.com/ (found on 19 Dec)."""
    digest = "sha256:" + "9a" * 32
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / digest.replace(":", "-")).write_bytes(om.GGUF_MAGIC)
    mdir = tmp_path / "manifests-v2" / "ollama.com" / "library" / "qwen4-35b-iq2m"
    mdir.mkdir(parents=True)
    (mdir / "latest").write_text(json.dumps({"layers": [{"mediaType": om.MODEL_MEDIA_TYPE, "digest": digest, "size": 1}]}))
    make_store(tmp_path, "tiny", om.GGUF_MAGIC, tag="1b")
    assert om.resolve("qwen4-35b-iq2m:latest", tmp_path)["is_gguf"]
    assert om.list_models(tmp_path) == ["qwen4-35b-iq2m:latest", "tiny:1b"]
