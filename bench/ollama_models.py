#!/usr/bin/env python3
"""
ollama_models.py - map Ollama model names to the GGUF files Ollama already stores.

Ollama keeps each model as content-addressed blobs. The layer with media type
`application/vnd.ollama.image.model` is a plain GGUF file that llama.cpp can load
directly, so experiments can reuse the models you already have instead of
downloading them again (and the files are only read, never copied or modified).

Usage
  python ollama_models.py                       # list every local model
  python ollama_models.py qwen3:4b-instruct     # print the GGUF path for one model
  python ollama_models.py --json > models.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
DEFAULT_REGISTRY = "registry.ollama.ai"
GGUF_MAGIC = b"GGUF"


def models_dir() -> Path:
    env = os.environ.get("OLLAMA_MODELS")
    return Path(env) if env else Path.home() / ".ollama" / "models"


def split_name(name: str) -> tuple[str, str, str, str]:
    """'qwen3:4b' -> (registry, namespace, model, tag) following Ollama's conventions."""
    tag = "latest"
    if ":" in name.rsplit("/", 1)[-1]:
        name, tag = name.rsplit(":", 1)
    parts = name.split("/")
    if len(parts) == 1:
        return DEFAULT_REGISTRY, "library", parts[0], tag
    if len(parts) == 2:
        return DEFAULT_REGISTRY, parts[0], parts[1], tag
    return parts[0], "/".join(parts[1:-1]), parts[-1], tag


# Older Ollama: manifests/registry.ollama.ai/<ns>/<model>/<tag>
# Newer Ollama (seen with 0.40.x): manifests-v2/ollama.com/<ns>/<model>/<tag>
LAYOUTS = (("manifests", {}), ("manifests-v2", {DEFAULT_REGISTRY: "ollama.com"}))


def manifest_path(name: str, root: Path | None = None) -> Path:
    """First existing manifest across both layouts (the legacy path if none exists)."""
    registry, ns, model, tag = split_name(name)
    base = root or models_dir()
    candidates = [base / d / rename.get(registry, registry) / ns / model / tag for d, rename in LAYOUTS]
    return next((c for c in candidates if c.is_file()), candidates[0])


def blob_path(digest: str, root: Path | None = None) -> Path:
    return (root or models_dir()) / "blobs" / digest.replace(":", "-")


def is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


def resolve(name: str, root: Path | None = None) -> dict:
    mp = manifest_path(name, root)
    manifest = json.loads(mp.read_text())
    layers = [l for l in manifest.get("layers", []) if l.get("mediaType") == MODEL_MEDIA_TYPE]
    if not layers:
        raise LookupError(f"{name}: manifest has no model layer")
    paths = [blob_path(l["digest"], root) for l in layers]
    return {"name": name, "gguf": str(paths[0]), "parts": [str(p) for p in paths],
            "split": len(paths) > 1,
            "size_gib": round(sum(l.get("size", 0) for l in layers) / 2**30, 2),
            "exists": all(p.exists() for p in paths), "is_gguf": all(is_gguf(p) for p in paths)}


def link_split(model: dict, dest_dir: Path, stem: str) -> Path:
    """llama.cpp finds split GGUF parts by name (<stem>-00001-of-0000N.gguf) in one folder, but
    Ollama stores them as unrelated sha256 blobs. Hard-link them under the expected names
    (no extra disk space; deleting the links never touches Ollama's copy). Returns part 1."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = len(model["parts"])
    first = None
    for i, src in enumerate(model["parts"], 1):
        dst = dest_dir / f"{stem}-{i:05d}-of-{n:05d}.gguf"
        if not dst.exists():
            os.link(src, dst)
        first = first or dst
    return first


def list_models(root: Path | None = None) -> list[str]:
    names = []
    for d, rename in LAYOUTS:
        back = {v: k for k, v in rename.items()}
        base = (root or models_dir()) / d
        if base.is_dir():
            names += _names_under(base, back)
    return sorted(set(names))


def _names_under(base: Path, back: dict) -> list[str]:
    names = []
    for tag_file in sorted(p for p in base.rglob("*") if p.is_file()):
        registry, *mid, model, tag = tag_file.relative_to(base).parts
        registry = back.get(registry, registry)
        ns = "/".join(mid)
        if registry == DEFAULT_REGISTRY and ns == "library":
            names.append(f"{model}:{tag}")
        elif registry == DEFAULT_REGISTRY:
            names.append(f"{ns}/{model}:{tag}")
        else:
            names.append(f"{registry}/{ns}/{model}:{tag}")
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="models to resolve (default: all local models)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ap.add_argument("--models-dir", type=Path, default=None)
    a = ap.parse_args(argv)

    names = a.names or list_models(a.models_dir)
    out, failed = [], 0
    for n in names:
        try:
            out.append(resolve(n, a.models_dir))
        except (OSError, LookupError, ValueError) as e:
            out.append({"name": n, "error": str(e)})
            failed += 1
    if a.json:
        json.dump(out, sys.stdout, indent=2)
        print()
    else:
        for m in out:
            print(f"{m['name']:32} ERROR {m['error']}" if "error" in m else
                  f"{m['name']:32} {m['size_gib']:>6.2f} GiB  gguf={m['is_gguf']}  {m['gguf']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
