#!/usr/bin/env python3
"""Write a tiny random-weight llama-architecture GGUF (~1 MB) for end-to-end tests.
It produces gibberish, but it is a real model llama.cpp can load, serve and benchmark,
so the tooling can be tested anywhere without downloading anything.
Needs the gguf package (pip install gguf, or llama.cpp's gguf-py on PYTHONPATH)."""
import sys

import numpy as np
from gguf import GGUFWriter, TokenType

out = sys.argv[1] if len(sys.argv) > 1 else "tiny-llama.gguf"
n_vocab, n_embd, n_ff, n_head, n_layer, n_ctx = 512, 64, 128, 4, 2, 16384
rng = np.random.default_rng(0)
w = GGUFWriter(out, "llama")
w.add_name("tiny-test-llama")
w.add_context_length(n_ctx)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff)
w.add_block_count(n_layer)
w.add_head_count(n_head)
w.add_head_count_kv(n_head)
w.add_rope_dimension_count(n_embd // n_head)
w.add_layer_norm_rms_eps(1e-5)
w.add_file_type(0)  # all F32

# Byte-level SentencePiece-style vocab: 3 control tokens, 256 byte tokens, filler words.
tokens = [b"<unk>", b"<s>", b"</s>"] + [f"<0x{i:02X}>".encode() for i in range(256)]
tokens += [f"\u2581w{i}".encode() for i in range(n_vocab - len(tokens))]
types = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL] + [TokenType.BYTE] * 256
types += [TokenType.NORMAL] * (n_vocab - len(types))
w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_scores([0.0] * n_vocab)
w.add_token_types(types)
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)


def t(name, *shape):
    w.add_tensor(name, (rng.standard_normal(shape) * 0.02).astype(np.float32))


t("token_embd.weight", n_vocab, n_embd)
w.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
t("output.weight", n_vocab, n_embd)
for i in range(n_layer):
    p = f"blk.{i}."
    w.add_tensor(p + "attn_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor(p + "ffn_norm.weight", np.ones(n_embd, dtype=np.float32))
    for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
        t(p + n + ".weight", n_embd, n_embd)
    t(p + "ffn_gate.weight", n_ff, n_embd)
    t(p + "ffn_up.weight", n_ff, n_embd)
    t(p + "ffn_down.weight", n_embd, n_ff)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(out)
