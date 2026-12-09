#!/usr/bin/env python3
"""从 checkpoint 的张量形状反推模型结构。

现在有 4×512 和 8×384 两种形状的 checkpoint，评测和生成脚本都得按
checkpoint 实际的结构建模，不能写死。

vocab_size / d_model / num_layers / d_ff 都能从 state_dict 的形状直接读出；
num_heads 不影响任何参数形状（拆头只发生在 forward 里），要另外给：
优先用训练时 metrics.jsonl 的 config 记录，其次用命令行 --num-heads。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

DEFAULT_CFG = dict(
    vocab_size=10000,
    context_length=256,
    d_model=512,
    num_layers=4,
    num_heads=16,
    d_ff=1344,
    rope_theta=10000.0,
)


def infer_model_config(checkpoint, metrics_path=None, num_heads=None) -> dict:
    """返回训练时用的模型结构 dict。"""
    checkpoint = Path(checkpoint)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)["model"]
    # DDP 存出来的 checkpoint 键名带 "module." 前缀，去掉它（和 load_checkpoint 一致）
    if any(k.startswith("module.") for k in state):
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    emb = state["token_embeddings.embedding"]
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith("layers.")})
    cfg = {
        "vocab_size": int(emb.shape[0]),
        "d_model": int(emb.shape[1]),
        "num_layers": len(layers),
        "d_ff": int(state["layers.0.ffn.W1"].shape[0]),
    }
    if metrics_path and Path(metrics_path).exists():
        for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "config":
                for k in ("num_heads", "context_length", "rope_theta"):
                    if k in rec:
                        cfg[k] = rec[k]
                break
    if num_heads is not None:
        cfg["num_heads"] = num_heads
    cfg.setdefault("num_heads", DEFAULT_CFG["num_heads"])
    cfg.setdefault("context_length", DEFAULT_CFG["context_length"])
    cfg.setdefault("rope_theta", DEFAULT_CFG["rope_theta"])
    return cfg
