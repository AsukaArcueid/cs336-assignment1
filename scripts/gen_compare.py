#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成模型之间的文本对比（报告里的表格）。

    python scripts/gen_compare.py precision   # 三种精度策略，同一批 prompt
    python scripts/gen_compare.py final       # run_7 vs run_8，同一个 ssss prompt，贪心

直接打印可贴进报告的 markdown 表格。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cs336_basics.bpe import Tokenizer  # noqa: E402
from cs336_basics.transformer import (Transformer, AdamW, load_checkpoint,  # noqa: E402
                                      decode)
from model_cfg import infer_model_config  # noqa: E402

VOCAB = REPO / "bpe_tinystories" / "vocab_10000.json"
MERGES = REPO / "bpe_tinystories" / "merge_10000.txt"

# 报告里一直用的四个 TinyStories prompt
PROMPTS_4 = [
    ("story", "Once upon a time there was a little girl named Lily. She loved to eat gum, "
              "especially the big blue one. One day, Lily's mom asked her to help cook dinner."),
    ("animal", "The little fox ran through the forest and found"),
    ("question", "The three biggest problems of the ancient world were"),
    ("short", "Lily and Ben"),
]

# 十个 s：报告 §C 里暴露退化生成的 prompt
PROMPT_S = "s" * 10


def load_model(ckpt, metrics=None, num_heads=None, device="cuda"):
    cfg = infer_model_config(Path(ckpt), metrics, num_heads)
    model = Transformer(**cfg, weights=None, device=device, dtype=torch.float32)
    optimizer = AdamW(model.parameters())
    iteration = load_checkpoint(str(ckpt), model, optimizer)
    model.eval()
    return model, cfg, int(iteration)


def generate(model, tokenizer, prompt, max_new=120, temperature=1.0, top_p=0.95,
              seed=42, device="cuda"):
    ids = tokenizer.encode(prompt)
    budget = min(max_new, 256 - len(ids))
    if budget <= 0:
        return ""
    torch.manual_seed(seed)
    out = decode(model, ids, budget, temperature, top_p, 0)
    return tokenizer.decode(torch.tensor(out.tolist()[len(ids):]))


def cut(text, n=150):
    text = " ".join(text.split()).replace("|", "/")
    return text[:n] + ("…" if len(text) > n else "")


def cut_sentence(text, n=420):
    """截到最后一个完整句子的句末标点处（且不超过 n 个字符）；实在找不到就按长度硬截。"""
    text = " ".join(text.split()).replace("|", "/")
    best = -1
    for i, ch in enumerate(text):
        if i >= n:
            break
        if ch in ".!?" and (i + 1 == len(text) or text[i + 1] == " "):
            best = i
    if best >= 0:
        return text[:best + 1]
    return text[:n].rsplit(" ", 1)[0] + "…"


def table_precision():
    tok = Tokenizer.from_files(str(VOCAB), str(MERGES), ["<|endoftext|>"])
    models = [
        ("run_0：参数与计算都是 bf16", REPO / "model" / "check.pt", None, 16),
        ("run_1：全程 fp32", REPO / "model" / "run_1" / "check_iter_9999.pt",
         REPO / "model" / "run_1" / "metrics.jsonl", None),
        ("run_6：fp32 参数 + bf16 计算", REPO / "model" / "run_6" / "check_iter_9999.pt",
         REPO / "model" / "run_6" / "metrics.jsonl", None),
    ]
    loaded = []
    for lab, ck, me, nh in models:
        if not ck.exists():
            print("缺:", ck, file=sys.stderr)
            continue
        m, cfg, it = load_model(ck, me, nh)
        loaded.append((lab, m, cfg, it))
        print("  载入 %-28s %s" % (lab, cfg), file=sys.stderr)

    print("| prompt | run_0：全程 bf16 | run_1：全程 fp32 | run_6：fp32 参数 + bf16 计算 |")
    print("|---|---|---|---|")
    for name, prompt in PROMPTS_4:
        cells = []
        for lab, m, cfg, it in loaded:
            cont = generate(m, tok, prompt)
            cells.append(cut_sentence(prompt + " " + cont))
        print("| %s | %s |" % (name, " | ".join(cells)))


def table_final():
    """run_7 vs run_8：同一个十个 s 的 prompt，贪心解码。"""
    tok = Tokenizer.from_files(str(VOCAB), str(MERGES), ["<|endoftext|>"])
    models = [
        ("run_7（原训练集）", REPO / "model" / "run_7" / "check_8l384_fp32.pt",
         REPO / "model" / "run_7" / "metrics_8l384_fp32.jsonl"),
        ("run_8（清洗后训练集）", REPO / "model" / "run_8" / "check_8l384_fp32.pt",
         REPO / "model" / "run_8" / "metrics_8l384_fp32.jsonl"),
    ]
    for lab, ck, me in models:
        m, cfg, it = load_model(ck, me)
        print("  载入 %s %s" % (lab, cfg), file=sys.stderr)
        print("### %s" % lab)
        print("```")
        print(generate(m, tok, PROMPT_S, max_new=64, temperature=0.0, top_p=1.0))
        print("```")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "precision"
    if which == "precision":
        table_precision()
    else:
        table_final()
