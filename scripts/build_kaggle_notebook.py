#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成可在 Kaggle 上直接跑的训练 notebook。

    python scripts/build_kaggle_notebook.py

把 cs336_basics/transformer.py 与 bpe.py 的实现原样嵌进 notebook（去掉本机
路径的 import 与 __main__ 块），再接上配置、训练、出图、存产物几段。

Kaggle 数据集（沿用现有 notebook 的两个）：
    asukaarcueid/vocab-and-merge-10000   词表与 merges
    asukaarcueid/train-transformer        train_tokens.bin
验证集 val_tokens.bin 若没上传，则自动从 train 尾部留出一段（训练侧同步截断，
不会泄漏）。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scripts" / "train_kaggle.ipynb"

TRANSFORMER = ROOT / "cs336_basics" / "transformer.py"
BPE = ROOT / "cs336_basics" / "bpe.py"


def strip_for_notebook(src: str) -> str:
    """去掉本机专用的 import 和 __main__ 块。"""
    lines = src.split("\n")
    out, skip = [], False
    for line in lines:
        if line.startswith("if __name__ =="):
            skip = True
        if skip:
            continue
        if line.startswith("sys.path.insert(") or line.startswith("from cs336_basics.bpe import"):
            continue
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def md(src: str):
    return {"cell_type": "markdown", "metadata": {},
            "source": src.strip("\n").splitlines(keepends=True)}


def code(src: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELL_CONFIG = md(r"""
# TinyStories 训练（Kaggle）

用 §5.3 的训练循环 + 实验日志在 Kaggle 上跑一遍 baseline。

- **模型**：vocab 10000, ctx 256, d_model 512, 4 层, 16 头, d_ff 1344, RoPE θ=10000
- **配置**：AdamW lr 1e-3（warmup 1000 + cosine 到 10000），batch 128，10000 步 = 327.68M tokens
- **日志**：每 10 步写一条 `metrics.jsonl`，每 500 步评估一次 val loss，最后出两张 SVG 曲线

下面所有参数都在「配置」那一格里改。
""")

CELL_INSTALL = code(r"""
!pip install -q jaxtyping einops typeguard regex tiktoken 2>&1 | tail -2
""")

CELL_TRANSFORMER = code(strip_for_notebook(TRANSFORMER.read_text(encoding="utf-8")))

CELL_BPE = code(strip_for_notebook(BPE.read_text(encoding="utf-8")))

CELL_SETUP = md(r"""
## 1. 配置

路径会自动在 `/kaggle/input` 下找；找不到再按 Kaggle 常见目录名兜底。
""")

CELL_SETUP_CODE = code(r'''
import os, glob, json, time, math
from pathlib import Path
import numpy as np
import torch

KAGGLE = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)


def find_file(name):
    """在 /kaggle/input 里按文件名找一份。"""
    if not KAGGLE.exists():
        return None
    hits = sorted(glob.glob(str(KAGGLE / "**" / name), recursive=True))
    return Path(hits[0]) if hits else None


def find_dir(part):
    if not KAGGLE.exists():
        return None
    hits = sorted(glob.glob(str(KAGGLE / "**" / part), recursive=True))
    for h in hits:
        if os.path.isdir(h):
            return Path(h)
    return None


VOCAB_DIR = find_dir("vocab-and-merge-10000")
TRAIN_BIN = find_file("train_tokens.bin")
VAL_BIN = find_file("val_tokens.bin")

print("词表目录 :", VOCAB_DIR)
print("训练数据 :", TRAIN_BIN)
print("验证数据 :", VAL_BIN if VAL_BIN else "（没有 val_tokens.bin，将从 train 尾部留出）")

# ---- 超参 ----
VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
D_MODEL = 512
NUM_LAYERS = 4
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000

BATCH_SIZE = 128
ITERATION_STEP = 10000
WARMUP_ITERS = 1000
COSINE_CYCLE_ITERS = 10000

LR = 1e-3
MIN_LR = 1e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01
MAX_NORM = 1

LOG_EVERY = 10
EVAL_EVERY = 500
EVAL_BATCHES = 20
SAVE_EVERY = 1000

# 验证集没有单独上传时，从 train 尾部留出这么多 token 当验证集
HOLDOUT_TOKENS = 5_461_210

METRICS_PATH = WORK / "metrics.jsonl"
CKPT_PATH = WORK / "check.pt"
''')

CELL_PREP = md(r"""
## 2. 准备数据与模型
""")

CELL_PREP_CODE = code(r"""
assert TRAIN_BIN is not None, "没找到 train_tokens.bin，检查数据集是否挂载"
assert VOCAB_DIR is not None, "没找到词表目录，检查 vocab-and-merge-10000 是否挂载"

tokenizer = Tokenizer.from_files(str(VOCAB_DIR / "vocab_10000.json"),
                                str(VOCAB_DIR / "merge_10000.txt"),
                                ["<|endoftext|>"])

train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
n_total = len(train_tokens)
print(f"train_tokens: {n_total:,} tokens")

if VAL_BIN is not None:
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    data_limit = None
    print(f"val_tokens  : {len(val_tokens):,} tokens（独立验证集）")
else:
    # 尾部留出当验证集，训练侧同步截断，避免验证样本被训到
    data_limit = n_total - HOLDOUT_TOKENS
    val_tokens = train_tokens[data_limit:]
    print(f"尾部留出 {len(val_tokens):,} tokens 作验证集，训练只用前 {data_limit:,} 个")

# ---- 设备与精度 ----
# 参数和优化器状态保持 FP32，低精度只靠 autocast 做前向。
# 注意：不要把 dtype 直接设成 bf16 —— 参数本身是 bf16 时初始 loss 会从 9.21 变成 20.5。
device = "cuda" if torch.cuda.is_available() else "cpu"
autocast_dtype = None
if device == "cuda":
    major, minor = torch.cuda.get_device_capability()
    # Ampere(8.0) 及以上原生 bf16；T4/P100 没有原生 bf16，就纯 fp32 跑
    if major >= 8:
        autocast_dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}  capability={major}.{minor}")
    print(f"参数精度 fp32，前向 autocast={autocast_dtype}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("没找到 GPU，用 CPU（会非常慢，建议去 Settings 里打开 GPU）")

model = Transformer(VOCAB_SIZE, CONTEXT_LENGTH, D_MODEL, NUM_LAYERS, NUM_HEADS,
                    D_FF, ROPE_THETA, weights=None, device=device, dtype=torch.float32)
n_params = sum(p.numel() for p in model.parameters())
print(f"参数量: {n_params:,}")

# 把前向包进 autocast（参数仍是 fp32）
if autocast_dtype is not None:
    _orig_forward = model.forward

    def _forward_autocast(x, _fwd=_orig_forward, _ac=autocast_dtype):
        with torch.autocast(device_type="cuda", dtype=_ac):
            return _fwd(x)

    model.forward = _forward_autocast

# ---- 显存体检：按实现估峰值，和本地实测标定值对照 ----
# 峰值几乎线性于 batch，主要被 [B,T,V] 那几块（logits + cross_entropy）支配。
# 本地实测标定（torch 计数器）：bs=32->3.27GB  bs=64->6.29GB  bs=128->11.97GB
def est_peak_gb(batch):
    BT = batch * CONTEXT_LENGTH
    td = BT * D_MODEL
    tf = BT * D_FF
    tht = batch * NUM_HEADS * CONTEXT_LENGTH ** 2
    tv = BT * VOCAB_SIZE
    ab, fb = (2, 4) if autocast_dtype is not None else (4, 4)
    block = 2 * (3 * td * fb + td * ab) + 3 * td * ab + tht * fb \
        + 2 * td * ab + 4 * tf * ab + td * ab
    loss = 2 * tv * ab + 2 * tv * fb
    persistent = (block * NUM_LAYERS + loss + n_params * 16)
    transient = tv * ab + 2 * tv * fb
    return (persistent + transient) / 1e9

card_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0
print("\n=== 显存体检 ===")
print(f"  卡显存 {card_gb:.1f} GB | 当前 batch={BATCH_SIZE}")
for b in (32, 64, 96, 128, 160, 192):
    g = est_peak_gb(b)
    mark = "← 当前" if b == BATCH_SIZE else ""
    fit = "装得下" if g < card_gb * 0.92 else ("勉强" if g < card_gb else "装不下")
    print(f"  bs={b:4d}  估峰值 {g:6.2f} GB   {fit:6s} {mark}")
print("  （估算器已按本地实测标定：bs=64 估 7.09 vs 实测 6.29，bs=128 估 13.81 vs 实测 11.97，略保守）")
if est_peak_gb(BATCH_SIZE) > card_gb * 0.92:
    _ok = [b for b in (32, 64, 96, 128, 160, 192) if est_peak_gb(b) <= card_gb * 0.92]
    print(f"  ⚠ 当前 batch 装不进这张卡。会溢出到共享显存 —— 不报错，但吞吐掉 6 倍。")
    print(f"    建议把 BATCH_SIZE 调到 {max(_ok) if _ok else 32}")
else:
    print(f"  ✓ 当前 batch 装得下")

# ---- 试跑 20 步，测真实吞吐并估全程用时 ----
print("\n=== 试跑测速（20 步）===")
import torch as _t
_opt = AdamW(model.parameters(), LR, BETAS, EPS, WEIGHT_DECAY)
_t0 = time.time()
for i in range(20):
    _X, _Y = get_batch(train_tokens, BATCH_SIZE, CONTEXT_LENGTH, device)
    _logits = model.forward(_X)
    _loss = cross_entropy(rearrange(_logits, "batch seq vocab->(batch seq) vocab"),
                          rearrange(_Y, "batch seq->(batch seq)"))
    _opt.zero_grad()
    _loss.backward()
    gradient_clipping(model.parameters(), MAX_NORM)
    _opt.step()
if device == "cuda":
    _t.cuda.synchronize()
_el = time.time() - _t0
_tps = BATCH_SIZE * CONTEXT_LENGTH * 20 / _el
print(f"  {_tps:,.0f} tokens/s（含首步预热，实际会略高）")
print(f"  {ITERATION_STEP} 步 ≈ {BATCH_SIZE*CONTEXT_LENGTH*ITERATION_STEP/_tps/3600:.2f} 小时")
print("  Kaggle 上限约 12 小时；超了就调小 ITERATION_STEP（token 数会变，报告里要写清）")
del _opt
if device == "cuda":
    _t.cuda.empty_cache()
""")

CELL_TRAIN = md(r"""
## 3. 训练

`metrics.jsonl` 每行都 flush，中途断了也留得住已写的结果。
""")

CELL_TRAIN_CODE = code(r"""
model = train_with_log(
    vocab_size=VOCAB_SIZE, context_length=CONTEXT_LENGTH, d_model=D_MODEL,
    num_layers=NUM_LAYERS, num_heads=NUM_HEADS, d_ff=D_FF, out=str(CKPT_PATH),
    batch_size=BATCH_SIZE, iteration_step=ITERATION_STEP,
    data_source=str(TRAIN_BIN),
    warmup_iters=WARMUP_ITERS, cosine_cycle_iters=COSINE_CYCLE_ITERS,
    device=device, dtype=torch.float32, rope_theta=ROPE_THETA,
    lr=LR, min_learning_rate=MIN_LR, betas=BETAS, eps=EPS,
    weight_decay=WEIGHT_DECAY, max_norm=MAX_NORM, save_every=SAVE_EVERY,
    val_data_source=None,
    data_limit=data_limit,
    metrics_path=str(METRICS_PATH),
    log_every=LOG_EVERY, eval_every=EVAL_EVERY, eval_batches=EVAL_BATCHES,
    run_name="tinystories-baseline-lr1e-3",
    extra_config={"vocab_file": str(VOCAB_DIR / "vocab_10000.json"),
                  "merges_file": str(VOCAB_DIR / "merge_10000.txt"),
                  "dataset": "TinyStoriesV2-GPT4-train",
                  "val_source": "val_tokens.bin" if VAL_BIN else "train 尾部留出"},
)
""")

CELL_SUMMARY = md(r"""
## 4. 日志摘要
""")

CELL_SUMMARY_CODE = code(r"""
records = [json.loads(l) for l in open(METRICS_PATH, encoding="utf-8") if l.strip()]
cfg = next(r for r in records if r["type"] == "config")
summ = [r for r in records if r["type"] == "summary"]
steps = [r for r in records if r["type"] == "step"]

print("=== config ===")
for k in ("run_name", "timestamp", "batch_size", "iteration_step", "lr",
          "min_learning_rate", "warmup_iters", "cosine_cycle_iters", "device",
          "dtype", "total_params", "val_source"):
    print(f"  {k:20s} {cfg.get(k)}")

print("\n=== 记录抽样 ===")
step_every = 1000 if len(steps) > 40 else max(1, len(steps) // 10)
print(f"  {'step':>6} {'train_loss':>11} {'val_loss':>10} {'lr':>10} {'wall_s':>9} {'tok/s':>9}")
for r in steps:
    if r["step"] % step_every == 0 or r["step"] == steps[-1]["step"]:
        v = f"{r['val_loss']:.4f}" if r["val_loss"] is not None else "-"
        print(f"  {r['step']:>6} {r['train_loss']:>11.4f} {v:>10} "
              f"{r['lr']:>10.2e} {r['wall_seconds']:>9.1f} {r['tokens_per_second']:>9.0f}")

if summ:
    s = summ[-1]
    print("\n=== summary ===")
    print(f"  用时 {s['wall_seconds']/3600:.2f} 小时，{s['tokens_seen']:,} tokens")
    print(f"  峰值内存 {s['peak_mem_bytes']/1e9:.2f} GB")
    print(f"  最终 train_loss {s.get('final_train_loss_windowed')}")
    if s.get("final_val_loss") is not None:
        print(f"  最终 val_loss   {s['final_val_loss']:.4f}")
""")

CELL_PLOT = md(r"""
## 5. 曲线

loss vs 梯度步数 / loss vs 墙钟时间。中文字体缺了就自动换英文标签。
""")

CELL_PLOT_CODE = code(r"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CJK_FONTS = ["Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
             "WenQuanYi Zen Hei", "Droid Sans Fallback", "AR PL UMing CN",
             "SimHei", "Microsoft YaHei"]
installed = {f.name for f in font_manager.fontManager.ttflist}
cjk = next((n for n in CJK_FONTS if n in installed), None)
if cjk:
    plt.rcParams["font.family"] = ["DejaVu Sans", cjk]
    plt.rcParams["axes.unicode_minus"] = False
else:
    print("没找到中文字体，标签改用英文")

steps = [r for r in records if r["type"] == "step"]
wall_at = {r["step"]: r["wall_seconds"] for r in steps}


def draw(xkey, xlabel, title, out):
    xs = [r[xkey] for r in steps]
    tr = [r["train_loss"] for r in steps]
    val_pts = {}
    for r in steps:
        if r.get("val_loss") is None:
            continue
        s = r.get("val_loss_step", r["step"])
        val_pts[s if xkey == "step" else wall_at.get(s, r["wall_seconds"])] = r["val_loss"]
    vx = sorted(val_pts)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, tr, color="#2B2BFF", lw=2, label="train loss")
    if vx:
        ax.plot(vx, [val_pts[x] for x in vx], "o-", color="#FF5A4E", lw=1.8, ms=4,
                label="val loss")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(title)
    ax.grid(True, color="#E3DDD1", lw=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, format="svg", bbox_inches="tight")
    fig.savefig(str(out).replace(".svg", ".png"), format="png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  ->", out)


draw("step", "gradient step", "Loss vs gradient step" if not cjk else "损失 vs 梯度步数",
     WORK / "loss_vs_step.svg")
draw("wall_seconds", "wall-clock (s)", "Loss vs wall-clock time" if not cjk else "损失 vs 墙钟时间",
     WORK / "loss_vs_wallclock.svg")
""")

CELL_SAVE = md(r"""
## 6. 产物

`/kaggle/working` 下的文件在 notebook 跑完后可以从 Output 里下载。
""")

CELL_SAVE_CODE = code(r"""
import zipfile

for p in sorted(WORK.glob("*")):
    print(f"  {p.name:28s} {p.stat().st_size/1e6:8.2f} MB")

# 打包成一个 zip 方便一次下载
with zipfile.ZipFile(WORK / "tinystories_run.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(WORK.glob("*")):
        if p.suffix in (".jsonl", ".svg", ".png", ".pt"):
            z.write(p, p.name)
print("\nzip:", WORK / "tinystories_run.zip")
""")

CELLS = [
    CELL_CONFIG, CELL_INSTALL, CELL_TRANSFORMER, CELL_BPE,
    CELL_SETUP, CELL_SETUP_CODE,
    CELL_PREP, CELL_PREP_CODE,
    CELL_TRAIN, CELL_TRAIN_CODE,
    CELL_SUMMARY, CELL_SUMMARY_CODE,
    CELL_PLOT, CELL_PLOT_CODE,
    CELL_SAVE, CELL_SAVE_CODE,
]

NB = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.12",
                          "mimetype": "text/x-python",
                          "codemirror_mode": {"name": "ipython", "version": 3},
                          "pygments_lexer": "ipython3",
                          "nbconvert_exporter": "python",
                          "file_extension": ".py"},
        "kaggle": {
            "accelerator": "gpu",
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "sourceType": "notebook",
            "language": "python",
            "dataSources": [
                {"sourceType": "datasetVersion", "sourceId": 16236441},
                {"sourceType": "datasetVersion", "sourceId": 16243043},
            ],
        },
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}


def main():
    OUT.write_text(json.dumps(NB, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {OUT}  ({OUT.stat().st_size/1024:.0f} KB, {len(CELLS)} 个 cell)")


if __name__ == "__main__":
    main()
