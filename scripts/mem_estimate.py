#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""估算训练一步的峰值显存（按 cs336_basics/transformer.py 的实际实现推）。

    python scripts/mem_estimate.py            # 默认 GPT-2 XL 形状的 TinyStories 配置
    python scripts/mem_estimate.py --batch 256

为什么不能直接拿 torch.cuda.max_memory_allocated 定容量：
那个计数器是准的（实测 bs=128 -> 11.97 GB），但本地是 WSL2 共享显存：
需求超过卡上 8.55 GB 时 CUDA 分配会溢到主机内存，**不报 OOM 但吞吐掉 6 倍**
（实测 bs=64: 60,756 tok/s -> bs=128: 9,568 tok/s）。
所以容量必须按物理显存算，溢出会静默地变成极慢而不是报错。
这里按实现逐项推，再和实测标定值对照。

推导依据（都是 transformer.py 里的实际行为）：
  * scaled_dot_product_attention 是手写的：QK 矩阵、masked_fill、softmax 都物化
    [B,H,T,T]，其中 softmax 输出在 autocast 下是 fp32，且要留到 backward。
  * cross_entropy 里 torch.exp 在 autocast 策略下转 fp32，[B*T,V] 会留两份
    （logits 本身 bf16，exp 输出 fp32）。
  * RMSNorm 内部 x.to(float32) 会留一份 fp32 副本。
  * 每个 block 保存 8 个 [B,T,d] + 4 个 [B,T,d_ff] 的 bf16 激活。
"""

from __future__ import annotations

import argparse

MB = 1e6
GB = 1e9


def estimate(batch=128, ctx=256, d_model=512, d_ff=1344, num_heads=16,
             num_layers=4, vocab=10000, n_params=22696448,
             dtype_bytes=2, fp32_bytes=4):
    """返回 (持续占用 GB, 峰值 GB, 逐项 dict)。"""
    BT = batch * ctx
    td = BT * d_model            # [B,T,d] 元素数
    tf = BT * d_ff               # [B,T,d_ff]
    tht = batch * num_heads * ctx * ctx   # [B,H,T,T]
    tv = BT * vocab              # [B,T,V]

    items = {}

    # ---- 每个 transformer block ----
    block = {}
    # 每个 RMSNorm 留下：fp32 的 x、fp32 的 square、fp32 的商、bf16 的输出
    block["RMSNorm fp32 副本 ×2"] = 2 * (3 * td * fp32_bytes + td * dtype_bytes)
    block["Q/K/V"] = 3 * td * dtype_bytes
    block["注意力 softmax 概率 (fp32)"] = tht * fp32_bytes
    block["注意力 context"] = td * dtype_bytes
    block["Wo 输出"] = td * dtype_bytes
    block["残差输出 x2"] = td * dtype_bytes
    block["FFN 四个中间量"] = 4 * tf * dtype_bytes
    block["w2 输出"] = td * dtype_bytes
    items["每层 block"] = sum(block.values())

    # ---- 损失 ----
    loss = {}
    loss["lm_head logits (bf16)"] = tv * dtype_bytes
    loss["减去 max 后的副本 (bf16)"] = tv * dtype_bytes
    loss["exp 的 fp32 输入副本"] = tv * fp32_bytes
    loss["exp 输出 (fp32, 留到 backward)"] = tv * fp32_bytes
    items["损失部分"] = sum(loss.values())

    # ---- 参数 / 梯度 / 优化器状态 ----
    items["参数+梯度+m+v (fp32)"] = n_params * 4 * fp32_bytes

    persistent = sum(items.values())

    # ---- 瞬时峰值：backward 时 logits 的梯度 + exp 的中间量同时在 ----
    # backward 时 max 的 zeros_like、exp 的 grad 输入会同时在
    transient = tv * dtype_bytes + tv * fp32_bytes + tv * fp32_bytes
    peak = persistent + transient

    detail = {k: v / GB for k, v in items.items()}
    detail.update({"_每层明细": {k: v / GB for k, v in block.items()}})
    detail.update({"_损失明细": {k: v / GB for k, v in loss.items()}})
    return persistent / GB, peak / GB, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=10000)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--d-ff", type=int, default=1344)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--params", type=int, default=22696448)
    args = ap.parse_args()

    print(f"配置: batch={args.batch} ctx={args.ctx} vocab={args.vocab} "
          f"d={args.d_model} d_ff={args.d_ff} heads={args.heads} layers={args.layers}")
    pers, peak, d = estimate(args.batch, args.ctx, args.d_model, args.d_ff,
                             args.heads, args.layers, args.vocab, args.params)
    print("\n--- 持续占用（跨 step 保留） ---")
    for k, v in d.items():
        if not k.startswith("_"):
            print(f"  {k:34s} {v:7.3f} GB")
    print(f"  {'合计持续':34s} {pers:7.3f} GB")
    print(f"\n峰值（含 backward 瞬时）: {peak:.3f} GB")

    # 本地实测标定（torch 计数器，即真实分配量）：
    #   bs=32 -> 3.27 GB   bs=64 -> 6.29 GB   bs=128 -> 11.97 GB
    # 近似线性：peak_GB ≈ 1.03 + 0.1024 * batch
    print("\n--- 各 batch 的峰值（理论） ---")
    for b in (32, 64, 96, 128, 160, 192, 256):
        _, pk, _ = estimate(b, args.ctx, args.d_model, args.d_ff, args.heads,
                            args.layers, args.vocab, args.params)
        fit = ""
        for card, name in ((8.55, "本地"), (16, "T4/P100"), (24, "L4")):
            fit += f"  {name}:{'✓' if pk < card else '✗'}"
        print(f"  bs={b:4d}  理论 {pk:6.2f} GB   实测标定 {1.03+0.1024*b:6.2f} GB{fit}")


if __name__ == "__main__":
    main()
