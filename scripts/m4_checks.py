"""M4 的三个必做检查（秒级）：固定 batch 过拟合、断点恢复一致性、梯度累积 vs 大 batch。

用法:
    python scripts/m4_checks.py --out <输出目录> [--device cuda]

产出:
    <输出目录>/m4_checks.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cs336_basics.transformer import (  # noqa: E402
    AdamW,
    Transformer,
    cross_entropy,
    get_batch,
    gradient_clipping,
    load_checkpoint,
    save_checkpoint,
)

CFG = dict(vocab_size=10000, context_length=64, d_model=64, num_layers=2,
           num_heads=2, d_ff=128, rope_theta=10000.0)


def build(seed: int = 0):
    torch.manual_seed(seed)
    model = Transformer(**CFG, weights=None)
    opt = AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-2)
    return model, opt


def loss_of(model, x, y):
    logits = model(x)
    return cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def fixed_batch(data, batch_size, ctx, device, seed):
    torch.manual_seed(seed)
    return get_batch(data, batch_size, ctx, device)


def overfit_fixed_batch(data, device, steps=120) -> dict:
    """同一批数据反复训练，loss 应显著下降（理想情况接近 0）。"""
    model, opt = build()
    model.to(device)
    x, y = fixed_batch(data, 8, CFG["context_length"], device, seed=123)
    losses = []
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = loss_of(model, x, y)
        opt.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    dt = time.perf_counter() - t0
    return {
        "steps": steps,
        "batch_shape": list(x.shape),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses_every_10": losses[::10],
        "drop_factor": losses[0] / losses[-1] if losses[-1] else None,
        "seconds": dt,
        "note": "同一批数据反复训练，loss 从 ln(V)=%.3f 量级降到接近 0 说明模型能记住这批数据。%d"
                % (np.log(CFG["vocab_size"]), 0),
    }


def resume_consistency(data, device, ckpt_path: Path) -> dict:
    """连续训练 N 步 vs 训练一半→存盘→恢复→再训练一半，结果应一致。"""
    # (a) 连续 6 步
    model_a, opt_a = build()
    model_a.to(device)
    x, y = fixed_batch(data, 8, CFG["context_length"], device, seed=123)
    losses_a = []
    for _ in range(6):
        loss = loss_of(model_a, x, y)
        opt_a.zero_grad()
        loss.backward()
        gradient_clipping(model_a.parameters(), 1.0)
        opt_a.step()
        losses_a.append(float(loss.item()))
    params_a = torch.cat([p.detach().reshape(-1) for p in model_a.parameters()])

    # (b) 3 步 → 存盘 → 新模型/优化器 → 加载 → 再 3 步
    model_b, opt_b = build()
    model_b.to(device)
    losses_b = []
    for _ in range(3):
        loss = loss_of(model_b, x, y)
        opt_b.zero_grad()
        loss.backward()
        gradient_clipping(model_b.parameters(), 1.0)
        opt_b.step()
        losses_b.append(float(loss.item()))
    if ckpt_path.exists():
        ckpt_path.unlink()
    save_checkpoint(model_b, opt_b, 3, str(ckpt_path))

    model_c, opt_c = build()
    model_c.to(device)
    iteration = load_checkpoint(str(ckpt_path), model_c, opt_c)
    for _ in range(3):
        loss = loss_of(model_c, x, y)
        opt_c.zero_grad()
        loss.backward()
        gradient_clipping(model_c.parameters(), 1.0)
        opt_c.step()
        losses_b.append(float(loss.item()))
    params_c = torch.cat([p.detach().reshape(-1) for p in model_c.parameters()])

    diff = float((params_a - params_c).abs().max())
    return {
        "checkpoint": str(ckpt_path),
        "restored_iteration": int(iteration),
        "continuous_losses": losses_a,
        "resumed_losses": losses_b,
        "final_loss_continuous": losses_a[-1],
        "final_loss_resumed": losses_b[-1],
        "final_loss_abs_diff": abs(losses_a[-1] - losses_b[-1]),
        "max_abs_param_diff": diff,
        "identical": diff == 0.0,
        "note": "恢复时必须同时还原模型权重、优化器动量(m,v)与步数 t，否则续训轨迹会偏离。",
    }


def accumulation_vs_big_batch(data, device) -> dict:
    """梯度累积（多个 micro-batch）与一次性大 batch 的对照。"""
    torch.manual_seed(7)
    x_big, y_big = fixed_batch(data, 8, CFG["context_length"], device, seed=999)

    # (a) 一次大 batch
    model_a, opt_a = build()
    model_a.to(device)
    loss_a = loss_of(model_a, x_big, y_big)
    opt_a.zero_grad()
    loss_a.backward()
    grads_a = torch.cat([p.grad.detach().reshape(-1).clone() for p in model_a.parameters()])
    grad_norm_a = float(grads_a.norm(2))
    opt_a.step()
    params_a = torch.cat([p.detach().reshape(-1) for p in model_a.parameters()])

    # (b) 4 个 micro-batch（每个 2 条），loss/4 后反传，累积完只更新一次
    model_b, opt_b = build()
    model_b.to(device)
    micro = 8
    size = 2
    losses = []
    opt_b.zero_grad()
    for i in range(micro // size):
        xl, yl = x_big[i * size:(i + 1) * size], y_big[i * size:(i + 1) * size]
        loss = loss_of(model_b, xl, yl) / (micro // size)
        loss.backward()
        losses.append(float(loss.item()))
    grads_b = torch.cat([p.grad.detach().reshape(-1).clone() for p in model_b.parameters()])
    grad_norm_b = float(grads_b.norm(2))
    opt_b.step()
    params_b = torch.cat([p.detach().reshape(-1) for p in model_b.parameters()])

    cos = float(torch.nn.functional.cosine_similarity(grads_a, grads_b, dim=0))
    return {
        "big_batch": {"batch": 8, "loss": float(loss_a.item()),
                       "grad_l2_norm": grad_norm_a},
        "accumulated": {"micro_batches": micro // size, "micro_batch_size": size,
                        "micro_losses": losses, "grad_l2_norm": grad_norm_b},
        "grad_cosine_similarity": cos,
        "max_abs_grad_diff": float((grads_a - grads_b).abs().max()),
        "max_abs_param_diff_after_step": float((params_a - params_b).abs().max()),
        "note": "梯度累积与一次大 batch 在数学上等价（都是把样本平均），"
                "差异只来自浮点累加顺序；显存上累积更省，因为激活不需要一次性放大。",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tokens", default=str(REPO / "data/train_tokens.bin"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.memmap(args.tokens, dtype=np.uint16, mode="r")
    device = args.device

    record = {
        "overfit_fixed_batch": overfit_fixed_batch(data, device),
        "resume_consistency": resume_consistency(data, device, out_dir / "resume_test.pt"),
        "accumulation_vs_big_batch": accumulation_vs_big_batch(data, device),
    }
    (out_dir / "m4_checks.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    o = record["overfit_fixed_batch"]
    print("== 固定 batch 过拟合 ==")
    print(f"  初始 loss={o['initial_loss']:.4f}  最终 loss={o['final_loss']:.4f}  "
          f"下降 {o['drop_factor']:.1f} 倍  ({o['seconds']:.1f}s)")
    print(f"  每 10 步: {['%.4f' % v for v in o['losses_every_10']]}")

    r = record["resume_consistency"]
    print("\n== 断点恢复一致性 ==")
    print(f"  连续 6 步: {[round(v, 6) for v in r['continuous_losses']]}")
    print(f"  3+恢复+3:  {[round(v, 6) for v in r['resumed_losses']]}")
    print(f"  最终 loss 差={r['final_loss_abs_diff']:.3e}  参数最大差={r['max_abs_param_diff']:.3e}  "
          f"完全一致={r['identical']}")

    a = record["accumulation_vs_big_batch"]
    print("\n== 梯度累积 vs 大 batch ==")
    print(f"  大 batch(8) loss={a['big_batch']['loss']:.4f} grad范数={a['big_batch']['grad_l2_norm']:.4f}")
    print(f"  累积(4×2)   loss={['%.4f' % v for v in a['accumulated']['micro_losses']]} "
          f"grad范数={a['accumulated']['grad_l2_norm']:.4f}")
    print(f"  梯度余弦相似度={a['grad_cosine_similarity']:.10f}  "
          f"梯度最大差={a['max_abs_grad_diff']:.3e}  更新后参数最大差={a['max_abs_param_diff_after_step']:.3e}")

    print(f"\n写入 {out_dir / 'm4_checks.json'}")


if __name__ == "__main__":
    main()
