"""M2 的验证性检查：因果性、梯度有限性、单个 Transformer block 的参数量与矩阵形状。

用法:
    python scripts/model_checks.py --out <输出目录>

产出:
    <输出目录>/model_checks.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from cs336_basics.transformer import Transformer, TransformerBlock, cross_entropy  # noqa: E402


def build(vocab_size=256, context_length=16, d_model=64, num_layers=2, num_heads=4, d_ff=128, seed=0):
    torch.manual_seed(seed)
    model = Transformer(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=10000.0,
        weights=None,
    )
    model.eval()
    return model


def causality_check(model, context_length=16, vocab_size=256) -> dict:
    """改未来 token，前面的输出必须完全不变（causal mask）。"""
    torch.manual_seed(1234)
    ids = torch.randint(0, vocab_size, (1, context_length))
    with torch.no_grad():
        base = model(ids)

    # 只改最后一个 token
    ids2 = ids.clone()
    ids2[0, -1] = (ids2[0, -1] + 1) % vocab_size
    with torch.no_grad():
        changed_last = model(ids2)

    diff_prefix = (base[0, :-1] - changed_last[0, :-1]).abs().max().item()
    diff_last = (base[0, -1] - changed_last[0, -1]).abs().max().item()

    # 喂更长的序列：前 context_length-1 个位置的 logits 也要一致
    torch.manual_seed(1234)
    longer = torch.randint(0, vocab_size, (1, context_length + 1))
    longer[0, :context_length] = ids[0]
    with torch.no_grad():
        out_long = model(longer)
    diff_long = (base[0, :-1] - out_long[0, : context_length - 1]).abs().max().item()

    return {
        "max_abs_diff_prefix_when_last_token_changes": diff_prefix,
        "max_abs_diff_last_position": diff_last,
        "max_abs_diff_prefix_with_longer_input": diff_long,
        "prefix_invariant": diff_prefix < 1e-4 and diff_long < 1e-4,
        "note": "只有最后一个位置的输出可以改变；其余位置必须逐位相同（浮点误差内）。",
    }


def gradient_check(model, vocab_size=256, context_length=16) -> dict:
    torch.manual_seed(7)
    ids = torch.randint(0, vocab_size, (2, context_length))
    targets = torch.randint(0, vocab_size, (2, context_length))
    logits = model(ids)
    loss = cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    loss.backward()

    total, nonfinite, missing = 0, [], []
    max_abs, min_abs = 0.0, float("inf")
    for name, p in model.named_parameters():
        if p.grad is None:
            missing.append(name)
            continue
        total += 1
        if not torch.isfinite(p.grad).all():
            nonfinite.append(name)
        max_abs = max(max_abs, float(p.grad.abs().max()))
        min_abs = min(min_abs, float(p.grad.abs().min()))

    # 没有梯度的参数是否可解释：最后一层 RMSNorm 的 g 若为 0 梯度说明没有通路
    return {
        "loss": float(loss.item()),
        "num_params_with_grad": total,
        "num_params_without_grad": len(missing),
        "params_without_grad": missing,
        "non_finite_grad_params": nonfinite,
        "max_abs_grad": max_abs,
        "min_abs_grad": min_abs,
        "all_finite": not nonfinite,
    }


def block_shapes(d_model=512, num_heads=16, d_ff=1344, context_length=256) -> dict:
    block = TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff,
                             max_seq_len=context_length, theta=10000.0, weights=None)
    shapes = {name: list(p.shape) for name, p in block.named_parameters()}
    total = sum(p.numel() for p in block.parameters())
    d_k = d_model // num_heads
    T = context_length
    per_seq = {
        "Q/K/V/O 投影": [f"({T},{d_model}) @ ({d_model},{d_model})", "4 次", 4 * 2 * T * d_model * d_model],
        "注意力分数 QKᵀ": [f"({T},{d_k}) @ ({d_k},{T}) × {num_heads} 头", "1 次", 2 * T * T * d_model],
        "加权求和 V": [f"({T},{T}) @ ({T},{d_k}) × {num_heads} 头", "1 次", 2 * T * T * d_model],
        "FFN w1/w3": [f"({T},{d_model}) @ ({d_model},{d_ff})", "2 次", 2 * 2 * T * d_model * d_ff],
        "FFN w2": [f"({T},{d_ff}) @ ({d_ff},{d_model})", "1 次", 2 * T * d_ff * d_model],
    }
    return {
        "config": {"d_model": d_model, "num_heads": num_heads, "d_k": d_k, "d_ff": d_ff,
                   "context_length": context_length},
        "parameter_shapes": shapes,
        "total_parameters": total,
        "formula_4D2_plus_3DF_plus_2D": 4 * d_model * d_model + 3 * d_model * d_ff + 2 * d_model,
        "formula_matches": total == 4 * d_model * d_model + 3 * d_model * d_ff + 2 * d_model,
        "matmul_shapes_and_flops_per_sequence": per_seq,
        "attn_flops_grow_with_T_squared": ["注意力分数 QKᵀ", "加权求和 V"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build()
    record = {
        "causality": causality_check(model),
        "gradients": gradient_check(model),
        "transformer_block": block_shapes(),
    }
    (out_dir / "model_checks.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("== 因果性 ==")
    print(json.dumps(record["causality"], ensure_ascii=False, indent=2))
    print("\n== 梯度 ==")
    print(json.dumps(record["gradients"], ensure_ascii=False, indent=2))
    print("\n== 单个 block ==")
    bs = record["transformer_block"]
    print(f"参数量 {bs['total_parameters']:,}  公式 4D²+3DF+2D = {bs['formula_4D2_plus_3DF_plus_2D']:,}  一致={bs['formula_matches']}")
    for name, p in bs["parameter_shapes"].items():
        print(f"  {name}: {p}")
    print(f"\n写入 {out_dir / 'model_checks.json'}")


if __name__ == "__main__":
    main()
