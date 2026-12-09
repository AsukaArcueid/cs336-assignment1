"""§3.5 transformer_accounting / §4.3 adamw_accounting 的数值计算。

用法:
    python scripts/accounting.py --out <输出目录>

只做算术，不实例化 GPT-2 XL（PDF 明确要求不要实例化）。
产出:
    <输出目录>/accounting.json
    <输出目录>/accounting.md     可直接贴进报告的表格
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

V = 50257  # GPT-2 词表大小

# (名字, num_layers, d_model, num_heads)
MODELS = [
    ("GPT-2 small", 12, 768, 12),
    ("GPT-2 medium", 24, 1024, 16),
    ("GPT-2 large", 36, 1280, 20),
    ("GPT-2 XL", 48, 1600, 25),
]


def d_ff_for(d_model: int) -> int:
    """PDF: d_ff ≈ 8/3 * d_model，取 64 的倍数。"""
    target = (8 / 3) * d_model
    return int(round(target / 64)) * 64


def param_counts(num_layers: int, d_model: int, d_ff: int) -> dict:
    emb = V * d_model
    attn = 4 * d_model * d_model
    ffn = 3 * d_model * d_ff
    norms = 2 * d_model  # 每层两个 RMSNorm
    per_layer = attn + ffn + norms
    total = emb + emb + per_layer * num_layers + d_model  # token emb + lm_head + blocks + final norm
    return {
        "token_embedding": emb,
        "lm_head": d_model * V,
        "attn_per_layer": attn,
        "ffn_per_layer": ffn,
        "rmsnorm_per_layer": norms,
        "per_layer_total": per_layer,
        "all_layers_total": per_layer * num_layers,
        "final_rmsnorm": d_model,
        "total_trainable": total,
        # 口径：只扣 token embedding，lm_head 仍算“非 embedding”。
        # 与 PDF 对 baseline 的说法一致（vocab10000/d512/4层/16头 下约 17M）。
        "non_embedding": total - emb,
    }


def forward_flops(num_layers: int, d_model: int, d_ff: int, context_length: int) -> dict:
    """单条长度 context_length 的序列，一次前向的矩阵乘 FLOPs（2mnp 规则）。"""
    T, D, F = context_length, d_model, d_ff
    qkv = 3 * 2 * T * D * D                       # Q/K/V 投影
    wo = 2 * T * D * D                           # attention 输出投影
    scores = 2 * T * T * D                       # QK^T（所有头合计）
    weighted_v = 2 * T * T * D                   # softmax 权重加权和 V
    ffn = 3 * 2 * T * D * F                      # w1, w3, w2
    lm_head = 2 * T * D * V
    per_layer = qkv + wo + scores + weighted_v + ffn
    return {
        "qkv_all_layers": qkv * num_layers,
        "attn_output_proj_all_layers": wo * num_layers,
        "attn_scores_all_layers": scores * num_layers,
        "weighted_v_all_layers": weighted_v * num_layers,
        "ffn_all_layers": ffn * num_layers,
        "lm_head": lm_head,
        "total": per_layer * num_layers + lm_head,
        "attn_quadratic_total": (scores + weighted_v) * num_layers,
        "linear_total": (qkv + wo + ffn) * num_layers + lm_head,
    }


def activation_bytes_per_sequence(num_layers: int, d_model: int, d_ff: int,
                                  context_length: int, num_heads: int,
                                  vocab: int = V, bytes_per_elem: int = 4) -> dict:
    """按 PDF §4.3(a) 列出的组件估算单条序列的激活显存（FP32）。

    只算「backward 真正需要保存」的张量，避免重复计数：
      每层 8·T·D + 4·T·F + 2·H·T²
        - x1  : 第一个 RMSNorm 的输入
        - n1  : 第一个 RMSNorm 的输出（QKV 投影的输入）
        - Q/K/V [T,D]×3
        - 分数 [H,T,T] 与 softmax 概率 [H,T,T]
        - context [T,D]：合头后的注意力输出（Wo 的输入）
        - x2  : 第一个残差加法的输出 = 第二个 RMSNorm 的输入
        - n2  : 第二个 RMSNorm 的输出
        - FFN: w1/w3 输出 [T,F]×2、SiLU 门控 [T,F]、逐元素积 [T,F]
      不计入（反向不需要）：
        - Wo 的输出、FFN 的输出（残差加法的 backward 不用它的输入）
        - 残差加法的「输入」另行计（就是上面的 x1 / x2），不重复计
      末尾: final RMSNorm 的输入与输出 [T,D]×2、logits [T,V]、
            cross-entropy 的 softmax [T,V]
    """
    T, D, F, H = context_length, d_model, d_ff, num_heads
    td = T * D
    tf = T * F
    tht = H * T * T
    tv = T * vocab

    per_layer = {
        "rmsnorm_1_in": td,        # x1
        "rmsnorm_1_out": td,       # n1
        "attn_qkv": 3 * td,        # Q, K, V
        "attn_scores": tht,        # QK^T
        "attn_softmax": tht,       # softmax 概率
        "attn_context": td,        # 合头后的 context（Wo 的输入）
        "rmsnorm_2_in": td,        # x2 = 残差加法输出
        "rmsnorm_2_out": td,       # n2
        "ffn_gate_w1": tf,
        "ffn_gate_w3": tf,
        "ffn_silu": tf,
        "ffn_product": tf,
    }
    layer_total = sum(per_layer.values())
    final = {
        "final_rmsnorm_in": td,    # 末层块输出 x3
        "final_rmsnorm_out": td,   # n3
        "logits": tv,
        "cross_entropy_softmax": tv,
    }
    return {
        "elements_per_layer": per_layer,
        "elements_per_layer_total": layer_total,
        "elements_final": final,
        "elements_final_total": sum(final.values()),
        "elements_total": layer_total * num_layers + sum(final.values()),
        "bytes_total": (layer_total * num_layers + sum(final.values())) * bytes_per_elem,
    }


def adamw_accounting(params_total: int, act_bytes_per_seq: int, mem_budget_bytes: int,
                     num_layers: int, d_model: int, d_ff: int, context_length: int,
                     num_heads: int) -> dict:
    p_bytes = params_total * 4
    total_state = 4 * p_bytes  # 参数 + 梯度 + m + v
    free = mem_budget_bytes - total_state
    max_batch = free / act_bytes_per_seq if act_bytes_per_seq else 0.0
    return {
        "params_bytes": p_bytes,
        "grads_bytes": p_bytes,
        "adam_m_bytes": p_bytes,
        "adam_v_bytes": p_bytes,
        "state_total_bytes": total_state,
        "free_for_activations": free,
        "activation_bytes_per_sequence": act_bytes_per_seq,
        "max_batch_size_float": max_batch,
        "max_batch_size_int": int(max_batch),
    }


def mfu_hours(params_total: int, batch_size: int, context_length: int,
              num_layers: int, d_model: int, d_ff: int, num_heads: int,
              steps: int, peak_tflops: float, mfU: float) -> dict:
    """单张 H100，按 MFU 折算的 400K 步训练时长。"""
    f = forward_flops(num_layers, d_model, d_ff, context_length)
    tokens_per_step = batch_size * context_length
    fwd = f["total"] * batch_size
    bwd = 2 * fwd
    total_step = fwd + bwd
    # AdamW 自身的算力：每个参数约 12 次浮点运算
    opt_step = 12 * params_total
    per_step = total_step + opt_step
    effective_tflops = peak_tflops * mfU
    seconds = per_step / (effective_tflops * 1e12)
    return {
        "tokens_per_step": tokens_per_step,
        "forward_flops_per_step": fwd,
        "backward_flops_per_step": bwd,
        "optimizer_flops_per_step": opt_step,
        "total_flops_per_step": per_step,
        "effective_tflops": effective_tflops,
        "seconds_per_step": seconds,
        "hours_for_steps": seconds * steps / 3600,
        "days_for_steps": seconds * steps / 86400,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--long-ctx", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--mem-gb", type=float, default=80.0)
    ap.add_argument("--peak-tflops", type=float, default=495.0)
    ap.add_argument("--mfu", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"models": {}}

    for name, L, D, H in MODELS:
        F = d_ff_for(D)
        pc = param_counts(L, D, F)
        fl = forward_flops(L, D, F, args.ctx)
        act = activation_bytes_per_sequence(L, D, F, args.ctx, H)
        result["models"][name] = {
            "num_layers": L, "d_model": D, "num_heads": H, "d_ff": F,
            "context_length": args.ctx,
            "params": pc,
            "params_memory_fp32_gb": pc["total_trainable"] * 4 / 1e9,
            "flops": fl,
            "flops_share": {
                "qkv": fl["qkv_all_layers"] / fl["total"],
                "attn_quadratic": fl["attn_quadratic_total"] / fl["total"],
                "ffn": fl["ffn_all_layers"] / fl["total"],
                "lm_head": fl["lm_head"] / fl["total"],
            },
            "activation_bytes_per_sequence": act["bytes_total"],
        }

    xl = result["models"]["GPT-2 XL"]
    result["gpt2_xl_accounting"] = {
        "params": xl["params"],
        "params_fp32_gb": xl["params_memory_fp32_gb"],
        "flops_per_sequence_forward": xl["flops"]["total"],
        "flops_tflop_per_sequence_forward": xl["flops"]["total"] / 1e12,
    }

    # (e) 长上下文
    L, D, H = 48, 1600, 25
    F = d_ff_for(D)
    short = forward_flops(L, D, F, args.ctx)
    long = forward_flops(L, D, F, args.long_ctx)
    result["long_context"] = {
        "ctx": args.ctx,
        "ctx_long": args.long_ctx,
        "short_total": short["total"],
        "long_total": long["total"],
        "short_attn_share": short["attn_quadratic_total"] / short["total"],
        "long_attn_share": long["attn_quadratic_total"] / long["total"],
        "long_flops_tflop": long["total"] / 1e12,
    }

    # adamw accounting
    act = activation_bytes_per_sequence(L, D, F, args.ctx, H)
    result["adamw_accounting"] = adamw_accounting(
        params_total=xl["params"]["total_trainable"],
        act_bytes_per_seq=act["bytes_total"],
        mem_budget_bytes=int(args.mem_gb * 1e9),
        num_layers=L, d_model=D, d_ff=F, context_length=args.ctx, num_heads=H,
    )
    result["adamw_accounting"]["mem_budget_gb"] = args.mem_gb
    result["adamw_accounting"]["params_16P_bytes"] = 16 * xl["params"]["total_trainable"]

    # MFU
    result["mfu"] = mfu_hours(
        params_total=xl["params"]["total_trainable"],
        batch_size=args.batch, context_length=args.ctx,
        num_layers=L, d_model=D, d_ff=F, num_heads=H,
        steps=args.steps, peak_tflops=args.peak_tflops, mfU=args.mfu,
    )
    result["mfu"]["steps"] = args.steps
    result["mfu"]["batch_size"] = args.batch
    result["mfu"]["peak_tflops"] = args.peak_tflops
    result["mfu"]["mfu"] = args.mfu

    (out_dir / "accounting.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # markdown 表格
    md = ["# 资源核算（脚本生成）", ""]
    md.append("## 参数量（GPT-2 XL，vocab=50257, ctx=1024, 48 层, d_model=1600, 25 头, d_ff=%d）" % d_ff_for(1600))
    p = xl["params"]
    md.append("")
    md.append("| 组件 | 参数量 |")
    md.append("|---|---:|")
    md.append(f"| token embedding | {p['token_embedding']:,} |")
    md.append(f"| lm_head | {p['lm_head']:,} |")
    md.append(f"| 每层 attention (Q,K,V,O) | {p['attn_per_layer']:,} |")
    md.append(f"| 每层 FFN (w1,w2,w3) | {p['ffn_per_layer']:,} |")
    md.append(f"| 每层 2×RMSNorm | {p['rmsnorm_per_layer']:,} |")
    md.append(f"| 每层合计 | {p['per_layer_total']:,} |")
    md.append(f"| 48 层合计 | {p['all_layers_total']:,} |")
    md.append(f"| final RMSNorm | {p['final_rmsnorm']:,} |")
    md.append(f"| **总计** | **{p['total_trainable']:,}** |")
    md.append(f"| 其中非 embedding | {p['non_embedding']:,} |")
    md.append(f"| FP32 显存 | {xl['params_memory_fp32_gb']:.2f} GB |")
    md.append("")

    md.append("## 前向 FLOPs 分解（单条 1024 token 序列）")
    fl = xl["flops"]
    md.append("")
    md.append("| 组件 | FLOPs | 占比 |")
    md.append("|---|---:|---:|")
    for key, label in [("qkv_all_layers", "QKV 投影"),
                       ("attn_output_proj_all_layers", "Wo 输出投影"),
                       ("attn_scores_all_layers", "QKᵀ"),
                       ("weighted_v_all_layers", "加权 V"), ("ffn_all_layers", "FFN"),
                       ("lm_head", "LM head")]:
        md.append(f"| {label} | {fl[key]:.4e} | {fl[key]/fl['total']*100:.1f}% |")
    md.append(f"| **合计** | **{fl['total']:.4e}** ({fl['total']/1e12:.2f} TFLOP) | 100% |")
    md.append("")

    md.append("## 不同规模对比（ctx=1024）")
    md.append("")
    md.append("| 模型 | 层 | d_model | d_ff | 参数量 | 前向 TFLOP/序列 | FFN 占比 | attention(T²) 占比 | LM head 占比 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, _, _, _ in MODELS:
        m = result["models"][name]
        md.append(
            f"| {name} | {m['num_layers']} | {m['d_model']} | {m['d_ff']} | "
            f"{m['params']['total_trainable']:,} | {m['flops']['total']/1e12:.2f} | "
            f"{m['flops_share']['ffn']*100:.1f}% | {m['flops_share']['attn_quadratic']*100:.1f}% | "
            f"{m['flops_share']['lm_head']*100:.1f}% |"
        )
    md.append("")

    md.append("## 显存与 batch size（AdamW，GPT-2 XL，ctx=1024，FP32）")
    a = result["adamw_accounting"]
    md.append("")
    md.append("| 项 | 字节 | GB |")
    md.append("|---|---:|---:|")
    md.append(f"| 参数 | {a['params_bytes']:,} | {a['params_bytes']/1e9:.2f} |")
    md.append(f"| 梯度 | {a['grads_bytes']:,} | {a['grads_bytes']/1e9:.2f} |")
    md.append(f"| AdamW m | {a['adam_m_bytes']:,} | {a['adam_m_bytes']/1e9:.2f} |")
    md.append(f"| AdamW v | {a['adam_v_bytes']:,} | {a['adam_v_bytes']/1e9:.2f} |")
    md.append(f"| **状态合计** | **{a['state_total_bytes']:,}** | **{a['state_total_bytes']/1e9:.2f}** |")
    md.append(f"| 单条序列激活 | {a['activation_bytes_per_sequence']:,} | {a['activation_bytes_per_sequence']/1e9:.2f} |")
    md.append(f"| 80GB 剩余 | {a['free_for_activations']:,} | {a['free_for_activations']/1e9:.2f} |")
    md.append("")
    md.append(f"→ 80GB 内最大 batch size ≈ {a['max_batch_size_float']:.2f}，取整 **{a['max_batch_size_int']}**")
    md.append("")

    lc = result["long_context"]
    md.append("## 长上下文（GPT-2 XL）")
    md.append("")
    md.append("| ctx | 前向 TFLOP/序列 | attention(T²) 占比 |")
    md.append("|---:|---:|---:|")
    md.append(f"| {lc['ctx']} | {lc['short_total']/1e12:.2f} | {lc['short_attn_share']*100:.1f}% |")
    md.append(f"| {lc['ctx_long']} | {lc['long_total']/1e12:.2f} | {lc['long_attn_share']*100:.1f}% |")
    md.append("")

    mf = result["mfu"]
    md.append("## MFU 折算（H100, 峰值 495 TFLOP/s, MFU 50%）")
    md.append("")
    md.append(f"- 每步处理 token: {mf['tokens_per_step']:,}")
    md.append(f"- 每步 FLOPs（前向+反向+优化器）: {mf['total_flops_per_step']:.4e}")
    md.append(f"- 每步耗时: {mf['seconds_per_step']:.2f} s")
    md.append(f"- {mf['steps']:,} 步总时长: **{mf['hours_for_steps']:.0f} 小时**（{mf['days_for_steps']:.1f} 天）")
    md.append("")

    (out_dir / "accounting.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n写入 {out_dir/'accounting.json'} 与 {out_dir/'accounting.md'}")


if __name__ == "__main__":
    main()
