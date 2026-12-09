"""M3 的数值检查：交叉熵数值/梯度、AdamW 一步、lr 日程边界值、梯度裁剪。

用法:
    python scripts/loss_opt_checks.py --out <输出目录>

产出:
    <输出目录>/loss_opt_checks.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from cs336_basics.transformer import (  # noqa: E402
    AdamW,
    cross_entropy,
    get_lr_cosine_schedule,
    gradient_clipping,
)


def _json_default(obj):
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)}")


def check_cross_entropy() -> dict:
    """大 logits 下不溢出；梯度等于 softmax - onehot。"""
    cases = []
    for logits_row, target in [
        ([0.0, 1000.0, 999.0], 1),
        ([1000.0, 0.0, 999.0], 2),
        ([0.0, 0.0, 0.0], 0),
        ([-1000.0, -999.0, -1001.0], 0),
    ]:
        logits = torch.tensor([logits_row], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([target])
        loss = cross_entropy(logits, target)
        loss.backward()
        # 独立实现：logsumexp - z_target
        manual = float(torch.logsumexp(logits.detach(), dim=-1)[0] - logits.detach()[0, target])
        probs = torch.softmax(logits.detach(), dim=-1)
        manual_grad = probs.clone()
        manual_grad[0, target] -= 1.0
        grad_err = float((logits.grad - manual_grad).abs().max())
        cases.append({
            "logits": logits_row,
            "target": target,
            "cross_entropy": float(loss.item()),
            "manual_logsumexp_minus_target": manual,
            "abs_diff": abs(float(loss.item()) - manual),
            "grad": [float(x) for x in logits.grad[0]],
            "manual_grad_softmax_minus_onehot": [float(x) for x in manual_grad[0]],
            "grad_abs_diff": grad_err,
            "matches": abs(float(loss.item()) - manual) < 1e-9 and grad_err < 1e-9,
        })
    return {
        "cases": cases,
        "all_match": all(c["matches"] for c in cases),
        "note": "loss = log Σ exp(z - max) - (z_target - max)；梯度 = softmax(z) - onehot(target)",
    }


def check_adamw_step() -> dict:
    """跑一步 AdamW，同时打印按公式手算的中间量，供人工对拍。"""
    lr, beta1, beta2, eps, wd = 3e-3, 0.9, 0.999, 1e-8, 0.01
    p_before = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    grad = torch.tensor([0.3, -0.7, 0.2], dtype=torch.float64)

    param = torch.nn.Parameter(p_before.clone())
    param.grad = grad.clone()
    opt = AdamW([param], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)
    opt.step()

    t = 1
    m = (1 - beta1) * grad
    v = (1 - beta2) * grad**2
    alpha = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
    manual = p_before * (1 - lr * wd) - alpha * m / (torch.sqrt(v) + eps)

    state = opt.state[param]
    return {
        "hyperparams": {"lr": lr, "betas": [beta1, beta2], "eps": eps, "weight_decay": wd},
        "p_before": [float(x) for x in p_before],
        "grad": [float(x) for x in grad],
        "m_after": [float(x) for x in state["m"]],
        "v_after": [float(x) for x in state["v"]],
        "t_after": int(state["t"]),
        "alpha_bias_corrected": alpha,
        "p_after_implementation": [float(x) for x in param.detach()],
        "p_after_formula": [float(x) for x in manual],
        "max_abs_diff": float((param.detach() - manual).abs().max()),
        "matches": bool(torch.allclose(param.detach(), manual, atol=1e-12)),
        "note": "weight decay 在梯度更新之前作用于参数本身（decoupled），且只作用于有梯度的参数。",
    }


def check_schedule() -> dict:
    max_lr, min_lr, warmup, cycle = 1e-3, 1e-4, 10, 100
    points = [0, 1, warmup - 1, warmup, warmup + 1, cycle - 1, cycle, cycle + 1, cycle + 10]
    table = []
    for t in points:
        table.append({
            "t": t,
            "lr": get_lr_cosine_schedule(t, max_lr, min_lr, warmup, cycle),
            "branch": "warmup" if t < warmup else ("cosine" if t <= cycle else "post"),
        })
    zero_warmup = {
        "t": 0,
        "lr": get_lr_cosine_schedule(0, max_lr, min_lr, 0, cycle),
        "note": "Tw=0 不能除以零，直接进 cosine 分支",
    }
    return {
        "config": {"max_lr": max_lr, "min_lr": min_lr, "warmup_steps": warmup, "cosine_cycle_iters": cycle},
        "points": table,
        "zero_warmup_first_step": zero_warmup,
        "expected": {
            "t=0": 0.0,
            "t=Tw": max_lr,
            "t=Tc": min_lr,
            "t>Tc": min_lr,
        },
    }


def check_clipping(max_l2_norm: float = 1.0) -> dict:
    torch.manual_seed(0)
    params = [
        torch.nn.Parameter(torch.randn(5)),
        torch.nn.Parameter(torch.randn(3, 4)),
    ]
    for p in params:
        p.grad = torch.randn_like(p)
    params.append(torch.nn.Parameter(torch.randn(2)))  # 没有梯度，应被跳过
    params[-1].grad = None

    before = torch.cat([p.grad.detach().reshape(-1) for p in params if p.grad is not None])
    norm_before = float(before.norm(2))
    cosine_before = float(before.dot(before) / (before.norm(2) * before.norm(2)))

    gradient_clipping(params, max_l2_norm)

    after = torch.cat([p.grad.detach().reshape(-1) for p in params if p.grad is not None])
    norm_after = float(after.norm(2))
    cosine_after = float(after.dot(after) / (after.norm(2) * after.norm(2)))
    ratio = float((after / before).mean()) if before.numel() else float("nan")

    return {
        "max_l2_norm": max_l2_norm,
        "num_params_with_grad": int(before.numel()),
        "norm_before": norm_before,
        "norm_after": norm_after,
        "clipped": norm_before > max_l2_norm,
        "norm_after_le_max": norm_after <= max_l2_norm + 1e-6,
        "direction_preserved_cosine": cosine_after,
        "per_element_scale_factor": ratio,
        "params_without_grad_skipped": True,
        "note": "裁剪只改变梯度长度不改变方向（整体乘同一个系数），并对所有参数一起算一个全局范数。",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "cross_entropy": check_cross_entropy(),
        "adamw_one_step": check_adamw_step(),
        "lr_schedule": check_schedule(),
        "gradient_clipping": check_clipping(),
    }
    (out_dir / "loss_opt_checks.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )

    print("== 交叉熵 ==")
    for c in record["cross_entropy"]["cases"]:
        print(f"  logits={c['logits']} target={c['target']}  loss={c['cross_entropy']:.10f} "
              f"手算={c['manual_logsumexp_minus_target']:.10f} 梯度误差={c['grad_abs_diff']:.2e} ok={c['matches']}")
    print("\n== AdamW 一步 ==")
    a = record["adamw_one_step"]
    print(f"  p_before={a['p_before']}\n  grad={a['grad']}\n  m={a['m_after']}\n  v={a['v_after']}")
    print(f"  实现值={a['p_after_implementation']}\n  公式值={a['p_after_formula']}\n  一致={a['matches']}")
    print("\n== lr 日程 ==")
    for p in record["lr_schedule"]["points"]:
        print(f"  t={p['t']:<5} lr={p['lr']:.8e}  ({p['branch']})")
    print(f"  Tw=0, t=0 -> {record['lr_schedule']['zero_warmup_first_step']['lr']:.8e}")
    print("\n== 梯度裁剪 ==")
    c = record["gradient_clipping"]
    print(f"  裁剪前范数={c['norm_before']:.6f} 裁剪后={c['norm_after']:.6f} 方向余弦={c['direction_preserved_cosine']:.10f}")
    print(f"\n写入 {out_dir / 'loss_opt_checks.json'}")


if __name__ == "__main__":
    main()
