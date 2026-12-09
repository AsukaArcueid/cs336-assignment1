"""§4.2 learning_rate_tuning：SGD 在三个学习率下的行为。

用法:
    python scripts/sgd_lr.py --out <输出目录>

产出:
    <输出目录>/sgd_lr.json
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

from cs336_basics.transformer import SGD  # noqa: E402


def run(lr: float, steps: int = 10) -> dict:
    torch.manual_seed(0)
    weights = torch.nn.Parameter(5 * torch.randn(10, 10))
    opt = SGD([weights], lr=lr)
    losses = []
    for _ in range(steps):
        loss = (weights**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return {
        "lr": lr,
        "losses": losses,
        "final_loss": losses[-1],
        "diverged": any(not math.isfinite(v) for v in losses),
        "monotonic_decrease": all(losses[i] >= losses[i + 1] for i in range(len(losses) - 1)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--lrs", nargs="*", type=float, default=[1e1, 1e2, 1e3])
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [run(lr, args.steps) for lr in args.lrs]
    record = {"steps": args.steps, "runs": results}
    (out_dir / "sgd_lr.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"loss = (weights**2).mean(), 10x10 权重, SGD 更新 lr/sqrt(t+1), {args.steps} 步\n")
    for r in results:
        head = " ".join(f"{v:.3e}" for v in r["losses"][:5])
        tail = " ".join(f"{v:.3e}" for v in r["losses"][-3:])
        print(f"lr={r['lr']:>7.0e}  前 5 步: {head}   后 3 步: {tail}")
        print(f"         发散={r['diverged']}  单调下降={r['monotonic_decrease']}  最终 loss={r['final_loss']:.6e}")
    print(f"\n写入 {out_dir / 'sgd_lr.json'}")


if __name__ == "__main__":
    main()
