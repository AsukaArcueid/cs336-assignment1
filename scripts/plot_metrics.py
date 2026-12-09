#!/usr/bin/env python3
"""从 metrics.jsonl 出实验曲线。

    python scripts/plot_metrics.py <metrics.jsonl> [--out-dir <目录>]

产出两张 SVG：
    loss_vs_step.svg        损失 vs 梯度步数
    loss_vs_wallclock.svg   损失 vs 墙钟时间
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CJK_FONTS = ["Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
             "WenQuanYi Zen Hei", "Droid Sans Fallback", "AR PL UMing CN",
             "SimHei", "Microsoft YaHei"]


def pick_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in installed:
            # 拉丁字符和标点走 DejaVu，中文走 CJK 字体（DejaVu 没有汉字，
            # 而 Droid Sans Fallback 之类的又缺括号）
            plt.rcParams["font.family"] = ["DejaVu Sans", name]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def load(path):
    config, steps, summary = None, [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("type") == "config":
                config = r
            elif r.get("type") == "step":
                steps.append(r)
            elif r.get("type") == "summary":
                summary = r
    return config, steps, summary


def draw(steps, xkey, xlabel, out_path, title):
    xs = [r[xkey] for r in steps]
    tr = [r["train_loss"] for r in steps]
    # val_loss 用它真正被计算的那一步做横坐标；carry-over 的重复值会落在同一点上，
    # 不会把两次评估之间连成一条假的插值线
    wall_at = {r["step"]: r["wall_seconds"] for r in steps}
    val_pts = {}
    for r in steps:
        v = r.get("val_loss")
        if v is None:
            continue
        s = r.get("val_loss_step", r["step"])
        x = s if xkey == "step" else wall_at.get(s, r["wall_seconds"])
        val_pts[x] = v
    val_x = sorted(val_pts)
    val_y = [val_pts[x] for x in val_x]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, tr, color="#2B2BFF", lw=2, label="train loss (滑动均值)")
    if val_x:
        ax.plot(val_x, val_y, "o-", color="#FF5A4E", lw=1.8, ms=4,
                label="val loss")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("交叉熵 loss")
    ax.set_title(title)
    ax.grid(True, color="#E3DDD1", lw=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#E3DDD1")
    leg = ax.legend(frameon=False)
    for t in leg.get_texts():
        t.set_color("#5B5A8C")
    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    path = Path(args.metrics)
    out_dir = Path(args.out_dir) if args.out_dir else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    has_cjk = pick_font()
    if not has_cjk:
        print("  ! 没找到中文字体，曲线标签改用英文")

    config, steps, summary = load(path)
    if not steps:
        raise SystemExit("没有 step 记录，检查 metrics 文件")
    print(f"  读到 {len(steps)} 条 step 记录")
    if config:
        print(f"  run: {config.get('run_name')}  {config.get('timestamp')}")
    if summary:
        print(f"  用时 {summary['wall_seconds']:.1f} s，"
              f"{summary['tokens_seen']} tokens，"
              f"峰值内存 {summary['peak_mem_bytes'] / 1e9:.2f} GB")

    zh = has_cjk
    draw(steps, "step", "梯度步数", out_dir / "loss_vs_step.svg",
         "损失 vs 梯度步数" if zh else "Loss vs gradient step")
    draw(steps, "wall_seconds", "墙钟时间 (s)", out_dir / "loss_vs_wallclock.svg",
         "损失 vs 墙钟时间" if zh else "Loss vs wall-clock time")
    print("  -> %s" % (out_dir / "loss_vs_step.svg"))
    print("  -> %s" % (out_dir / "loss_vs_wallclock.svg"))


if __name__ == "__main__":
    main()
