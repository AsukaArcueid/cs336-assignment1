#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给报告出图。

    python scripts/plot_report.py

产出（写到仓库根目录的 figures/）：
    lr_sweep.png          五条学习率的学习曲线（英文版 §7.2.1 (a) 要的 learning curves）
    loss_vs_wallclock.png 同上，横轴换成墙钟时间（英文版要的另一种横轴）
    lr_schedule.png       warmup + cosine 日程与各分支边界
    shape_compare.png     4×512 与 8×384 的学习曲线对比
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
A1 = Path("/home/zhang/projects/cs336/a1_work/out")

INK, INK2, GRID = "#151433", "#5B5A8C", "#E3DDD1"
BLUE, RED, ORANGE, MINT, PURPLE = "#2B2BFF", "#FF5A4E", "#FF8C42", "#1FC28C", "#7C4DFF"

# 单字体即可：这几个中文字体自带拉丁字形，图例也能正常渲染。
# 注意别用 AR PL UMing CN —— 它的图例里中文会渲染成空白；Droid Sans Fallback 缺拉丁字形。
CJK_FONTS = ["Noto Sans CJK SC", "Source Han Sans SC", "Noto Sans SC",
             "WenQuanYi Zen Hei", "AR PL SungtiL GB", "AR PL KaitiM GB",
             "AR PL UMing CN", "Droid Sans Fallback"]


def setup_font():
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for n in CJK_FONTS:
        if n in installed:
            plt.rcParams["font.family"] = [n]
            plt.rcParams["axes.unicode_minus"] = False
            plt.rcParams["svg.fonttype"] = "path"
            return n
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    return "DejaVu Sans（无中文字体，标签会缺字）"


def style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=12, weight="bold", pad=10)
    ax.grid(True, color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def parse_run0_trainloss(path):
    """run_0 只有 stdout 里逐 iter 的 train loss（bf16 存的，值是离散的）。"""
    xs, ys = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("iter") or ":loss=" not in line:
            continue
        xs.append(int(line[4:line.index(":")]))
        ys.append(float(line.split(":loss=")[1]))
    return xs, ys


def train_curve(path):
    """metrics.jsonl 里的 train_loss（每 log_every 步的滑动均值）。"""
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    st = [r for r in recs if r.get("type") == "step"]
    return [r["step"] for r in st], [r["train_loss"] for r in st]


def load_metrics(path):
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    cfg = next(r for r in recs if r.get("type") == "config")
    steps = [r for r in recs if r.get("type") == "step"]
    pts = {}
    for r in steps:
        if r.get("val_loss") is not None:
            pts[r["val_loss_step"]] = (r["val_loss"], r["wall_seconds"])
    summ = next(r for r in recs if r.get("type") == "summary")
    return cfg, pts, summ


def save(fig, name):
    """存 SVG（字体转路径，任何环境渲染都一致，不依赖对方装字体）。"""
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / (name if name.endswith(".svg") else name + ".svg")
    fig.tight_layout()
    fig.savefig(out, format="svg", bbox_inches="tight", facecolor="#FFF8EE")
    plt.close(fig)
    print("  -> %s (%.0f KB)" % (out, out.stat().st_size / 1024))


def fig_lr_sweep():
    runs = [("run_2", "3e-4", ORANGE), ("run_1", "1e-3", BLUE),
            ("run_3", "3e-3", MINT), ("run_4", "1e-2", PURPLE),
            ("run_5", "3e-2", RED)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name, lr, col in runs:
        p = ROOT / "model" / name / "metrics.jsonl"
        if not p.exists():
            continue
        _, pts, _ = load_metrics(p)
        xs = sorted(pts)
        ax.plot(xs, [pts[x][0] for x in xs], "o-", color=col, lw=2, ms=4,
                label="lr = %s" % lr)
    style(ax, "梯度步数", "验证 loss（train 尾部留出）",
          "学习率 sweep：4 层 × 512，五个取值 3e-4 ~ 3e-2")
    leg = ax.legend(frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, "lr_sweep.svg")


def fig_lr_sweep_train():
    runs = [("run_2", "3e-4", ORANGE), ("run_1", "1e-3", BLUE),
            ("run_3", "3e-3", MINT), ("run_4", "1e-2", PURPLE),
            ("run_5", "3e-2", RED)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name, lr, col in runs:
        p = ROOT / "model" / name / "metrics.jsonl"
        if not p.exists():
            continue
        xs, ys = train_curve(p)
        ax.plot(xs, ys, color=col, lw=1.4, label="lr = %s" % lr)
    style(ax, "梯度步数", "训练 loss（滑动均值）", "学习率 sweep：训练 loss 曲线")
    leg = ax.legend(frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, "lr_sweep_train.svg")


def fig_precision_compare():
    """精度对照：run_0（参数与计算都是 bf16）只有 stdout 的 train loss，
    run_1（全程 fp32）和 run_6（fp32 参数 + bf16 计算）有 metrics.jsonl。"""
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    p0 = Path("/home/zhang/projects/cs336/a1_work/run0trainloss.md")
    if p0.exists():
        xs, ys = parse_run0_trainloss(p0)
        ax.plot(xs, ys, color=RED, lw=1.0, alpha=0.9,
                label="run_0：参数与计算都是 bf16（逐 iter，bf16 存储）")
    for name, lab, col in (("run_1", "run_1：全程 fp32", BLUE),
                           ("run_6", "run_6：fp32 参数 + bf16 计算", MINT)):
        p = ROOT / "model" / name / "metrics.jsonl"
        if not p.exists():
            continue
        xs, ys = train_curve(p)
        ax.plot(xs, ys, color=col, lw=1.6, label=lab)
    ax.set_yscale("log")
    style(ax, "梯度步数", "训练 loss（对数轴）",
          "计算精度对照（同一 lr=1e-3、同一模型形状）")
    leg = ax.legend(frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, "precision_compare.svg")


def fig_loss_vs_wallclock():
    runs = [("run_2", "3e-4", ORANGE), ("run_1", "1e-3", BLUE),
            ("run_3", "3e-3", MINT), ("run_4", "1e-2", PURPLE),
            ("run_5", "3e-2", RED)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name, lr, col in runs:
        p = ROOT / "model" / name / "metrics.jsonl"
        if not p.exists():
            continue
        _, pts, _ = load_metrics(p)
        xs = sorted(pts, key=lambda k: pts[k][1])
        ax.plot([pts[x][1] / 3600 for x in xs], [pts[x][0] for x in xs],
                "o-", color=col, lw=2, ms=4, label="lr = %s" % lr)
    style(ax, "墙钟时间（小时）", "验证 loss（train 尾部留出）",
          "同一批实验，横轴换成墙钟时间")
    leg = ax.legend(frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, "loss_vs_wallclock.svg")


def fig_lr_schedule():
    d = json.load(open(A1 / "loss_opt_checks.json", encoding="utf-8"))["lr_schedule"]
    cfg = d["config"]
    Tw, Tc = cfg["warmup_steps"], cfg["cosine_cycle_iters"]
    mx, mn = cfg["max_lr"], cfg["min_lr"]
    t = np.linspace(0, Tc * 1.25, 1200)
    lr = np.where(t < Tw, t / max(Tw, 1) * mx,
                  np.where(t <= Tc,
                           mn + 0.5 * (1 + np.cos((t - Tw) * np.pi / (Tc - Tw))) * (mx - mn),
                           mn))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(t, lr, color=BLUE, lw=2.2)
    marks = [(0, 0, "t=0 → 0"), (Tw, mx, "t=Tw → max_lr"),
             (Tc, mn, "t=Tc → min_lr")]
    for tx, ly, lab in marks:
        ax.scatter([tx], [ly], s=70, color=RED, zorder=5)
        ax.annotate(lab, (tx, ly), textcoords="offset points", xytext=(8, 10),
                    fontsize=10, color=INK)
    ax.axhline(mn, color=GRID, lw=1.2, ls="--")
    ax.axhline(mx, color=GRID, lw=1.2, ls="--")
    style(ax, "步数 t", "学习率",
          "warmup + cosine 日程（max_lr=%g, min_lr=%g, warmup=%d, cycle=%d）"
          % (mx, mn, Tw, Tc))
    save(fig, "lr_schedule.svg")


def fig_shape_compare():
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name, lab, col in (("run_3", "4 层 × 512", BLUE),
                           ("run_7", "8 层 × 384", MINT)):
        p = ROOT / "model" / name / ("metrics_8l384_fp32.jsonl"
                                     if name == "run_7" else "metrics.jsonl")
        if not p.exists():
            continue
        _, pts, _ = load_metrics(p)
        xs = sorted(pts)
        ax.plot(xs, [pts[x][0] for x in xs], "o-", color=col, lw=2, ms=4, label=lab)
    style(ax, "梯度步数", "验证 loss（train 尾部留出）",
          "同参数量下：4 层 × 512 vs 8 层 × 384（lr 都是 3e-3）")
    leg = ax.legend(frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, "shape_compare.svg")


def main():
    print("中文字体:", setup_font())
    fig_lr_sweep()
    fig_lr_sweep_train()
    fig_loss_vs_wallclock()
    fig_lr_schedule()
    fig_shape_compare()
    fig_precision_compare()


if __name__ == "__main__":
    main()
