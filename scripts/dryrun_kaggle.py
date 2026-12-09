#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地演练 train_kaggle.ipynb：搭一个假的 /kaggle 目录，把 notebook 按顺序跑一遍。

    python scripts/dryrun_kaggle.py [步数]

只是验证 notebook 能跑通、产物齐备，不做真实训练。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "scripts" / "train_kaggle.ipynb"
FAKE = Path("/tmp/kaggle_fake")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def setup_fake():
    """造出 Kaggle 的目录结构：/kaggle/input/<数据集>/..."""
    if FAKE.exists():
        shutil.rmtree(FAKE)
    (FAKE / "input" / "asukaarcueid" / "vocab-and-merge-10000").mkdir(parents=True)
    (FAKE / "input" / "asukaarcueid" / "train-transformer").mkdir(parents=True)
    repo = ROOT / "bpe_tinystories"
    for fn in ("vocab_10000.json", "merge_10000.txt"):
        os.symlink(repo / fn, FAKE / "input" / "asukaarcueid" / "vocab-and-merge-10000" / fn)
    os.symlink(ROOT / "data" / "train_tokens.bin",
               FAKE / "input" / "asukaarcueid" / "train-transformer" / "train_tokens.bin")
    (FAKE / "work").mkdir(parents=True)


def run_notebook():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    src_all = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if src.lstrip().startswith("!"):
            continue
        # 缩小规模，跑得快
        src = src.replace("ITERATION_STEP = 10000", f"ITERATION_STEP = {STEPS}")
        src = src.replace("EVAL_EVERY = 500", "EVAL_EVERY = 4")
        src = src.replace("EVAL_BATCHES = 20", "EVAL_BATCHES = 2")
        src = src.replace("LOG_EVERY = 10", "LOG_EVERY = 1")
        src = src.replace("HOLDOUT_TOKENS = 5_461_210", "HOLDOUT_TOKENS = 200000")
        src_all.append(src)
    script = "\n\n".join(src_all)
    env = dict(os.environ)
    env["KAGGLE_INPUT"] = str(FAKE / "input")
    env["KAGGLE_WORK"] = str(FAKE / "work")
    env["MPLBACKEND"] = "Agg"
    # 模拟 notebook 的全局命名空间
    body = script
    p = subprocess.run([sys.executable, "-c", body], env=env, cwd=str(ROOT))
    return p.returncode


def main():
    setup_fake()
    print("假 Kaggle 目录:", FAKE)
    rc = run_notebook()
    print("\nnotebook 退出码:", rc)
    work = FAKE / "work"
    print("产物:")
    for f in sorted(work.glob("*")):
        print(f"  {f.name:26s} {f.stat().st_size/1e6:8.3f} MB")
    mp = work / "metrics.jsonl"
    if mp.exists():
        recs = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        print("\nmetrics.jsonl: %d 行，类型 %s" % (len(recs), [r["type"] for r in recs]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
