"""在 TinyStories 全量语料上重训 10K 词表，记录分阶段用时、总用时与峰值内存。

不改 cs336_basics 的实现，只调用它并把它的分阶段计时解析出来。

用法:
    python scripts/train_bpe_tinystories.py --out /home/zhang/projects/cs336/a1_work/out \
        --workers 10 --vocab-size 10000

产出:
    <输出目录>/vocab_10000.json      词表（与 bpe_tinystories/ 下同名文件同格式）
    <输出目录>/merge_10000.txt      merges
    <输出目录>/train_bpe_tinystories.json   计时、内存、词表统计
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import resource
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import psutil  # noqa: E402

from cs336_basics.bpe import tokenize, save  # noqa: E402

PHASE_RE = re.compile(r"^\s*([a-z_ ]+):\s+([0-9.]+)s", re.MULTILINE)


class TreeRSSSampler(threading.Thread):
    """采样整棵进程树（父进程 + 所有 worker）的 RSS 之和，记录峰值。

    resource.getrusage(RUSAGE_CHILDREN).ru_maxrss 只给「最大的那一个子进程」，
    不是所有 worker 的和；预分词是并行的，所以必须自己按进程树累加。
    """

    def __init__(self, interval: float = 0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_bytes = 0
        self.samples = 0
        self._stop = threading.Event()
        self._proc = psutil.Process(os.getpid())

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                procs = [self._proc] + self._proc.children(recursive=True)
                total = sum(p.memory_info().rss for p in procs if p.is_running())
                self.peak_bytes = max(self.peak_bytes, total)
                self.samples += 1
            except (psutil.Error, OSError):
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=2)



def peak_rss_mb() -> tuple[float, float]:
    """返回 (父进程峰值 RSS, 子进程峰值 RSS)，单位 MiB。Linux 上 ru_maxrss 单位是 KiB。"""
    me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return me, kids


def total_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("nan")


def longest_ordinary(vocab: dict[int, bytes], special: bytes) -> dict:
    ordinary = [(tid, b) for tid, b in vocab.items() if b != special]
    tid, raw = max(ordinary, key=lambda kv: len(kv[1]))
    top = sorted(ordinary, key=lambda kv: -len(kv[1]))[:5]
    return {
        "token_id": tid,
        "num_bytes": len(raw),
        "repr": repr(raw),
        "utf8_preview": raw.decode("utf-8", errors="replace"),
        "top5_by_length": [
            {"token_id": t, "num_bytes": len(b), "repr": repr(b)} for t, b in top
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--corpus", default=str(REPO / "data/TinyStoriesV2-GPT4-train.txt"))
    ap.add_argument("--vocab-size", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--special-token", default="<|endoftext|>")
    ap.add_argument("--compare", default=str(REPO / "bpe_tinystories/vocab_10000.json"),
                    help="和已有的词表比对，检查训练是否确定性")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = Path(args.corpus)
    corpus_bytes = corpus.stat().st_size

    print(f"语料: {corpus}  ({corpus_bytes/1e9:.2f} GB)")
    print(f"词表大小: {args.vocab_size}  workers: {args.workers}")
    print(f"机器: {os.cpu_count()} 核, 总内存 {total_ram_gb():.1f} GB")
    print("开始训练……\n")

    buf = io.StringIO()
    sampler = TreeRSSSampler()
    sampler.start()
    t0 = time.perf_counter()
    with redirect_stdout(buf):
        vocab, merges = tokenize(str(corpus), args.vocab_size, [args.special_token], args.workers)
    t1 = time.perf_counter()
    sampler.stop()

    printed = buf.getvalue()
    phases = {m.group(1).strip(): float(m.group(2)) for m in PHASE_RE.finditer(printed)}
    parent_peak, children_peak = peak_rss_mb()

    vocab_path = out_dir / f"vocab_{args.vocab_size}.json"
    merges_path = out_dir / f"merge_{args.vocab_size}.txt"
    save(vocab, merges, str(vocab_path), str(merges_path))
    t2 = time.perf_counter()

    # 和仓库里已有的词表比一比，确认训练是确定性的
    identical = None
    compare_path = Path(args.compare)
    if compare_path.exists():
        old = json.loads(compare_path.read_text(encoding="utf-8"))
        new = {str(k): list(v) for k, v in vocab.items()}
        identical = old == new

    record = {
        "corpus": str(corpus),
        "corpus_bytes": corpus_bytes,
        "corpus_gb": corpus_bytes / 1e9,
        "vocab_size_target": args.vocab_size,
        "vocab_size_actual": len(vocab),
        "num_merges": len(merges),
        "num_workers": args.workers,
        "special_token": args.special_token,
        "phase_seconds": phases,
        "train_seconds_total": t1 - t0,
        "save_seconds": t2 - t1,
        "wall_seconds_total": t2 - t0,
        "peak_rss_parent_mb": parent_peak,
        "peak_rss_largest_child_mb": children_peak,
        "peak_rss_process_tree_mb": sampler.peak_bytes / 1024 / 1024,
        "peak_rss_process_tree_gb": sampler.peak_bytes / 1024 ** 3,
        "rss_samples": sampler.samples,
        "rss_sample_interval_s": sampler.interval,
        "rss_measurement_note": (
            "peak_rss_process_tree 是整棵进程树（父进程 + 所有预分词 worker）RSS 之和的采样峰值；"
            "ru_maxrss 的父/子进程两项只是单进程上界，加起来会低估并行时的总占用。"
        ),
        "machine": {
            "cpu_count": os.cpu_count(),
            "total_ram_gb": total_ram_gb(),
            "platform": sys.platform,
        },
        "longest_ordinary_token": longest_ordinary(vocab, args.special_token.encode("utf-8")),
        "vocab_path": str(vocab_path),
        "merges_path": str(merges_path),
        "matches_existing_vocab": identical,
        "existing_vocab_path": str(compare_path),
        "raw_stdout": printed,
    }
    (out_dir / "train_bpe_tinystories.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n===== 分阶段用时 =====")
    for k, v in phases.items():
        print(f"  {k:<18} {v:8.2f} s")
    print(f"  {'训练总用时':<16} {record['train_seconds_total']:8.2f} s")
    print(f"  {'存盘':<18} {record['save_seconds']:8.2f} s")
    print(f"  {'整条命令墙钟':<15} {record['wall_seconds_total']:8.2f} s")
    print("\n===== 内存 =====")
    print(f"  父进程峰值 RSS        : {parent_peak:8.1f} MiB")
    print(f"  单个子进程峰值 RSS    : {children_peak:8.1f} MiB")
    print(f"  整棵进程树峰值 RSS    : {record['peak_rss_process_tree_mb']:8.1f} MiB "
          f"({record['peak_rss_process_tree_gb']:.2f} GB)  <- 采样 {sampler.samples} 次")
    print("\n===== 词表 =====")
    lt = record["longest_ordinary_token"]
    print(f"  词表大小 {len(vocab)}  merges {len(merges)}")
    print(f"  最长普通 token: id={lt['token_id']} {lt['num_bytes']} 字节 {lt['repr']}")
    print(f"  与仓库已有词表一致: {identical}")
    print(f"\n写入 {out_dir/'train_bpe_tinystories.json'}")


if __name__ == "__main__":
    main()
