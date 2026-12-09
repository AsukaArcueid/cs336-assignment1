"""§2.5 / §2.7：tokenizer 的压缩率、吞吐量、最长 token。

用法:
    python scripts/tokenizer_stats.py --out <输出目录> [--valid data/TinyStoriesV2-GPT4-valid.txt]

产出:
    <输出目录>/tokenizer_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cs336_basics.bpe import Tokenizer  # noqa: E402


def load_documents(path: Path, special_token: str, limit: int) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = text.split(special_token)
    docs = [p for p in parts if p.strip()]
    return docs[:limit]


def longest_token(tokenizer: Tokenizer, special_token: str) -> dict:
    specials = {special_token.encode("utf-8")}
    ordinary = [(tid, b) for tid, b in tokenizer.vocab.items() if b not in specials]
    tid, raw = max(ordinary, key=lambda kv: len(kv[1]))
    top = sorted(ordinary, key=lambda kv: -len(kv[1]))[:5]
    return {
        "token_id": tid,
        "num_bytes": len(raw),
        "bytes": list(raw),
        "repr": repr(raw),
        "utf8_preview": raw.decode("utf-8", errors="replace"),
        "top5_by_length": [
            {"token_id": t, "num_bytes": len(b), "repr": repr(b)} for t, b in top
        ],
    }


def compression(tokenizer: Tokenizer, docs: list[str]) -> dict:
    rows = []
    total_bytes = total_tokens = 0
    for i, doc in enumerate(docs):
        n_bytes = len(doc.encode("utf-8"))
        ids = tokenizer.encode(doc)
        rows.append({
            "doc_index": i,
            "num_bytes": n_bytes,
            "num_tokens": len(ids),
            "bytes_per_token": n_bytes / len(ids),
        })
        total_bytes += n_bytes
        total_tokens += len(ids)
    return {
        "per_document": rows,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "aggregate_bytes_per_token": total_bytes / total_tokens if total_tokens else None,
    }


def throughput(tokenizer: Tokenizer, text: str, repeats: int = 3) -> dict:
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        ids = tokenizer.encode(text)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    n_bytes = len(text.encode("utf-8"))
    return {
        "repeats": repeats,
        "best_seconds": best,
        "num_bytes": n_bytes,
        "bytes_per_second": n_bytes / best,
        "megabytes_per_second": n_bytes / best / 1e6,
        "num_tokens": len(ids),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--valid", default=str(REPO / "data/TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--docs", type=int, default=10)
    ap.add_argument("--special-token", default="<|endoftext|>")
    ap.add_argument("--vocabs", nargs="*", default=["10000", "50000"])
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    valid = Path(args.valid)
    docs = load_documents(valid, args.special_token, args.docs)
    print(f"从 {valid} 取了 {len(docs)} 篇文档")

    record: dict = {"valid_file": str(valid), "num_documents": len(docs), "tokenizers": {}}

    for size in args.vocabs:
        vocab_path = REPO / f"bpe_tinystories/vocab_{size}.json"
        merges_path = REPO / f"bpe_tinystories/merge_{size}.txt"
        if not vocab_path.exists():
            print(f"跳过 {size}: {vocab_path} 不存在")
            continue
        tokenizer = Tokenizer.from_files(str(vocab_path), str(merges_path), [args.special_token])
        big_text = "\n".join(docs)
        entry = {
            "vocab_path": str(vocab_path),
            "merges_path": str(merges_path),
            "vocab_size": len(tokenizer.vocab),
            "longest_ordinary_token": longest_token(tokenizer, args.special_token),
            "compression": compression(tokenizer, docs),
            "throughput": throughput(tokenizer, big_text),
        }
        record["tokenizers"][size] = entry
        c = entry["compression"]
        print(f"\n=== vocab {size} (实际 {entry['vocab_size']}) ===")
        print(f"  压缩率: {c['total_bytes']:,} bytes / {c['total_tokens']:,} tokens = "
              f"{c['aggregate_bytes_per_token']:.3f} bytes/token")
        lt = entry["longest_ordinary_token"]
        print(f"  最长普通 token: id={lt['token_id']} {lt['num_bytes']} bytes {lt['repr']}")
        th = entry["throughput"]
        print(f"  吞吐: {th['megabytes_per_second']:.2f} MB/s  ({th['best_seconds']*1000:.1f} ms)")

    if len(record["tokenizers"]) >= 2:
        sizes = list(record["tokenizers"])
        a, b = record["tokenizers"][sizes[0]], record["tokenizers"][sizes[1]]
        record["cross_tokenizer_comparison"] = {
            "same_documents": True,
            "bytes_per_token": {
                sizes[0]: a["compression"]["aggregate_bytes_per_token"],
                sizes[1]: b["compression"]["aggregate_bytes_per_token"],
            },
            "longest_token_bytes": {
                sizes[0]: a["longest_ordinary_token"]["num_bytes"],
                sizes[1]: b["longest_ordinary_token"]["num_bytes"],
            },
        }

    (out_dir / "tokenizer_stats.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n写入 {out_dir / 'tokenizer_stats.json'}")


if __name__ == "__main__":
    main()
