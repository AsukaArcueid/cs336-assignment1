"""用已有的 checkpoint 在 TinyStories 验证集上算 per-token loss / perplexity。

不改动仓库里的任何代码，只做: 编码验证集 -> 存 token 文件 -> 前向评估。

用法:
    python scripts/eval_checkpoint.py --out <输出目录> \
        --checkpoint model/check.pt --vocab bpe_tinystories/vocab_10000.json \
        --merges bpe_tinystories/merge_10000.txt --valid data/TinyStoriesV2-GPT4-valid.txt

产出:
    <输出目录>/val_tokens.bin      uint16 的验证集 token（memmap 可读）
    <输出目录>/eval_checkpoint.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from cs336_basics.bpe import Tokenizer  # noqa: E402
from cs336_basics.transformer import Transformer, AdamW, load_checkpoint, cross_entropy  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_cfg import infer_model_config  # noqa: E402

# 与训练时一致（见 transformer.py 的 __main__）
MODEL_CFG = dict(
    vocab_size=10000,
    context_length=256,
    d_model=512,
    num_layers=4,
    num_heads=16,
    d_ff=1344,
    rope_theta=10000.0,
)


def tokenize_file(tokenizer: Tokenizer, path: Path, out_bin: Path) -> int:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_bin.open("wb") as fh:
        buf = np.empty(1 << 16, dtype=np.uint16)
        i = 0
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for text in f:
                for tid in tokenizer.encode_iterable([text]):
                    buf[i] = tid
                    i += 1
                    n += 1
                    if i == buf.size:
                        fh.write(buf.tobytes())
                        i = 0
        if i:
            fh.write(buf[:i].tobytes())
    return n


def evaluate(tokens_path: Path, checkpoint: Path, device: str, max_windows: int,
             batch_size: int = 8, model_cfg: dict | None = None) -> dict:
    data = np.memmap(tokens_path, dtype=np.uint16, mode="r")
    cfg = {**MODEL_CFG, **(model_cfg or {})}
    model = Transformer(**cfg, weights=None, device=device, dtype=torch.float32)
    optimizer = AdamW(model.parameters())
    iteration = load_checkpoint(str(checkpoint), model, optimizer)
    model.eval()

    ctx = cfg["context_length"]
    stride = ctx
    windows = (len(data) - ctx) // stride
    windows = min(windows, max_windows)

    total_loss = 0.0
    total_tokens = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, windows, batch_size):
            xs, ys = [], []
            for k in range(batch_size):
                s = (start + k) * stride
                if s + ctx + 1 > len(data):
                    break
                xs.append(torch.from_numpy(np.asarray(data[s:s + ctx])).long())
                ys.append(torch.from_numpy(np.asarray(data[s + 1:s + 1 + ctx])).long())
            if not xs:
                break
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            logits = model(x)
            loss = cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            n = y.numel()
            total_loss += float(loss.item()) * n
            total_tokens += n
    dt = time.perf_counter() - t0

    mean_loss = total_loss / total_tokens if total_tokens else float("nan")
    return {
        "checkpoint": str(checkpoint),
        "iteration": int(iteration),
        "model_config": cfg,
        "num_windows": windows,
        "window_stride": stride,
        "context_length": ctx,
        "evaluated_tokens": total_tokens,
        "mean_cross_entropy_per_token": mean_loss,
        "perplexity": math.exp(mean_loss),
        "bits_per_byte_note": "per-token loss 与 bits/byte 换算需要字节数，见 tokenizer_stats",
        "eval_seconds": dt,
        "tokens_per_second": total_tokens / dt if dt else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--checkpoint", default=str(REPO / "model/check.pt"))
    ap.add_argument("--vocab", default=str(REPO / "bpe_tinystories/vocab_10000.json"))
    ap.add_argument("--merges", default=str(REPO / "bpe_tinystories/merge_10000.txt"))
    ap.add_argument("--valid", default=str(REPO / "data/TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--special-token", default="<|endoftext|>")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-windows", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--retokenize", action="store_true")
    ap.add_argument("--metrics", default=None,
                    help="训练时的 metrics.jsonl，用它的 config 记录补上 num_heads / context_length")
    ap.add_argument("--num-heads", type=int, default=None, help="手动指定头数（优先于 --metrics）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = out_dir / "val_tokens.bin"

    tokenizer = Tokenizer.from_files(args.vocab, args.merges, [args.special_token])
    if args.retokenize or not tokens_path.exists():
        t0 = time.perf_counter()
        n = tokenize_file(tokenizer, Path(args.valid), tokens_path)
        print(f"编码验证集: {n:,} tokens, {time.perf_counter()-t0:.1f}s -> {tokens_path}")
    else:
        print(f"复用已有 token 文件 {tokens_path}")

    model_cfg = infer_model_config(Path(args.checkpoint), args.metrics, args.num_heads)
    print("模型结构（从 checkpoint 形状反推）:", model_cfg)
    result = evaluate(tokens_path, Path(args.checkpoint), args.device,
                       args.max_windows, args.batch_size, model_cfg)
    result["tokens_file"] = str(tokens_path)
    result["valid_file"] = args.valid
    result["vocab_file"] = args.vocab
    result["device"] = args.device

    (out_dir / "eval_checkpoint.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n写入 {out_dir / 'eval_checkpoint.json'}")


if __name__ == "__main__":
    main()
