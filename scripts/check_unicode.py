"""§2.1 unicode1 / §2.2 unicode2 的可复现观察记录。

用法:
    python scripts/check_unicode.py --out <输出目录>

产出:
    <输出目录>/unicode_probe.json   全部观察结果
    stdout                          人读版摘要
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path


def probe_chr0() -> dict:
    c0 = chr(0)
    return {
        "repr": repr(c0),
        "ord": ord(c0),
        "len": len(c0),
        "unicode_name": unicodedata.name(c0, "<no name>"),
        "isprintable": c0.isprintable(),
        "is_control": unicodedata.category(c0) == "Cc",
        "utf8_bytes": list(c0.encode("utf-8")),
    }


def probe_repr_vs_print() -> dict:
    s = "this is a test" + chr(0) + "string"
    return {
        "repr_of_string": repr(s),
        "string_length": len(s),
        "length_of_repr": len(repr(s)),
        "visible_when_printed": s,  # 终端里 \x00 不可见
        "repr_of_single": repr(chr(0)),
        "note": "print 走 str.__str__（直接输出字符），repr 走 str.__repr__（转义 + 引号）",
    }


def probe_in_text() -> dict:
    s = "abc" + chr(0) + "def"
    return {
        "repr": repr(s),
        "split_on_nul_parts": s.split(chr(0)),
        "strip_result": repr(s.strip()),
        "utf8_encoding": list(s.encode("utf-8")),
        "note": (
            "Python str 可以合法包含 U+0000；它不是字符串的结束符。"
            "写文件时是一个 0x00 字节；打印到终端不可见；"
            "很多 C 风格接口把它当字符串终止符。"
        ),
    }


def probe_encodings() -> dict:
    text = "Hello, 世界! 🙂" * 8
    out = {"chars": len(text)}
    for enc in ("utf-8", "utf-16", "utf-32"):
        raw = text.encode(enc)
        out[enc] = {"num_bytes": len(raw), "bytes_per_char": len(raw) / len(text)}
    ascii_text = "Hello, world!" * 8
    out["ascii_only"] = {}
    for enc in ("utf-8", "utf-16", "utf-32"):
        raw = ascii_text.encode(enc)
        out["ascii_only"][enc] = {
            "num_bytes": len(raw),
            "bytes_per_char": len(raw) / len(ascii_text),
        }
    return out


def decode_utf8_bytes_to_str_wrong(bytestring: bytes) -> str:
    """PDF §2.2 中给出的错误实现：逐字节 decode。"""
    return "".join(bytes([b]).decode("utf-8") for b in bytestring)


def probe_wrong_decoder() -> dict:
    cases = {
        "b'\\xc3\\xa9' (utf-8 of 'é')": b"\xc3\xa9",
        "b'\\xe4\\xb8\\xad' (utf-8 of '中')": b"\xe4\xb8\xad",
        "b'hello' (pure ascii)": b"hello",
    }
    out = {}
    for label, raw in cases.items():
        entry = {"raw_bytes": list(raw)}
        try:
            entry["wrong"] = decode_utf8_bytes_to_str_wrong(raw)
        except UnicodeDecodeError as exc:
            entry["wrong"] = f"<UnicodeDecodeError: {exc}>"
        try:
            entry["correct"] = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            entry["correct"] = f"<UnicodeDecodeError: {exc}>"
        entry["wrong_equals_correct"] = entry.get("wrong") == entry.get("correct")
        out[label] = entry

    # 找出“逐字节解码会静默给出错误结果”的两字节组合
    silent = []
    for hi in range(0x80, 0x100):
        for lo in range(0x00, 0x100):
            raw = bytes([hi, lo])
            try:
                correct = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            try:
                wrong = decode_utf8_bytes_to_str_wrong(raw)
            except UnicodeDecodeError:
                continue
            if wrong != correct:
                silent.append(
                    {
                        "bytes": list(raw),
                        "hex": raw.hex(),
                        "correct": correct,
                        "wrong": wrong,
                        "codepoints_wrong": [hex(ord(c)) for c in wrong],
                    }
                )
                if len(silent) >= 5:
                    break
        if len(silent) >= 5:
            break
    out["silently_wrong_two_byte_examples"] = silent
    return out


def probe_invalid_two_byte() -> dict:
    """找两字节、且不构成任何 Unicode 字符（非法 UTF-8）的例子。"""
    found = []
    for hi in range(0x00, 0x100):
        for lo in range(0x00, 0x100):
            raw = bytes([hi, lo])
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                found.append(
                    {
                        "bytes": list(raw),
                        "hex": raw.hex(),
                        "first_byte_is_continuation": 0x80 <= hi <= 0xBF,
                        "reason": "首字节是 continuation byte / 非法序列前缀",
                    }
                )
                break
        if len(found) >= 6:
            break
    # 再找几个"看起来像两字节但高位全 1"的
    found.append({"bytes": [0xFF, 0xFE], "hex": "fffe", "reason": "FF/FE 永远不是合法 UTF-8 首字节"})
    found.append({"bytes": [0xC3, 0x28], "hex": "c328", "reason": "C3 后面必须是 continuation byte，0x28 不是"})
    return {"examples": found}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "unicode1_a_chr0": probe_chr0(),
        "unicode1_b_repr_vs_print": probe_repr_vs_print(),
        "unicode1_c_in_text": probe_in_text(),
        "unicode2_a_encodings": probe_encodings(),
        "unicode2_b_wrong_decoder": probe_wrong_decoder(),
        "unicode2_c_invalid_two_byte": probe_invalid_two_byte(),
    }
    (out_dir / "unicode_probe.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("== unicode1 (a) chr(0) ==")
    print(json.dumps(record["unicode1_a_chr0"], ensure_ascii=False, indent=2))
    print("\n== unicode1 (b) repr vs print ==")
    print(json.dumps(record["unicode1_b_repr_vs_print"], ensure_ascii=False, indent=2))
    print("\n== unicode1 (c) NUL 出现在文本中 ==")
    print(json.dumps(record["unicode1_c_in_text"], ensure_ascii=False, indent=2))
    print("\n== unicode2 (a) 各编码字节数 ==")
    print(json.dumps(record["unicode2_a_encodings"], ensure_ascii=False, indent=2))
    print("\n== unicode2 (b) 逐字节解码 ==")
    print(json.dumps(record["unicode2_b_wrong_decoder"], ensure_ascii=False, indent=2))
    print("\n== unicode2 (c) 非法两字节序列 ==")
    print(json.dumps(record["unicode2_c_invalid_two_byte"], ensure_ascii=False, indent=2))
    print(f"\n写入 {out_dir / 'unicode_probe.json'}")


if __name__ == "__main__":
    main()
