# -*- coding: utf-8 -*-
"""Re-score the saved Base / QLoRA predictions and verify out/metrics.json.

The scoring code is the same set of rules the Kaggle notebook uses (see
notebook/kr_contest_extractor_qlora_t4.ipynb, section "평가 지표 정의"):
it parses raw model outputs only, so the numbers here are recomputed from
scratch instead of being copied from metrics.json.

Usage:
    python3 evaluate.py
    python3 evaluate.py --base out/base_predictions.json --qlora out/qlora_predictions.json --metrics out/metrics.json
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FIELD_KEYS = ["공고명", "대상", "마감일", "제출형식", "온라인전용", "지원가능", "지원불가사유"]
LIST_FIELDS = ["대상", "제출형식", "지원불가사유"]
VOCAB = {
    "대상": {"대학생", "대학원생", "고등학생", "중학생", "청소년", "청년", "일반인", "지역주민", "소상공인", "기업", "누구나"},
    "제출형식": {"PDF", "HWP", "HWPX", "DOCX", "PPTX", "영상링크", "이미지"},
    "지원불가사유": {"대상", "연령", "지역", "오프라인필수", "마감"},
}


def strict_parse(text):
    try:
        obj = json.loads(text.strip())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def lenient_parse(text):
    obj = strict_parse(text)
    if obj is not None:
        return obj
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    obj = strict_parse(s)
    if obj is not None:
        return obj
    m = re.search(r"\{.*?\}", text, flags=re.S)
    if m:
        return strict_parse(m.group(0))
    return None


def norm_name(s):
    return re.sub(r"\s+", " ", str(s)).strip().strip("「」\"'")


def is_schema_valid(obj):
    if not isinstance(obj, dict) or set(obj.keys()) != set(FIELD_KEYS):
        return False
    if not isinstance(obj["공고명"], str):
        return False
    if not (obj["마감일"] is None or isinstance(obj["마감일"], str)):
        return False
    if not isinstance(obj["온라인전용"], bool) or not isinstance(obj["지원가능"], bool):
        return False
    for k in LIST_FIELDS:
        v = obj[k]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            return False
        if not set(v) <= VOCAB[k]:
            return False
    return True


def prf(pred, gold):
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * tp / (2 * tp + len(pred - gold) + len(gold - pred)) if (pred or gold) else 1.0
    return f, p, r, tp, len(pred - gold), len(gold - pred)


def evaluate(raw_outputs, golds, label):
    n = len(golds)
    strict_valid = sum(1 for t in raw_outputs if strict_parse(t) is not None)
    parsed = [lenient_parse(t) for t in raw_outputs]
    lenient_valid = sum(1 for o in parsed if o is not None)
    schema_valid = sum(1 for o in parsed if is_schema_valid(o))
    exact = {k: 0 for k in FIELD_KEYS}
    tp_sum = {k: 0 for k in LIST_FIELDS}
    fp_sum = {k: 0 for k in LIST_FIELDS}
    fn_sum = {k: 0 for k in LIST_FIELDS}
    all_exact = 0
    for obj, gold in zip(parsed, golds):
        if obj is None:
            continue
        row_ok = True
        ok = isinstance(obj.get("공고명"), str) and norm_name(obj["공고명"]) == norm_name(gold["공고명"])
        exact["공고명"] += int(ok)
        row_ok &= ok
        ok = obj.get("마감일", "__missing__") == gold["마감일"]
        exact["마감일"] += int(ok)
        row_ok &= ok
        for k in ("온라인전용", "지원가능"):
            ok = obj.get(k) is gold[k]
            exact[k] += int(ok)
            row_ok &= ok
        for k in LIST_FIELDS:
            v = obj.get(k)
            v = v if isinstance(v, list) and all(isinstance(x, str) for x in v) else []
            f, p, r, tp, fp, fn = prf(v, gold[k])
            ok = set(v) == set(gold[k])
            exact[k] += int(ok)
            row_ok &= ok
            tp_sum[k] += tp
            fp_sum[k] += fp
            fn_sum[k] += fn
        all_exact += int(row_ok)
    fields = {}
    for k in FIELD_KEYS:
        d = {"exact_rate": round(exact[k] / n, 4)}
        if k in LIST_FIELDS:
            tp, fp, fn = tp_sum[k], fp_sum[k], fn_sum[k]
            d["f1_micro"] = round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 1.0
            d["precision_micro"] = round(tp / (tp + fp), 4) if (tp + fp) else None
            d["recall_micro"] = round(tp / (tp + fn), 4) if (tp + fn) else None
            d["tp"] = tp
            d["fp"] = fp
            d["fn"] = fn
        fields[k] = d
    macro = sum(fields[k]["exact_rate"] for k in FIELD_KEYS) / len(FIELD_KEYS)
    return {
        "label": label,
        "n": n,
        "json_valid_rate": round(strict_valid / n, 4),
        "json_lenient_rate": round(lenient_valid / n, 4),
        "schema_valid_rate": round(schema_valid / n, 4),
        "all_fields_exact_rate": round(all_exact / n, 4),
        "macro_field_exact": round(macro, 4),
        "fields": fields,
    }


def load_predictions(path):
    rows = json.load(open(path, encoding="utf-8"))
    raw = [r["raw_output"] for r in rows]
    golds = [r["gold"] for r in rows]
    return raw, golds


def pct(x):
    return "-" if x is None else "%.1f%%" % (100 * x)


def pp(x):
    return "%+.1f%%p" % (100 * x)


def print_table(base, ft):
    rows = [
        ("JSON 유효율 (strict)", base["json_valid_rate"], ft["json_valid_rate"]),
        ("JSON 파싱 가능 (lenient)", base["json_lenient_rate"], ft["json_lenient_rate"]),
        ("스키마 유효율", base["schema_valid_rate"], ft["schema_valid_rate"]),
        ("전체 7필드 완전 일치", base["all_fields_exact_rate"], ft["all_fields_exact_rate"]),
        ("필드별 exact 평균", base["macro_field_exact"], ft["macro_field_exact"]),
    ]
    for k in FIELD_KEYS:
        b, a = base["fields"][k], ft["fields"][k]
        rows.append((k + " exact", b["exact_rate"], a["exact_rate"]))
        if "f1_micro" in b:
            rows.append((k + " F1(micro)", b["f1_micro"], a["f1_micro"]))
    print("%-30s%10s%10s%11s" % ("metric", "Base", "QLoRA", "delta"))
    print("-" * 61)
    for name, b, a in rows:
        print("%-30s%10s%10s%11s" % (name, pct(b), pct(a), pp(a - b)))


def diff_dicts(computed, saved, prefix=""):
    diffs = []
    for k in sorted(set(computed) | set(saved)):
        c, s = computed.get(k), saved.get(k)
        if isinstance(c, dict) and isinstance(s, dict):
            diffs += diff_dicts(c, s, prefix + k + ".")
        elif isinstance(c, float) and isinstance(s, (int, float)):
            if abs(c - s) > 1e-9:
                diffs.append(f"{prefix}{k}: computed={c} saved={s}")
        elif c != s:
            diffs.append(f"{prefix}{k}: computed={c!r} saved={s!r}")
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=os.path.join(HERE, "out", "base_predictions.json"))
    ap.add_argument("--qlora", default=os.path.join(HERE, "out", "qlora_predictions.json"))
    ap.add_argument("--metrics", default=os.path.join(HERE, "out", "metrics.json"))
    args = ap.parse_args()

    b_raw, b_gold = load_predictions(args.base)
    q_raw, q_gold = load_predictions(args.qlora)
    assert len(b_raw) == len(q_raw) == len(b_gold) == len(q_gold)
    base = evaluate(b_raw, b_gold, "base")
    ft = evaluate(q_raw, q_gold, "fine_tuned")
    print_table(base, ft)

    if os.path.exists(args.metrics):
        saved = json.load(open(args.metrics, encoding="utf-8"))
        problems = []
        problems += ["base_metrics." + d for d in diff_dicts(base, saved.get("base_metrics", {}))]
        problems += ["qlora_metrics." + d for d in diff_dicts(ft, saved.get("qlora_metrics", {}))]
        if problems:
            print("\nMISMATCH vs", args.metrics)
            for p in problems:
                print("  -", p)
            sys.exit(1)
        print("\nOK: recomputed metrics match", os.path.relpath(args.metrics, HERE))
    else:
        print("\n(no saved metrics file found; printed recomputed metrics only)")


if __name__ == "__main__":
    main()
