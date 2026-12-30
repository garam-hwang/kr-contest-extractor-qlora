# -*- coding: utf-8 -*-
"""Render the Base vs QLoRA results figure (out/results_table.png) from out/metrics.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))


def pick_korean_font():
    """Register a Korean-capable font if one is available on this machine."""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "C:/Windows/Fonts/malgun.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    for f in font_manager.fontManager.ttflist:
        name = f.name
        if any(k in name for k in ("Noto Sans CJK", "NanumGothic", "Malgun Gothic", "Apple SD Gothic Neo")):
            return name
    return None


_kr_font = pick_korean_font()
if _kr_font:
    plt.rcParams["font.family"] = _kr_font
plt.rcParams["axes.unicode_minus"] = False

M = json.load(open(os.path.join(HERE, "out", "metrics.json"), encoding="utf-8"))
B, Q = M["base_metrics"], M["qlora_metrics"]

items = [
    ("스키마 유효율", B["schema_valid_rate"], Q["schema_valid_rate"]),
    ("전체 7필드 완전 일치", B["all_fields_exact_rate"], Q["all_fields_exact_rate"]),
    ("필드별 exact 평균", B["macro_field_exact"], Q["macro_field_exact"]),
    ("공고명 exact", B["fields"]["공고명"]["exact_rate"], Q["fields"]["공고명"]["exact_rate"]),
    ("대상 F1(micro)", B["fields"]["대상"]["f1_micro"], Q["fields"]["대상"]["f1_micro"]),
    ("지원가능 exact", B["fields"]["지원가능"]["exact_rate"], Q["fields"]["지원가능"]["exact_rate"]),
    ("지원불가사유 F1(micro)", B["fields"]["지원불가사유"]["f1_micro"], Q["fields"]["지원불가사유"]["f1_micro"]),
]

fig, ax = plt.subplots(figsize=(11, 6.4), dpi=160)
y = range(len(items))[::-1]
h = 0.36
base_vals = [100 * b for _, b, _ in items]
ft_vals = [100 * a for _, _, a in items]
ax.barh([v + h / 2 for v in y], base_vals, height=h, color="#9aa7b8", label="Base (Qwen3-4B-Instruct-2507)")
ax.barh([v - h / 2 for v in y], ft_vals, height=h, color="#2563eb", label="QLoRA fine-tuned (r=16, 3 epochs)")
for i, (_, b, a) in enumerate(items):
    yy = list(y)[i]
    ax.text(100 * b + 1.2, yy + h / 2, f"{100 * b:.1f}%", va="center", fontsize=8.5, color="#334155")
    ax.text(100 * a + 1.2, yy - h / 2, f"{100 * a:.1f}%  ({100 * (a - b):+.1f}%p)", va="center", fontsize=8.5, color="#1d4ed8")
ax.set_yticks(list(y))
ax.set_yticklabels([n for n, _, _ in items], fontsize=10)
ax.set_xlim(0, 125)
ax.set_xlabel("정확도 (%) — hold-out 검증셋 31건", fontsize=10)
ax.set_title("한국어 공모전 공고 → JSON 추출: Base vs QLoRA (Kaggle T4, fp16 QLoRA 4-bit)", fontsize=12.5, pad=12)
ax.legend(loc="lower right", fontsize=9.5, frameon=False)
ax.grid(axis="x", alpha=0.25)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.text(0.01, 0.012,
         f"학습: {M['train']['seconds']:.0f}s (3 epochs, {M['dataset']['n_train']}건) · 피크 VRAM {M['train']['peak_vram_gb']}GB · "
         f"GPU {M['gpu']} · libs: transformers {M['lib_versions'].get('transformers')}, peft {M['lib_versions'].get('peft')}, bitsandbytes {M['lib_versions'].get('bitsandbytes')}",
         fontsize=7.5, color="#475569")
plt.tight_layout(rect=(0, 0.03, 1, 1))
out_png = os.path.join(HERE, "out", "results_table.png")
plt.savefig(out_png)
print("saved", out_png)
