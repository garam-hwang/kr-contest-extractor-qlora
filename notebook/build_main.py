# -*- coding: utf-8 -*-
"""Build the main Kaggle notebook (KR contest info extractor QLoRA on T4) + metadata."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PORTFOLIO_DIR = os.path.dirname(HERE)
DATA_GEN = os.path.join(PORTFOLIO_DIR, "data", "dataset_gen.py")
with open(DATA_GEN, encoding="utf-8") as f:
    dataset_src = f.read()
dataset_src = dataset_src.split('if __name__ == "__main__":')[0].rstrip() + "\n"

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src})


# ---------------------------------------------------------------- markdown
md("""# Korean Contest Notice → Structured JSON Extractor (QLoRA, Qwen3-4B-Instruct-2507, Kaggle T4)

**목표**: 한국어 공모전·대외활동 공고문에서 핵심 항목 7개를 JSON으로 추출하는 소형 LLM을 **Kaggle 무료 GPU(T4 16GB)에서 QLoRA(4-bit NF4 + LoRA, fp16 compute)**로 파인튜닝하고, **학습 전(Base) vs 학습 후(QLoRA)를 동일한 hold-out 검증셋에서 정량 비교**한다.

| 항목 | 내용 |
|---|---|
| 기저 모델 | `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, 4.0B, 게이트 없음) |
| 학습 방식 | QLoRA: 4-bit NF4 양자화 + LoRA(r=16, α=32, 7개 projection) + fp16 compute (T4) |
| 데이터 | 100% 합성 한국어 공고문 133건 (학습 102 / 검증 31) — 개인정보 없음, `example.com` 가상 연락처 |
| 출력 스키마 | `공고명`, `대상[]`, `마감일`, `제출형식[]`, `온라인전용`, `지원가능`, `지원불가사유[]` |
| 평가 | JSON 유효율(strict/lenient), 스키마 유효율, 필드별 exact match, 집합 필드 F1(micro) |
| 검증 함정 | 오프라인 참석 필수 vs 온라인 생중계(선택), 졸업예정자·휴학생·고학년 제한, 지역 제한, 연령 제한, 지난 마감일, 폐기(발표일·공고일) 날짜, '누구나' vs 지역 제한 등 |

노트북은 Private로만 실행했고, GPU 세션이 끝나면(커널 종료 시) 자동으로 정지한다.""")

# ---------------------------------------------------------------- cell 1 setup
code('''import os, sys, json, re, time, math, random, datetime, subprocess, importlib
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # T4 x2 세션 중 1번 GPU만 사용 (4-bit 4B 모델에 충분)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

RUN_START = time.time()

def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.stdout: print(r.stdout[-1800:])
    if r.returncode != 0: print("STDERR:", r.stderr[-1800:])
    return r

sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv")

import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda)
print("gpu count", torch.cuda.device_count())
GPU_NAME = torch.cuda.get_device_name(0)
GPU_MEM_GB = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
maj, mnr = torch.cuda.get_device_capability(0)
print("using gpu 0:", GPU_NAME, GPU_MEM_GB, "GB", f"sm{maj}{mnr}")

print("setup done")''')

# ---------------------------------------------------------------- cell 2 pinned stack
code('''# ===== 패키지 고정: Qwen3 QLoRA on T4에서 검증된 조합 =====
# (Unsloth의 Qwen3-4B-Instruct 노트북도 2026-12 기준 transformers==4.57.6 사용)
import subprocess, sys, importlib

PINNED = ["transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0"]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + PINNED,
                   capture_output=True, text=True)
print("pip install rc:", r.returncode)
if r.stdout: print(r.stdout[-800:])
if r.stderr: print(r.stderr[-1200:])

try:
    import bitsandbytes  # 이미지에 포함된 버전 그대로 사용 (torch와 ABI가 맞춰져 있음)
    print("bitsandbytes preinstalled:", bitsandbytes.__version__)
except Exception as e:
    print("bitsandbytes missing -> install:", repr(e)[:150])
    r2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "bitsandbytes"],
                        capture_output=True, text=True)
    print("pip install bitsandbytes rc:", r2.returncode, (r2.stderr or "")[-600:])

importlib.invalidate_caches()
LIB_VERSIONS = {}
for name in ["transformers", "peft", "bitsandbytes", "accelerate", "tokenizers", "huggingface_hub"]:
    try:
        m = importlib.import_module(name)
        LIB_VERSIONS[name] = getattr(m, "__version__", "?")
    except Exception as e:
        LIB_VERSIONS[name] = "MISSING"
print(LIB_VERSIONS)''')

# ---------------------------------------------------------------- cell 3 dataset
code('''# ===== 합성 데이터셋 생성기 (로컬 data/dataset_gen.py와 동일 코드) =====
''' + dataset_src + '''
items = build_dataset(42)
errs = validate(items)
assert not errs, errs[:5]
train_items = [x for x in items if x["split"] == "train"]
test_items = [x for x in items if x["split"] == "test"]
print("train", len(train_items), "| test", len(test_items), "| validation errors", len(errs))

from collections import Counter
for split, sub in (("train", train_items), ("test", test_items)):
    print(f"[{split}] 지원가능={dict(Counter(x['answer']['지원가능'] for x in sub))} | "
          f"온라인전용={dict(Counter(x['answer']['온라인전용'] for x in sub))} | "
          f"사유={dict(Counter(r for x in sub for r in x['answer']['지원불가사유']))}")
    print(f"        레이아웃={dict(Counter(x['meta']['layout'] for x in sub))} | "
          f"시나리오={dict(Counter(x['scenario'] for x in sub))}")

DATASET_STATS = {
    "n_train": len(train_items), "n_test": len(test_items),
    "train": {
        "eligible": dict(Counter(str(x["answer"]["지원가능"]) for x in train_items)),
        "reasons": dict(Counter(r for x in train_items for r in x["answer"]["지원불가사유"])),
        "online_only": dict(Counter(str(x["answer"]["온라인전용"]) for x in train_items)),
    },
    "test": {
        "eligible": dict(Counter(str(x["answer"]["지원가능"]) for x in test_items)),
        "reasons": dict(Counter(r for x in test_items for r in x["answer"]["지원불가사유"])),
        "online_only": dict(Counter(str(x["answer"]["온라인전용"]) for x in test_items)),
    },
}
print("\\n예시 공고문 1건:\\n" + train_items[0]["prompt"])
print("\\n정답:", json.dumps(train_items[0]["answer"], ensure_ascii=False))''')

# ---------------------------------------------------------------- cell 4 tokenizer
code('''from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_PARAMS_B = 4.02  # Hugging Face safetensors 메타데이터(total) 기준
MODEL_LICENSE = "apache-2.0"
MAX_NEW_TOKENS = 160

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
print("tokenizer:", type(tok).__name__, "| vocab", len(tok), "| eos", repr(tok.eos_token), "| pad", repr(tok.pad_token))

def render_prompt(item):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}],
        tokenize=False, add_generation_prompt=True)

def render_full(item):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]},
         {"role": "assistant", "content": json.dumps(item["answer"], ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=False)

train_texts = [render_full(x) for x in train_items]
test_prompts = [render_prompt(x) for x in test_items]
full_lens = [len(tok(t, add_special_tokens=False).input_ids) for t in train_texts]
pr_lens = [len(tok(t, add_special_tokens=False).input_ids) for t in test_prompts]
MAX_LEN = 64 * math.ceil((max(full_lens) + 8) / 64)
print("full tokens: min %d / p50 %d / max %d -> MAX_LEN=%d" % (
    min(full_lens), sorted(full_lens)[len(full_lens) // 2], max(full_lens), MAX_LEN))
print("prompt tokens: min %d / p50 %d / max %d | max_new_tokens=%d" % (
    min(pr_lens), sorted(pr_lens)[len(pr_lens) // 2], max(pr_lens), MAX_NEW_TOKENS))''')

# ---------------------------------------------------------------- cell 5 model load
code('''from transformers import AutoModelForCausalLM, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
t0 = time.time()
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map={"": 0}, torch_dtype=torch.float16)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map={"": 0}, dtype=torch.float16)
LOAD_SECONDS = round(time.time() - t0, 1)
print("model loaded:", type(model).__name__, "| seconds", LOAD_SECONDS,
      "| VRAM allocated %.2f GB" % (torch.cuda.memory_allocated() / 1024**3))
print("config:", model.config.model_type, "| hidden", model.config.hidden_size,
      "| layers", model.config.num_hidden_layers, "| vocab", model.config.vocab_size,
      "| reported params %.2fB (%s)" % (MODEL_PARAMS_B, MODEL_LICENSE))''')

# ---------------------------------------------------------------- cell 6 metrics
code('''FIELD_KEYS = ["공고명", "대상", "마감일", "제출형식", "온라인전용", "지원가능", "지원불가사유"]
LIST_FIELDS = ["대상", "제출형식", "지원불가사유"]
SCALAR_FIELDS = ["공고명", "마감일", "온라인전용", "지원가능"]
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
    s = re.sub(r"^```(?:json)?\\s*", "", s)
    s = re.sub(r"\\s*```$", "", s)
    obj = strict_parse(s)
    if obj is not None:
        return obj
    m = re.search(r"\\{.*?\\}", text, flags=re.S)
    if m:
        return strict_parse(m.group(0))
    return None

def norm_name(s):
    return re.sub(r"\\s+", " ", str(s)).strip().strip("「」\\"'")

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

def evaluate(raw_outputs, items, label):
    n = len(items)
    strict_valid = sum(1 for t in raw_outputs if strict_parse(t) is not None)
    parsed = [lenient_parse(t) for t in raw_outputs]
    lenient_valid = sum(1 for o in parsed if o is not None)
    schema_valid = sum(1 for o in parsed if is_schema_valid(o))
    exact = {k: 0 for k in FIELD_KEYS}
    tp_sum = {k: 0 for k in LIST_FIELDS}
    fp_sum = {k: 0 for k in LIST_FIELDS}
    fn_sum = {k: 0 for k in LIST_FIELDS}
    all_exact = 0
    for obj, it in zip(parsed, items):
        gold = it["answer"]
        if obj is None:
            continue
        row_ok = True
        ok = isinstance(obj.get("공고명"), str) and norm_name(obj["공고명"]) == norm_name(gold["공고명"])
        exact["공고명"] += int(ok); row_ok &= ok
        ok = obj.get("마감일", "__missing__") == gold["마감일"]
        exact["마감일"] += int(ok); row_ok &= ok
        for k in ("온라인전용", "지원가능"):
            ok = obj.get(k) is gold[k]
            exact[k] += int(ok); row_ok &= ok
        for k in LIST_FIELDS:
            v = obj.get(k)
            v = v if isinstance(v, list) and all(isinstance(x, str) for x in v) else []
            f, p, r, tp, fp, fn = prf(v, gold[k])
            ok = set(v) == set(gold[k])
            exact[k] += int(ok); row_ok &= ok
            tp_sum[k] += tp; fp_sum[k] += fp; fn_sum[k] += fn
        all_exact += int(row_ok)
    fields = {}
    for k in FIELD_KEYS:
        d = {"exact_rate": round(exact[k] / n, 4)}
        if k in LIST_FIELDS:
            tp, fp, fn = tp_sum[k], fp_sum[k], fn_sum[k]
            d["f1_micro"] = round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 1.0
            d["precision_micro"] = round(tp / (tp + fp), 4) if (tp + fp) else None
            d["recall_micro"] = round(tp / (tp + fn), 4) if (tp + fn) else None
            d["tp"] = tp; d["fp"] = fp; d["fn"] = fn
        fields[k] = d
    macro = sum(fields[k]["exact_rate"] for k in FIELD_KEYS) / len(FIELD_KEYS)
    return {
        "label": label, "n": n,
        "json_valid_rate": round(strict_valid / n, 4),
        "json_lenient_rate": round(lenient_valid / n, 4),
        "schema_valid_rate": round(schema_valid / n, 4),
        "all_fields_exact_rate": round(all_exact / n, 4),
        "macro_field_exact": round(macro, 4),
        "fields": fields,
    }

def generate_outputs(model, prompts, batch_size=8, max_new_tokens=MAX_NEW_TOKENS):
    model.eval()
    outs = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        new_tokens = gen[:, enc.input_ids.shape[1]:]
        outs.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
        print("  generated %d/%d (%.1fs)" % (min(i + batch_size, len(prompts)), len(prompts), time.time() - t0), flush=True)
    return [o.strip() for o in outs]''')

# ---------------------------------------------------------------- cell 7 base eval
code('''# ===== 1) Base 모델 (파인튜닝 전) 검증셋 추론 =====
t0 = time.time()
base_outputs = generate_outputs(model, test_prompts)
BASE_EVAL_SECONDS = round(time.time() - t0, 1)
base_metrics = evaluate(base_outputs, test_items, "base")
print("BASE eval seconds", BASE_EVAL_SECONDS)
print(json.dumps(base_metrics, ensure_ascii=False, indent=2))
print("\\n--- Base 예시 출력 (test[0]) ---")
print(repr(base_outputs[0][:600]))''')

# ---------------------------------------------------------------- cell 8 training
code('''# ===== 2) QLoRA 파인튜닝 (fp16 compute, 4-bit NF4 + LoRA) =====
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import get_cosine_schedule_with_warmup

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
EPOCHS, GRAD_ACCUM, LR = 3, 8, 2e-4

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora_config = LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora_config)
model.enable_input_require_grads()
model.config.use_cache = False
tr_params, all_params = model.get_nb_trainable_parameters()
print("trainable params: {:,} / {:,} ({:.3f}%)".format(tr_params, all_params, 100 * tr_params / all_params))
trainable = [p for p in model.parameters() if p.requires_grad]

train_enc = [tok(t, return_tensors="pt", truncation=True, max_length=MAX_LEN).to("cuda") for t in train_texts]
print("tokenized", len(train_enc), "examples | longest", max(e.input_ids.shape[1] for e in train_enc), "tokens")

optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
steps_per_epoch = math.ceil(len(train_enc) / GRAD_ACCUM)
total_steps = steps_per_epoch * EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)
try:
    scaler = torch.amp.GradScaler("cuda")
except TypeError:
    scaler = torch.cuda.amp.GradScaler()

torch.manual_seed(42); random.seed(42)
train_log = []
torch.cuda.reset_peak_memory_stats()
for ep in range(EPOCHS):
    model.train()
    order = list(range(len(train_enc))); random.shuffle(order)
    losses = []
    skipped = 0
    t0 = time.time()
    for step, ix in enumerate(order):
        enc = train_enc[ix]
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, labels=enc.input_ids)
        loss = out.loss
        lv = float(loss.detach().float().item())
        if not math.isfinite(lv):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        losses.append(lv)
        scaler.scale(loss / GRAD_ACCUM).backward()
        if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(order):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
        if (step + 1) % 16 == 0 or step == 0:
            print("  epoch %d [%d/%d] loss %.4f elapsed %.0fs" % (
                ep + 1, step + 1, len(order), sum(losses) / max(1, len(losses)), time.time() - t0), flush=True)
    rec = {"epoch": ep + 1, "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
           "nonfinite_steps": skipped, "seconds": round(time.time() - t0, 1)}
    train_log.append(rec)
    print("EPOCH", rec, flush=True)

TRAIN_SECONDS = round(sum(r["seconds"] for r in train_log), 1)
PEAK_TRAIN_VRAM_GB = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
print("training seconds", TRAIN_SECONDS, "| peak VRAM GB", PEAK_TRAIN_VRAM_GB)''')

# ---------------------------------------------------------------- cell 9 ft eval
code('''# ===== 3) Fine-tuned(QLoRA) 모델 검증셋 추론 =====
model.gradient_checkpointing_disable()
model.config.use_cache = True
model.eval()
del train_enc
torch.cuda.empty_cache()

t0 = time.time()
ft_outputs = generate_outputs(model, test_prompts)
FT_EVAL_SECONDS = round(time.time() - t0, 1)
ft_metrics = evaluate(ft_outputs, test_items, "fine_tuned")
print("FT eval seconds", FT_EVAL_SECONDS)
print(json.dumps(ft_metrics, ensure_ascii=False, indent=2))
print("\\n--- QLoRA 예시 출력 (test[0]) ---")
print(repr(ft_outputs[0][:600]))''')

# ---------------------------------------------------------------- cell 10 compare + save
code('''# ===== 4) Base vs QLoRA 비교표 · 예시 · 산출물 저장 =====
def pct(x):
    return "-" if x is None else "%.1f%%" % (100 * x)

rows = [
    ("JSON 유효율 (strict)", base_metrics["json_valid_rate"], ft_metrics["json_valid_rate"]),
    ("JSON 파싱 가능 (lenient)", base_metrics["json_lenient_rate"], ft_metrics["json_lenient_rate"]),
    ("스키마 유효율", base_metrics["schema_valid_rate"], ft_metrics["schema_valid_rate"]),
    ("전체 7필드 완전 일치", base_metrics["all_fields_exact_rate"], ft_metrics["all_fields_exact_rate"]),
    ("필드별 exact 평균", base_metrics["macro_field_exact"], ft_metrics["macro_field_exact"]),
]
for k in FIELD_KEYS:
    rows.append((k + " exact", base_metrics["fields"][k]["exact_rate"], ft_metrics["fields"][k]["exact_rate"]))
    if k in LIST_FIELDS:
        rows.append((k + " F1(micro)", base_metrics["fields"][k]["f1_micro"], ft_metrics["fields"][k]["f1_micro"]))

print("%-30s%10s%10s%11s" % ("metric", "Base", "QLoRA", "delta"))
print("-" * 61)
for name, b, a in rows:
    print("%-30s%10s%10s%+10.1f%%p" % (name, pct(b), pct(a), 100 * (a - b)))

# 필드별 F1 precision/recall 요약 (목록 필드)
print("\\n[목록 필드 micro P/R/F1]")
for k in LIST_FIELDS:
    b, a = base_metrics["fields"][k], ft_metrics["fields"][k]
    print("%-8s Base  P=%s R=%s F1=%.4f (TP %d FP %d FN %d)" % (
        k, pct(b["precision_micro"]), pct(b["recall_micro"]), b["f1_micro"], b["tp"], b["fp"], b["fn"]))
    print("%-8s QLoRA P=%s R=%s F1=%.4f (TP %d FP %d FN %d)" % (
        k, pct(a["precision_micro"]), pct(a["recall_micro"]), a["f1_micro"], a["tp"], a["fp"], a["fn"]))

# 예시 3건 (정답 / Base / QLoRA)
sample_idx = []
for i, it in enumerate(test_items):
    if not (len(sample_idx) < 3):
        break
    if it["answer"]["지원가능"] is False and it["scenario"] in ("offline_fail", "region_fail", "age_fail", "multi_fail", "deadline_fail", "target_fail"):
        sample_idx.append(i)
if len(sample_idx) < 3:
    sample_idx = list(range(3))
examples = []
for i in sample_idx[:3]:
    it = test_items[i]
    ex = {"id": it["id"], "scenario": it["scenario"], "prompt": it["prompt"], "gold": it["answer"],
          "base_output": base_outputs[i], "qlora_output": ft_outputs[i]}
    examples.append(ex)
    print("\\n===== 예시", it["id"], "|", it["scenario"], "=====")
    print(it["prompt"])
    print("GOLD :", json.dumps(it["answer"], ensure_ascii=False))
    print("BASE :", base_outputs[i][:400].replace("\\n", " "))
    print("QLoRA:", ft_outputs[i][:400].replace("\\n", " "))

# 저장
RUN_INFO = {
    "run_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
    "model_id": MODEL_ID,
    "model_params_billions": MODEL_PARAMS_B,
    "model_license": MODEL_LICENSE,
    "gpu": GPU_NAME,
    "gpu_memory_gb": GPU_MEM_GB,
    "gpu_count_visible": torch.cuda.device_count(),
    "lib_versions": LIB_VERSIONS,
    "dataset": DATASET_STATS,
    "max_len": MAX_LEN,
    "max_new_tokens": MAX_NEW_TOKENS,
    "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT,
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
             "trainable_params": tr_params, "all_params": all_params},
    "train": {"epochs": EPOCHS, "grad_accum": GRAD_ACCUM, "lr": LR, "log": train_log,
              "seconds": TRAIN_SECONDS, "peak_vram_gb": PEAK_TRAIN_VRAM_GB},
    "timing_seconds": {"load": LOAD_SECONDS, "base_eval": BASE_EVAL_SECONDS,
                       "train": TRAIN_SECONDS, "ft_eval": FT_EVAL_SECONDS},
    "base_metrics": base_metrics,
    "qlora_metrics": ft_metrics,
    "comparison": [{"metric": n, "base": b, "qlora": a, "delta": round(a - b, 4)} for n, b, a in rows],
}
with open("/kaggle/working/metrics.json", "w", encoding="utf-8") as f:
    json.dump(RUN_INFO, f, ensure_ascii=False, indent=2)
with open("/kaggle/working/base_predictions.json", "w", encoding="utf-8") as f:
    json.dump([{"id": it["id"], "scenario": it["scenario"], "prompt": it["prompt"], "gold": it["answer"],
                "raw_output": out, "parsed": lenient_parse(out), "strict_valid": strict_parse(out) is not None}
               for it, out in zip(test_items, base_outputs)], f, ensure_ascii=False, indent=1)
with open("/kaggle/working/qlora_predictions.json", "w", encoding="utf-8") as f:
    json.dump([{"id": it["id"], "scenario": it["scenario"], "prompt": it["prompt"], "gold": it["answer"],
                "raw_output": out, "parsed": lenient_parse(out), "strict_valid": strict_parse(out) is not None}
               for it, out in zip(test_items, ft_outputs)], f, ensure_ascii=False, indent=1)
with open("/kaggle/working/examples.json", "w", encoding="utf-8") as f:
    json.dump(examples, f, ensure_ascii=False, indent=1)
adapter_dir = "/kaggle/working/adapter"
model.save_pretrained(adapter_dir)
adapter_bytes = sum(os.path.getsize(os.path.join(adapter_dir, fn)) for fn in os.listdir(adapter_dir))
print("\\nsaved:", sorted(os.listdir("/kaggle/working")))
print("adapter:", sorted(os.listdir(adapter_dir)), "%.1f MB" % (adapter_bytes / 1e6))
print("RESULT_JSON " + json.dumps({
    "model": MODEL_ID, "gpu": GPU_NAME, "n_train": len(train_items), "n_test": len(test_items),
    "base": {k: base_metrics[k] for k in ("json_valid_rate", "schema_valid_rate", "all_fields_exact_rate", "macro_field_exact")},
    "qlora": {k: ft_metrics[k] for k in ("json_valid_rate", "schema_valid_rate", "all_fields_exact_rate", "macro_field_exact")},
    "train_seconds": TRAIN_SECONDS, "peak_vram_gb": PEAK_TRAIN_VRAM_GB,
    "total_seconds": round(time.time() - RUN_START, 1),
}, ensure_ascii=False))
print("NOTEBOOK_COMPLETE total_seconds", round(time.time() - RUN_START, 1))''')

# ---------------------------------------------------------------- assemble
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isInternetEnabled": True,
                   "isGpuEnabled": True, "language": "python", "source": "github"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for c in cells:
    c["source"] = c["source"].rstrip("\n")

with open(os.path.join(HERE, "kr_contest_extractor_qlora_t4.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = {
    "id": "gureumsanchaek/kr-contest-extractor-qlora-t4",
    "title": "KR Contest Extractor QLoRA T4",
    "code_file": "kr_contest_extractor_qlora_t4.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": False,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
}
with open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("wrote main notebook:", os.path.join(HERE, "kr_contest_extractor_qlora_t4.ipynb"), "cells", len(cells))
