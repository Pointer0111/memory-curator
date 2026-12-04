"""Judge 质量评测：用已知真值的构造样本测各 LLM judge 的准确率和偏差
样本类型（每题构造 4 个）：
  TP        gold answer 原文           → 应判 1
  NEG_VAL   关键实体/数字替换            → 应判 0
  NEG_REFUSE "Insufficient information" → 应判 0
  PARA      同义改写                    → 应判 1
"""
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm/memlens_official")
from judge_prompts.base import QA_BENCHMARK_JUDGE_PROMPT
from judge_prompts.information_extraction import CRITERIA as IE_C, EXAMPLES as IE_E
from judge_prompts.multi_session_reasoning import CRITERIA as MSR_C, EXAMPLES as MSR_E
from judge_prompts.temporal_reasoning import CRITERIA as TR_C, EXAMPLES as TR_E
from judge_prompts.knowledge_update import CRITERIA as KU_C, EXAMPLES as KU_E

DATA = "/root/autodl-tmp/memory-curator-mm/data/memlens"
SUB_MAP = {
    "information_extraction": (IE_C, IE_E),
    "multi_session_reasoning": (MSR_C, MSR_E),
    "temporal_reasoning": (TR_C, TR_E),
    "knowledge_update": (KU_C, KU_E),
}

# 子类型 → judge 提示词 key
SUBKEY = {
    ("information_extraction", "entity"): "IE_Entity",
    ("information_extraction", "previnfo"): "IE_PreviousInfo",
    ("multi_session_reasoning", "entity_resolution"): "MSR_YesNo",
    ("multi_session_reasoning", "counting"): "MSR_Counting",
    ("multi_session_reasoning", "arithmetic"): "MSR_Arithmetic",
    ("temporal_reasoning", "duration_comparison"): "TR_DurationComparison",
    ("temporal_reasoning", "order_ranking"): "TR_OrderRanking",
    ("temporal_reasoning", "temporal_info_extraction"): "TR_DateExtraction",
    ("knowledge_update", "knowledge_update"): "KU_KnowledgeUpdate",
}

def judge_key(q):
    return SUBKEY[(q["question_type"], q["question_subtype"])]


def build_prompt(q):
    crit, ex = SUB_MAP[q["question_type"]]
    k = judge_key(q)
    return QA_BENCHMARK_JUDGE_PROMPT.format(
        task_criteria=crit[k], examples=ex.get(k, "")) + \
        f"\n\n[Question]: {q['question']}\n[Standard Answer]: {q['answer']}\n[Student Answer]: {{pred}}\n"


# ===== 构造样本 =====
NUM_RE = re.compile(r"\d[\d,]*\.?\d*")

def corrupt(answer):
    """替换数字或关键实体"""
    def bump(m):
        v = m.group().replace(",", "")
        try:
            f = float(v)
            nv = f * 2 + 7 if f < 100 else f * 1.5
            return str(int(nv)) if f == int(f) else f"{nv:.1f}"
        except ValueError:
            return m.group()
    if NUM_RE.search(answer):
        return NUM_RE.sub(bump, answer)
    # 无数字：反转首词或加 "not"
    words = answer.split()
    if len(words) >= 2:
        return "not " + answer
    return answer + " (incorrect)"

PARA = {
    "information_extraction": lambda a: a,  # IE 同义改写风险大，用原句
    "knowledge_update": lambda a: a,
}

def paraphrase(q, answer):
    """生成同义改写（保守：加前缀/后缀不改变语义）"""
    forms = [
        f"The answer is {answer}.",
        f"Based on the history, {answer}.",
        f"{answer.capitalize()}.",
    ]
    return random.Random(q["question_id"]).choice(forms)


def make_samples(q):
    return [
        ("TP", q["answer"], 1),
        ("NEG_VAL", corrupt(q["answer"]), 0),
        ("NEG_REFUSE", "Insufficient information", 0),
        ("PARA", paraphrase(q, q["answer"]), 1),
    ]


# ===== Judge 调用 =====
def load_api():
    key = base = ""
    with open("/root/autodl-tmp/memory-curator-mm/.env", encoding="utf-8") as f:
        for line in f:
            if "TP_KEY" in line: key = line.split("=", 1)[1].strip().strip("'\"")
            elif "TP_BASE" in line: base = line.split("=", 1)[1].strip().strip("'\"")
    return key, base
API_KEY, API_BASE = load_api()

def call_judge(model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512, "temperature": 0, "enable_thinking": False}
    for _ in range(3):
        try:
            r = requests.post(f"{API_BASE}/chat/completions",
                              headers={"Authorization": f"Bearer {API_KEY}"},
                              json=body, timeout=120)
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"]
            m = re.search(r'"answer_score"\s*:\s*(\d)', txt) or re.search(r'\[(\d)\s*point', txt)
            if m:
                return int(m.group(1)), txt
            # 退路：找 "deserves X point"
            m = re.search(r'deserves\s+(\d)', txt)
            if m:
                return int(m.group(1)), txt
            return -1, txt
        except Exception:
            time.sleep(2)
    return -1, ""

def substring_judge(pred, gold):
    """我们之前的子串匹配 judge，作为基线"""
    def norm(s):
        s = s.lower().strip().rstrip(".")
        s = re.sub(r"[^\w\s]", " ", s)
        return re.sub(r"\s+", " ", s)
    p, g = norm(pred), norm(gold)
    if not g: return 0
    if g in p or p in g: return 1
    gt, pt = set(g.split()), set(p.split())
    return 1 if gt and len(gt & pt) / len(gt) >= 0.8 else 0


def main():
    n_per_type = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    models = sys.argv[2].split(",") if len(sys.argv) > 2 else ["qwen3-vl-plus", "deepseek-v4.1-flash-1017", "qwen3.5-plus"]
    qs_all = json.load(open(f"{DATA}/dataset_32k.json"))
    # 分层：每题型 n 题，跳过拒答
    by_t = {}
    for q in qs_all:
        if q["question_type"] != "answer_refusal":
            by_t.setdefault(q["question_type"], []).append(q)
    qs = [q for t in by_t for q in by_t[t][:n_per_type]]

    samples = [(q, sk, pred, truth) for q in qs for sk, pred, truth in make_samples(q)]
    print(f"{len(qs)} 题 × 4 = {len(samples)} 样本; judges: {models + ['substring']}", flush=True)

    results = {}
    for model in models:
        t0 = time.time()
        with ThreadPoolExecutor(6) as ex:
            outs = list(ex.map(lambda s: call_judge(model, build_prompt(s[0]).replace("{pred}", s[2])), samples))
        results[model] = outs
        print(f"  {model}: {time.time()-t0:.0f}s", flush=True)

    # ===== 分析 =====
    print("\n" + "=" * 70)
    print(f"{'judge':28s} {'acc':>6s} {'TPR':>6s} {'TNR':>6s} {'PARA':>6s} {'fail':>5s}  bias")
    print("=" * 70)
    for model in models + ["substring"]:
        if model == "substring":
            preds = [substring_judge(s[2], s[0]["answer"]) for s in samples]
        else:
            preds = [o[0] for o in results[model]]
        truth = [s[3] for s in samples]
        kinds = [s[1] for s in samples]
        valid = [(p, t, k) for p, t, k in zip(preds, truth, kinds) if p >= 0]
        fail = sum(1 for p in preds if p < 0)
        acc = sum(p == t for p, t, _ in valid) / max(len(valid), 1)
        tpr = sum(p for p, t, k in valid if k == "TP") / max(sum(1 for k in kinds if k == "TP"), 1)
        tnr = sum(1 - p for p, t, k in valid if k in ("NEG_VAL", "NEG_REFUSE")) / \
              max(sum(1 for k in kinds if k in ("NEG_VAL", "NEG_REFUSE")), 1)
        para = sum(p for p, t, k in valid if k == "PARA") / max(sum(1 for k in kinds if k == "PARA"), 1)
        bias = "strict" if tnr > tpr + 0.05 else ("lenient" if tpr > tnr + 0.05 else "balanced")
        print(f"{model:28s} {acc:6.3f} {tpr:6.3f} {tnr:6.3f} {para:6.3f} {fail:5d}  {bias}")

    # 分题型
    print("\n=== 分题型准确率 ===")
    print(f"{'judge':28s} " + " ".join(f"{t[:8]:>8s}" for t in sorted(by_t)))
    for model in models + ["substring"]:
        preds = [substring_judge(s[2], s[0]["answer"]) for s in samples] if model == "substring" \
            else [o[0] for o in results[model]]
        row = f"{model:28s} "
        for t in sorted(by_t):
            idx = [i for i, s in enumerate(samples) if s[0]["question_type"] == t]
            row += f"{sum(preds[i] == samples[i][3] for i in idx) / len(idx):8.3f} "
        print(row)

    # 保存原始 judge 输出以便审阅
    json.dump({"samples": [(s[0]["question_id"], s[1], s[2], s[3]) for s in samples],
               "judge_outputs": {m: [o[1][:300] for o in results[m]] for m in models}},
              open("/root/autodl-tmp/memory-curator-mm/runs/judge_eval.json", "w"), ensure_ascii=False, indent=1)
    print("\nJUDGE_EVAL_DONE")


if __name__ == "__main__":
    main()
