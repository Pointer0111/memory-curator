"""用 LME-V2 官方评测函数重新给所有已跑实验打分"""
import json
import re
import sys
import os

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm/lme_v2_harness")
from evaluation.qa_eval_metrics import (
    norm_phrase_set_match,
    norm_phrase_set_match_ordered,
    extract_boxed_answer,
    is_unknown,
)

DATA = "/root/autodl-tmp/memory-curator-mm/data/longmemeval-v2"
RUNS = "/root/autodl-tmp/memory-curator-mm/runs"

questions = {q["id"]: q for q in (json.loads(l) for l in open(f"{DATA}/questions.jsonl"))}


def official_eval(pred, gold, eval_spec):
    """解析 eval_function 字符串并调用官方评测"""
    parts = eval_spec.split("|")
    func_name = parts[0]
    kwargs = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            if v.lower() in ("true", "false"):
                kwargs[k] = v.lower() == "true"
            elif v.startswith("["):
                kwargs[k] = v.strip("[]").split(",")
            else:
                kwargs[k] = v

    if func_name == "norm_phrase_set_match":
        # 处理 separators
        if "separators" in kwargs and isinstance(kwargs["separators"], str):
            kwargs["separators"] = list(kwargs["separators"])
        return 1.0 if norm_phrase_set_match(pred, gold, **kwargs) else 0.0
    elif func_name == "norm_phrase_set_match_ordered":
        if "separators" in kwargs and isinstance(kwargs["separators"], str):
            kwargs["separators"] = list(kwargs["separators"])
        return 1.0 if norm_phrase_set_match_ordered(pred, gold, **kwargs) else 0.0
    else:
        # 未知函数，退回精确匹配
        return 1.0 if pred.strip().lower() == gold.strip().lower() else 0.0


def rescore_file(fname):
    path = os.path.join(RUNS, fname)
    if not os.path.exists(path):
        return None
    recs = [json.loads(l) for l in open(path)]
    for r in recs:
        q = questions.get(r["qid"])
        if q is None:
            r["official_score"] = 0.0
            continue
        # 重新提取 boxed answer（如果 pred 是原始文本）
        pred = r.get("pred", "")
        # 用官方提取
        extracted = extract_boxed_answer(pred) or pred.strip()
        r["official_score"] = official_eval(extracted, q["answer"], q.get("eval_function", ""))

    avg = sum(r["official_score"] for r in recs) / len(recs)
    by_type = {}
    for r in recs:
        by_type.setdefault(r["question_type"], []).append(r["official_score"])

    return {
        "file": fname, "overall": avg,
        "by_type": {t: sum(v)/len(v) for t, v in sorted(by_type.items())},
        "recs": recs,
    }


# 重新打分所有实验
FILES = [
    "no_context_n50.jsonl",
    "text_rag_n50.jsonl",
    "vl_rag_n50.jsonl",
    "all_goals_n50.jsonl",
    "all_goals_vl_n50.jsonl",
    "oracle_n50.jsonl",
]

print("=" * 60)
print("LME-V2 官方评测下的多模态容量地图（重打分）")
print("=" * 60)

for fname in FILES:
    result = rescore_file(fname)
    if result is None:
        print(f"\n{fname}: NOT FOUND")
        continue

    cond = fname.replace("_n50.jsonl", "")
    print(f"\n{cond} (n={len(result['recs'])})")
    print(f"  Overall: {result['overall']:.3f}")
    for t, s in result["by_type"].items():
        print(f"    {t:25s} {s:.3f}")

    # 保存重打分结果
    outpath = os.path.join(RUNS, fname.replace(".jsonl", "_rescored.jsonl"))
    with open(outpath, "w") as f:
        for r in result["recs"]:
            f.write(json.dumps(r) + "\n")

print("\n" + "=" * 60)
print("RESCORE_DONE")
