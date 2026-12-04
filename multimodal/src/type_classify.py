"""修法 2 前置：题型判别难度测试
(1) API 零样本判题型（上限参考）
(2) 学生 LoRA 零样本判题型（看训练过的学生是否已隐式学到题型）
"""
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import DATA, call_api

TYPES = ["information_extraction", "knowledge_update", "multi_session_reasoning", "temporal_reasoning"]
qs_all = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}
test_ids = json.load(open(f"{DATA}/stratified_ids.json"))
qs = [qs_all[i] for i in test_ids]

PROMPT = """Classify this question about a user's past conversations into exactly one category:

- information_extraction: asks about a specific detail from a past conversation or image (what/where/which entity)
- knowledge_update: asks about a fact that may have changed over time, requiring the LATEST value
- multi_session_reasoning: requires combining or counting across multiple sessions (how many, total, same or different)
- temporal_reasoning: asks about dates, durations, or time ordering

Question: {q}

Output ONLY the category name."""

VLLM = "http://127.0.0.1:8000/v1/chat/completions"


def api_classify(q):
    out = call_api(PROMPT.format(q=q["question"]), [], max_tokens=32)
    out = out.strip().lower()
    for t in TYPES:
        if t in out:
            return t
    return "unknown"


def student_classify(q):
    body = {"model": "curator", "messages": [{"role": "user", "content": PROMPT.format(q=q["question"])}],
            "max_tokens": 32, "temperature": 0}
    try:
        txt = requests.post(VLLM, json=body, timeout=60).json()["choices"][0]["message"]["content"].lower()
        for t in TYPES:
            if t in txt:
                return t
    except Exception:
        pass
    return "unknown"


def main():
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        api_preds = list(ex.map(api_classify, qs))
        stu_preds = list(ex.map(student_classify, qs))
    gold = [q["question_type"] for q in qs]

    for name, preds in [("API qwen3-vl-plus", api_preds), ("学生 LoRA 零样本", stu_preds)]:
        acc = sum(p == g for p, g in zip(preds, gold)) / len(gold)
        print(f"\n=== {name}: 题型判别准确率 {acc:.3f} ===")
        cm = Counter((g, p) for g, p in zip(gold, preds))
        print(f"{'gold\\\\pred':28s}" + "".join(f"{t[:8]:>10s}" for t in TYPES))
        for g in TYPES:
            print(f"{g:28s}" + "".join(f"{cm.get((g, p), 0):10d}" for p in TYPES))
    print(f"\n({time.time()-t0:.0f}s)\nTYPE_CLASSIFY_DONE")


if __name__ == "__main__":
    main()
