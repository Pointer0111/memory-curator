"""修法 2：题型条件化策展器
学生只判题型 → 查表得 (retriever, k, need_img)
查表来源：训练集（排除 60 测试题）的 oracle 标签按题型取众数
对比：学生联合决策 v1（0.383）/ 固定 emb30（0.467）/ oracle（0.550）
"""
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import DATA
from judge_eval import call_judge, build_prompt
from teacher_curate import number_turns, qs
from eval_student import execute
from type_classify import student_classify, TYPES

labels = json.load(open("/root/autodl-tmp/memory-curator-mm/runs/memlens/curation_labels.json"))
test_ids = set(json.load(open(f"{DATA}/stratified_ids.json")))


def build_policy():
    """从训练集标签按题型取众数策略"""
    train = [l for l in labels if l["qid"] not in test_ids]
    policy = {}
    for t in TYPES:
        ls = [l for l in train if l["qtype"] == t]
        if not ls:
            continue
        policy[t] = {
            "retriever": Counter(l["retriever"] for l in ls).most_common(1)[0][0],
            "k": Counter(l["k"] for l in ls).most_common(1)[0][0],
            "need_images": Counter(l["need_img"] for l in ls).most_common(1)[0][0],
        }
    return policy


def main():
    policy = build_policy()
    print("=== 题型 → 策略查表（训练集众数）===")
    for t, p in policy.items():
        print(f"  {t:25s} → {p}")
    print()

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for q in qs:
            _, flat = number_turns(q)
            pred_type = student_classify(q)
            dec = policy.get(pred_type, {"retriever": "emb", "k": 30, "need_images": True})
            score, rec, img_ok, ni, nc = execute(q, flat, dec)
            rows.append({"qid": q["question_id"], "gold_type": q["question_type"],
                         "pred_type": pred_type, "dec": dec, "score": score,
                         "recall": rec, "img_ok": img_ok, "n_img": ni})
    avg = sum(r["score"] for r in rows) / len(rows)
    print(f"=== 题型条件化策展器 (n={len(rows)}) ===")
    print(f"准确率: {avg:.3f}   (对比: 联合决策 0.383 | 固定 0.467 | oracle 0.550)")
    print(f"证据召回: {sum(r['recall'] for r in rows)/len(rows):.3f} | 视觉正确: {sum(r['img_ok'] for r in rows)/len(rows):.3f}")
    print(f"\n{'gold_type':25s} {'n':>3s} {'acc':>6s}")
    for t in TYPES:
        rs = [r for r in rows if r["gold_type"] == t]
        if rs:
            print(f"{t:25s} {len(rs):3d} {sum(r['score'] for r in rs)/len(rs):6.3f}")
    # 混淆：判错题型时的得分
    correct_t = [r for r in rows if r["pred_type"] == r["gold_type"]]
    wrong_t = [r for r in rows if r["pred_type"] != r["gold_type"]]
    print(f"\n题型判对 ({len(correct_t)}): acc={sum(r['score'] for r in correct_t)/max(len(correct_t),1):.3f}")
    print(f"题型判错 ({len(wrong_t)}): acc={sum(r['score'] for r in wrong_t)/max(len(wrong_t),1):.3f}")
    with open("/root/autodl-tmp/memory-curator-mm/runs/memlens/type_conditional_eval.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n({time.time()-t0:.0f}s)\nTYPE_CONDITIONAL_DONE")


if __name__ == "__main__":
    main()
