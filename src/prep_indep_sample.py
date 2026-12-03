"""构造独立 judge 复判样本：s7 测试集 96 题 × 6 条件。
从各 judged 文件取原始 pred（与 flash judge 所见一致）。"""
import json

OUT = "memory-curator/runs/indep_judge_sample.jsonl"

test_qids = set(r["qid"] for r in
                (json.loads(l) for l in open("memory-curator/runs/student_eval.jsonl", encoding="utf-8")))

# (文件, 目标cond标签, 文件内cond过滤)
SOURCES = [
    ("memory-curator/runs/student_eval_judged.jsonl", "student", None),
    ("memory-curator/runs/teacher_v3_eval_judged.jsonl", "teacher", None),
    ("memory-curator/runs/bm25_direct_eval_judged.jsonl", "bm25_direct", None),
    ("memory-curator/runs/oracle_wrapped_eval_judged.jsonl", "oracleW", None),
    ("memory-curator/runs/day1_preds_judged.jsonl", "full", "full"),
    ("memory-curator/runs/teacher_goldonly_eval_judged.jsonl", "goldonly", None),
]

recs = []
for path, label, cond_filter in SOURCES:
    n = 0
    for r in (json.loads(l) for l in open(path, encoding="utf-8")):
        if r["qid"] not in test_qids or r["judge"] < 0:
            continue
        if cond_filter and r.get("cond") != cond_filter:
            continue
        recs.append({"qid": r["qid"], "cond": label, "qtype": r["qtype"],
                     "pred": r["pred"], "gold": str(r["gold"])})
        n += 1
    print(f"{label:12s} <- {path.split('/')[-1]:45s} n={n}")

import collections
cnt = collections.Counter((r["qid"], r["cond"]) for r in recs)
assert all(v == 1 for v in cnt.values()), f"dup: {[k for k,v in cnt.items() if v>1][:5]}"

with open(OUT, "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"\nwrote {OUT}: {len(recs)} records "
      f"({len(set(r['qid'] for r in recs))} qids × {len(set(r['cond'] for r in recs))} conds)")
