"""终版矩阵：96 测试题上的 student / teacher / bm25_direct 同题配对对比。"""
import json

test_qids = set(r["qid"] for r in
                (json.loads(l) for l in open("memory-curator/runs/student_eval.jsonl",
                                             encoding="utf-8")))

def load_judged(path):
    return {r["qid"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8"))
            if r["judge"] >= 0}

sj = load_judged("memory-curator/runs/student_eval_judged.jsonl")
tj = load_judged("memory-curator/runs/teacher_v3_eval_judged.jsonl")
bj = load_judged("memory-curator/runs/bm25_direct_eval_judged.jsonl")

rows = []
for qid in test_qids:
    if qid in sj and qid in tj and qid in bj:
        rows.append((qid, sj[qid]["judge"], tj[qid]["judge"], bj[qid]["judge"]))
n = len(rows)
print(f"n={n} (三方都有判分的题)")
print(f"student:      {sum(r[1] for r in rows)/n:.3f}")
print(f"teacher v3:   {sum(r[2] for r in rows)/n:.3f}")
print(f"bm25_direct:  {sum(r[3] for r in rows)/n:.3f}")
for i, name in ((1, "student"), (2, "teacher"), (3, "bm25")):
    for j, name2 in ((1, "student"), (2, "teacher"), (3, "bm25")):
        if i < j:
            d = sum(r[i] - r[j] for r in rows) / n
            print(f"paired {name}-{name2}: {d:+.3f}")
