"""96 题配对差 bootstrap CI（B=10000）+ LME oracle/s 问题集是否同一批的核查。"""
import json
import random

test_qids = set(r["qid"] for r in
                (json.loads(l) for l in open("memory-curator/runs/student_eval.jsonl",
                                             encoding="utf-8")))


def load_judged(path):
    return {r["qid"]: r["judge"] for r in (json.loads(l) for l in open(path, encoding="utf-8"))
            if r["judge"] >= 0}


sj = load_judged("memory-curator/runs/student_eval_judged.jsonl")
tj = load_judged("memory-curator/runs/teacher_v3_eval_judged.jsonl")
bj = load_judged("memory-curator/runs/bm25_direct_eval_judged.jsonl")

rows = [(sj[q], tj[q], bj[q]) for q in test_qids if q in sj and q in tj and q in bj]
n = len(rows)
print(f"n={n}")

for i, j, name in ((0, 1, "student-teacher"), (0, 2, "student-bm25"), (1, 2, "teacher-bm25")):
    diffs = [r[i] - r[j] for r in rows]
    mean = sum(diffs) / n
    rng = random.Random(7)
    boots = []
    for _ in range(10000):
        s = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(s) / n)
    boots.sort()
    lo, hi = boots[249], boots[9749]
    print(f"{name}: diff={mean:+.3f}  95%CI=[{lo:+.3f}, {hi:+.3f}]"
          f"  {'SIG' if lo > 0 or hi < 0 else 'ns'}")

# oracle 与 s 的问题集是否相同（决定扩样策略）
oracle = json.load(open("memory-curator/data/longmemeval_oracle.json", encoding="utf-8"))
s_data = json.load(open("memory-curator/data/longmemeval_s.json", encoding="utf-8"))
o_ids = {q["question_id"] for q in oracle}
s_ids = {q["question_id"] for q in s_data}
print(f"\noracle qids: {len(o_ids)}, s qids: {len(s_ids)}, overlap: {len(o_ids & s_ids)}")
