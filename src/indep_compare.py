"""双 judge 终版对比（修正 oracleW 标签映射）。"""
import collections
import json

qj = [json.loads(l) for l in open("memory-curator/runs/indep_qwen_judged.jsonl", encoding="utf-8")]

# flash 侧：cond 字段实际值 → 我们的标签
FKEY = {"student": "student", "teacher": "teacher", "bm25_direct": "bm25_direct",
        "oracleW": "oracle_wrapped", "full": "full", "goldonly": "teacher"}
FSRC = {"student": "student_eval_judged", "teacher": "teacher_v3_eval_judged",
        "bm25_direct": "bm25_direct_eval_judged", "oracleW": "oracle_wrapped_eval_judged",
        "full": "day1_preds_judged", "goldonly": "teacher_goldonly_eval_judged"}

fj = {}
for label, src in FSRC.items():
    for r in (json.loads(l) for l in open(f"memory-curator/runs/{src}.jsonl", encoding="utf-8")):
        if label == "full" and r.get("cond") != "full":
            continue
        if label != "full" and r.get("cond") != FKEY[label]:
            continue
        fj[r["qid"] + "|" + label] = r["judge"]

stats = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in qj:
    if r["qwen_judge"] < 0:
        continue
    fv = fj.get(r["qid"] + "|" + r["cond"])
    if fv is None or fv < 0:
        continue
    st = stats[r["cond"]]
    st[0] += r["qwen_judge"]
    st[1] += fv
    st[2] += (r["qwen_judge"] == fv)
    st[3] += 1

print(f"{'cond':12s} {'qwen4B':>7s} {'flash':>7s} {'agree':>6s} {'n':>4s}")
for c, (q, f, a, n) in sorted(stats.items()):
    print(f"{c:12s} {q/n:7.3f} {f/n:7.3f} {a/n:6.3f} {n:4d}")
