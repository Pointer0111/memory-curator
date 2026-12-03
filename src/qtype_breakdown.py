"""教师 vs oracle_wrapped 按题型对比 + payload 压缩率按题型。"""
import json

tj = [json.loads(l) for l in open("memory-curator/runs/teacher_eval_judged.jsonl", encoding="utf-8")]
oj = [json.loads(l) for l in open("memory-curator/runs/oracle_wrapped_eval_judged.jsonl", encoding="utf-8")]
pl = {r["qid"]: r for r in (json.loads(l) for l in open("memory-curator/runs/teacher_payloads.jsonl", encoding="utf-8"))}
data = json.load(open("memory-curator/data/longmemeval_s.json", encoding="utf-8"))
qmap = {s["question_id"]: s for s in data}

tmap = {r["qid"]: r for r in tj}
omap = {r["qid"]: r for r in oj}
types = sorted(set(r["qtype"] for r in tj))
print(f"{'qtype':28s} {'teacher':>8s} {'oracleW':>8s} {'gap':>6s} {'payload/gold':>12s} {'n':>3s}")
for t in types:
    tsub = [r for r in tj if r["qtype"] == t and r["judge"] >= 0]
    osub = [r for r in oj if r["qtype"] == t and r["judge"] >= 0]
    ta = sum(r["judge"] for r in tsub) / max(len(tsub), 1)
    oa = sum(r["judge"] for r in osub) / max(len(osub), 1)
    ratios = []
    for r in tsub:
        s = qmap[r["qid"]]
        keep = set(s["answer_session_ids"])
        gold_chars = sum(len(t["content"]) for sid, sess in
                         zip(s["haystack_session_ids"], s["haystack_sessions"])
                         if sid in keep for t in sess)
        p = pl.get(r["qid"], {}).get("payload_chars", 0)
        if gold_chars:
            ratios.append(p / gold_chars)
    ratios.sort()
    med = ratios[len(ratios)//2] if ratios else 0
    print(f"{t:28s} {ta:8.3f} {oa:8.3f} {oa-ta:+6.3f} {med:12.2f} {len(tsub):3d}")
