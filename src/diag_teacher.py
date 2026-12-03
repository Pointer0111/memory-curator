"""诊断教师3个失败案例 + payload 日期头统计 + 长度对照。"""
import json

import requests

payloads = [json.loads(l) for l in open("memory-curator/runs/teacher_payloads.jsonl", encoding="utf-8")]
data = json.load(open("memory-curator/data/longmemeval_s.json", encoding="utf-8"))
qmap = {s["question_id"]: s for s in data}

# 1. 日期头统计（teacher > oracle 的假设成因之一）
n_date = sum(1 for r in payloads if r["payload"] and "[2" in r["payload"])
print(f"payloads with [date] header: {n_date}/{len(payloads)}")

# 2. 长度对照：payload chars vs gold 会话 chars
ratios = []
for r in payloads:
    if not r["payload"]:
        continue
    s = qmap[r["qid"]]
    keep = set(s["answer_session_ids"])
    gold_chars = sum(len(t["content"]) for sid, sess in
                     zip(s["haystack_session_ids"], s["haystack_sessions"])
                     if sid in keep for t in sess)
    if gold_chars > 0:
        ratios.append(r["payload_chars"] / gold_chars)
ratios.sort()
print(f"payload/gold-session char ratio: med={ratios[len(ratios)//2]:.2f} "
      f"p25={ratios[len(ratios)//4]:.2f} p75={ratios[3*len(ratios)//4]:.2f}")

# 3. 失败3题：haystack 规模
fail_ids = {json.loads(l)["qid"] for l in open("memory-curator/runs/teacher_payloads.jsonl",
                                               encoding="utf-8")} ^ {s["question_id"] for s in data[:100]}
# 直接找前100题里没成功的
got = {r["qid"] for r in payloads if r["payload"]}
fails = [s for s in data[:100] if s["question_id"] not in got]
print(f"\nfailed questions: {len(fails)}")
for s in fails:
    total_chars = sum(len(t["content"]) for sess in s["haystack_sessions"] for t in sess)
    print(f"  {s['question_id'][:12]} qtype={s['question_type']} haystack_chars={total_chars} "
          f"sessions={len(s['haystack_sessions'])}")
