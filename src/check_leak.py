"""教师 payload 泄漏核查：gold 答案字符串出现在 payload 里的比例（对照：gold 会话里出现的比例）。
另抽 temporal 题看日期头是否在场（0.845 超 oracle 的假设成因）。"""
import json

payloads = [json.loads(l) for l in open("memory-curator/runs/teacher_payloads.jsonl", encoding="utf-8")]
data = json.load(open("memory-curator/data/longmemeval_s.json", encoding="utf-8"))
qmap = {s["question_id"]: s for s in data}

hit_payload, hit_sessions, n = 0, 0, 0
by_type = {}
for r in payloads:
    if not r["payload"]:
        continue
    s = qmap[r["qid"]]
    gold = str(r["gold"]).lower()
    sess_text = " ".join(t["content"] for sess in s["haystack_sessions"]
                         for t in sess if sid_in(s, sess)) if False else None
    # gold 会话原文（oracle 条件的信息）
    keep = set(s["answer_session_ids"])
    gold_text = " ".join(t["content"] for sid, sess in
                         zip(s["haystack_session_ids"], s["haystack_sessions"])
                         if sid in keep for t in sess).lower()
    n += 1
    hp = gold in r["payload"].lower()
    hs = gold in gold_text
    hit_payload += hp
    hit_sessions += hs
    t = r["qtype"]
    by_type.setdefault(t, [0, 0])
    by_type[t][0] += hp
    by_type[t][1] += 1

print(f"n={n}")
print(f"gold string in PAYLOAD: {hit_payload/n:.3f}")
print(f"gold string in GOLD-SESSIONS(oracle信息): {hit_sessions/n:.3f}")
print("\nby qtype (payload hit rate):")
for t, (h, c) in sorted(by_type.items()):
    print(f"  {t}: {h}/{c} = {h/c:.2f}")

# temporal 抽查：payload 里有没有日期头
temp = [r for r in payloads if "temporal" in r["qtype"] and r["payload"]][:3]
print("\ntemporal payload samples (first 300 chars):")
for r in temp:
    print("---", r["qid"][:10])
    print(r["payload"][:300])
