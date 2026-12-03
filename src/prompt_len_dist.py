"""量训练 prompt 的 token 分布（教师 v2 payload + 全量 haystack 输入）。"""
import json

from transformers import AutoTokenizer

MODEL = "/root/autodl-tmp/models/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(MODEL)

data = json.load(open("/root/autodl-tmp/memory-curator/data/longmemeval_s.json"))
qmap = {s["question_id"]: s for s in data}
payloads = [json.loads(l) for l in open(
    "/root/autodl-tmp/memory-curator/runs/teacher_payloads_v2.jsonl", encoding="utf-8")]


def format_haystack(s):
    parts = []
    for date, sid, sess in zip(s["haystack_dates"], s["haystack_session_ids"],
                               s["haystack_sessions"]):
        lines = [f"[{date}]"]
        for t in sess:
            role = "User" if t["role"] == "user" else "Assistant"
            lines.append(f"{role}: {t['content']}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


lens = []
for r in payloads[:80]:
    if not r["payload"] or r["qid"] not in qmap:
        continue
    s = qmap[r["qid"]]
    text = format_haystack(s)
    n = len(tok(text, add_special_tokens=False).input_ids)
    lens.append(n + len(r["payload"]) // 3)

lens.sort()
n = len(lens)
print(f"n={n}")
for p in (10, 25, 50, 75, 90, 95, 100):
    print(f"p{p}: {lens[min(int(n * p / 100), n - 1)]}")
