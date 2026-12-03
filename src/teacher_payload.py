"""蒸馏臂 Phase-1：教师策展数据生成（本地跑，调包月 flash API）。
教师看全量会话历史+问题 → 产出证据 payload（逐字轮次摘录）。
产出 runs/teacher_payloads.jsonl（增量+断点续跑+6并行）。
后续：payload 喂冻结 4B 读取端 → 教师-天花板（必须 > full 0.486 才放量）。
用法: python teacher_payload.py --n 100 --out runs/teacher_payloads.jsonl
"""
import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_S = os.path.join(BASE_DIR, "..", "data", "longmemeval_s.json")
SECRETS = os.path.join(BASE_DIR, "..", ".env")

TEACHER_PROMPT = """You are a memory curator for a long-term conversational assistant.
Below is the full conversation history between a user and an assistant (multiple sessions, chronological), followed by a question.

Your job: produce an EVIDENCE PAYLOAD that a separate answering model (which sees ONLY your payload and the question) can use to answer correctly.

Rules:
- Output complete turns as verbatim excerpts, one per line, formatted as "User: ..." or "Assistant: ...".
- Keep exact wording of names, numbers, dates, and preferences. Never paraphrase specifics.
- Include every turn needed to answer; if the answer depends on neighboring context, include that context too.
- If a fact changed over time (preferences, plans, statuses, schedules), include BOTH the earlier statement AND the later statement, so the reader can identify the current value.
- You may prepend a session date like "[2023/05/20]" before its turns.
- Do NOT answer the question. Output ONLY the payload, no commentary.
- Prefer completeness over brevity: missing evidence cannot be recovered; extra related evidence is tolerable.

=== CONVERSATION HISTORY ===
{haystack}
=== END OF HISTORY ===

Question: {question}

Evidence payload:"""


def load_secrets(path=SECRETS):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "..", "runs", "teacher_payloads.jsonl"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    sec = load_secrets()
    data = json.load(open(DATA_S, encoding="utf-8"))[:args.n]

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    print(f"questions={len(data)} done={len(done)}", flush=True)

    import threading
    lock = threading.Lock()
    fout = open(args.out, "a", encoding="utf-8")

    def work(s):
        if s["question_id"] in done:
            return
        prompt = TEACHER_PROMPT.format(haystack=format_haystack(s),
                                       question=s["question"])
        payload = ""
        for attempt in range(3):
            try:
                r = requests.post(sec["TP_BASE"].rstrip("/") + "/chat/completions",
                                  timeout=600,
                                  headers={"Authorization": f"Bearer {sec['TP_KEY']}"},
                                  json={"model": "deepseek-v4.1-flash-1017",
                                        "messages": [{"role": "user", "content": prompt}],
                                        "temperature": 0.0, "max_tokens": 4096,
                                        "enable_thinking": False})
                r.raise_for_status()
                payload = r.json()["choices"][0]["message"]["content"].strip()
                if payload:
                    break
            except Exception as e:
                print(f"  retry {s['question_id'][:8]}: {repr(e)[:120]}", flush=True)
                time.sleep(5)
        rec = {"qid": s["question_id"], "qtype": s["question_type"],
               "payload": payload[:20000], "gold": s["answer"],
               "payload_chars": len(payload)}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        n = 0
        for _ in ex.map(work, data):
            n += 1
            if n % 10 == 0:
                print(f"{n}/{len(data)} ({time.time()-t0:.0f}s)", flush=True)
    fout.close()

    # 统计
    recs = [json.loads(l) for l in open(args.out, encoding="utf-8")]
    lens = [r["payload_chars"] for r in recs]
    empty = sum(1 for r in recs if not r["payload"])
    if lens:
        print(f"\n payloads={len(recs)} empty={empty} "
              f"chars: min={min(lens)} med={sorted(lens)[len(lens)//2]} max={max(lens)}")
    print("TEACHER_DONE", flush=True)


if __name__ == "__main__":
    main()
