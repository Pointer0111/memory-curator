"""对照实验：oracle 证据用 teacher 同款 wrapper 格式喂读取端（vs Day-1 的角色轮格式）。
归因教师>oracle 的增益来源：选择 vs 格式。
用法: python eval_oracle_wrapped.py --out runs/oracle_wrapped_eval.jsonl
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor

import requests

READER_URL = "http://127.0.0.1:8000/v1/chat/completions"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"


def reader_chat(content, max_tokens=128, timeout=300):
    for _ in range(3):
        try:
            r = requests.post(READER_URL, timeout=timeout, json={
                "model": "reader",
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            time.sleep(2)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="runs/oracle_wrapped_eval.jsonl")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    data = json.load(open(DATA_S))[:args.n]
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
        keep = set(s["answer_session_ids"])
        lines = []
        for date, sid, sess in zip(s["haystack_dates"], s["haystack_session_ids"],
                                    s["haystack_sessions"]):
            if sid not in keep:
                continue
            lines.append(f"[{date}]")
            for t in sess:
                role = "User" if t["role"] == "user" else "Assistant"
                lines.append(f"{role}: {t['content']}")
        payload = "\n".join(lines)
        content = (f"Relevant conversation excerpts:\n\n{payload}\n\n"
                   f"Question: {s['question']}\nAnswer:")
        pred = reader_chat(content)
        rec = {"qid": s["question_id"], "cond": "oracle_wrapped",
               "qtype": s["question_type"], "pred": pred[:400],
               "gold": s["answer"], "dropped": 0}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, data))
    fout.close()
    n = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"evaluated={n} ({time.time()-t0:.0f}s)", flush=True)
    print("ORACLE_WRAPPED_DONE", flush=True)


if __name__ == "__main__":
    main()
