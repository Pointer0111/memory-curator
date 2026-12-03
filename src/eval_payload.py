"""蒸馏臂 Phase-1 评测：教师 payload 喂冻结 4B 读取端（memt，vLLM）→ preds。
输入 runs/teacher_payloads.jsonl（从本地 scp 上来）。
读取端 prompt：固定 wrapper（摘录+问题）。
用法: python eval_payload.py --preds runs/teacher_payloads.jsonl --out runs/teacher_eval.jsonl
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor

import requests

READER_URL = "http://127.0.0.1:8000/v1/chat/completions"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"


def reader_chat(messages, max_tokens=128, timeout=300):
    for _ in range(3):
        try:
            r = requests.post(READER_URL, timeout=timeout, json={
                "model": "reader", "messages": messages,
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
    ap.add_argument("--preds", default="runs/teacher_payloads.jsonl")
    ap.add_argument("--out", default="runs/teacher_eval.jsonl")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--data", default=DATA_S)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    data = json.load(open(args.data))
    qmap = {s["question_id"]: s for s in data}
    recs = [json.loads(l) for l in open(args.preds, encoding="utf-8")]

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    print(f"payloads={len(recs)} done={len(done)}", flush=True)

    import threading
    lock = threading.Lock()
    fout = open(args.out, "a", encoding="utf-8")

    def work(rec):
        if rec["qid"] in done:
            return
        s = qmap.get(rec["qid"])
        if s is None or not rec["payload"]:
            return
        content = (f"Relevant conversation excerpts:\n\n{rec['payload']}\n\n"
                   f"Question: {s['question']}\nAnswer:")
        pred = reader_chat([{"role": "user", "content": content}])
        out = {"qid": rec["qid"], "cond": "teacher", "qtype": rec["qtype"],
               "pred": pred[:400], "gold": rec["gold"],
               "payload_chars": rec["payload_chars"], "dropped": 0}
        with lock:
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, recs))
    fout.close()
    n = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"evaluated={n} ({time.time()-t0:.0f}s)", flush=True)
    print("PAYLOAD_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
