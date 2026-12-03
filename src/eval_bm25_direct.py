"""关键对照：BM25 top-8 候选会话直接喂读取端（无策展）——curator 的公平基线。
同款候选、同款 wrapper，只差中间的策展步骤。
用法: python eval_bm25_direct.py
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor

import requests

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curator_io import build_candidates_text

READER_URL = "http://127.0.0.1:8000/v1/chat/completions"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"
RETRIEVAL = "/root/autodl-tmp/memory-curator/runs/retrieval.jsonl"


def reader_chat(content, max_tokens=128, timeout=600):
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
            time.sleep(3)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bm25_direct_eval.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data", default=DATA_S)
    ap.add_argument("--retrieval", default=RETRIEVAL)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    data = json.load(open(args.data))
    qmap = {s["question_id"]: s for s in data}
    retr = {r["qid"]: r for r in (json.loads(l) for l in open(args.retrieval))}

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    print(f"questions={len(qmap)} done={len(done)}", flush=True)

    import threading
    lock = threading.Lock()
    fout = open(args.out, "a", encoding="utf-8")

    def work(qid):
        if qid in done:
            return
        s = qmap.get(qid)
        rr = retr.get(qid)
        if s is None or rr is None:
            return
        cand = sorted(rr["topk_idx"])
        text = build_candidates_text(s, cand)
        content = (f"Relevant conversation excerpts:\n\n{text}\n\n"
                   f"Question: {s['question']}\nAnswer:")
        pred = reader_chat(content)
        rec = {"qid": qid, "cond": "bm25_direct", "qtype": s["question_type"],
               "pred": pred[:400], "gold": str(s["answer"]), "dropped": 0}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, list(qmap.keys())))
    fout.close()
    n = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"evaluated={n} ({time.time()-t0:.0f}s)", flush=True)
    print("BM25_DIRECT_DONE", flush=True)


if __name__ == "__main__":
    main()
