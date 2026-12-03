"""学生 curator 终评：LoRA 学生生成 payload（model=student）→ 冻结读取端答题（model=reader）。
输入 test_qids.json + retrieval.jsonl；产出 runs/student_eval.jsonl（含 payload 与 pred）。
一个 vLLM 服务器双角色（--enable-lora --lora-modules student=adapter）。
用法: python gen_student_eval.py
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor

import requests

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curator_io import build_input

READER_URL = "http://127.0.0.1:8000/v1/chat/completions"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"
RETRIEVAL = "/root/autodl-tmp/memory-curator/runs/retrieval.jsonl"
TEST_QIDS = "/root/autodl-tmp/memory-curator/runs/student_lora/test_qids.json"


def chat(model, messages, max_tokens, timeout=600):
    for _ in range(3):
        try:
            r = requests.post(READER_URL, timeout=timeout, json={
                "model": model, "messages": messages,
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
    ap.add_argument("--out", default="runs/student_eval.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data", default=DATA_S)
    ap.add_argument("--retrieval", default=RETRIEVAL)
    ap.add_argument("--test-qids", default=TEST_QIDS)
    ap.add_argument("--model", default="student")
    ap.add_argument("--cond", default="student")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    data = json.load(open(args.data))
    qmap = {s["question_id"]: s for s in data}
    retr = {r["qid"]: r for r in (json.loads(l) for l in open(args.retrieval))}
    test_qids = json.load(open(args.test_qids))

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    print(f"test={len(test_qids)} done={len(done)}", flush=True)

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
        prompt = build_input(s, cand)
        payload = chat(args.model, [{"role": "user", "content": prompt}],
                       max_tokens=4096)
        content = (f"Relevant conversation excerpts:\n\n{payload}\n\n"
                   f"Question: {s['question']}\nAnswer:")
        pred = chat("reader", [{"role": "user", "content": content}],
                    max_tokens=128)
        rec = {"qid": qid, "cond": args.cond, "qtype": s["question_type"],
               "payload": payload[:8000], "payload_chars": len(payload),
               "pred": pred[:400], "gold": s["answer"], "dropped": 0}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, test_qids))
    fout.close()
    n = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"evaluated={n} ({time.time()-t0:.0f}s)", flush=True)
    print("STUDENT_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
