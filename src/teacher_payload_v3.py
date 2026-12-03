"""教师 v3：从 BM25 top-K 候选策展（与学生 SPT 输入分布对齐，部署真实架构）。
输入 retrieval.jsonl（memt 上跑 BM25 产出，中继到本地）。
用法: python teacher_payload_v3.py --n 500 --out runs/teacher_payloads_v3.jsonl
"""
import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_S = os.path.join(BASE_DIR, "..", "data", "longmemeval_s.json")
RETRIEVAL = os.path.join(BASE_DIR, "..", "runs", "retrieval.jsonl")
SECRETS = os.path.join(BASE_DIR, "..", ".env")

import sys
sys.path.insert(0, BASE_DIR)
from curator_io import build_input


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--data", default=DATA_S)
    ap.add_argument("--retrieval", default=RETRIEVAL)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "..", "runs", "teacher_payloads_v3.jsonl"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gold-only", action="store_true",
                    help="候选=仅gold会话（与oracleW信息源对齐，裁决机制混淆）")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    sec = load_secrets()
    data = json.load(open(args.data))[:args.n]
    qmap = {s["question_id"]: s for s in data}
    retr = {r["qid"]: r for r in (json.loads(l) for l in open(args.retrieval, encoding="utf-8"))}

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

    def work(r):
        qid = r["qid"]
        if qid in done:
            return
        s = qmap.get(qid)
        rr = retr.get(qid)
        if s is None or rr is None:
            return
        if args.gold_only:
            gold = set(s["answer_session_ids"])
            cand = [i for i, sid in enumerate(s["haystack_session_ids"])
                    if sid in gold]
        else:
            cand = sorted(rr["topk_idx"])          # 时间顺序
        prompt = build_input(s, cand)
        payload = ""
        for _ in range(3):
            try:
                resp = requests.post(sec["TP_BASE"].rstrip("/") + "/chat/completions",
                                     timeout=600,
                                     headers={"Authorization": f"Bearer {sec['TP_KEY']}"},
                                     json={"model": "deepseek-v4.1-flash-1017",
                                           "messages": [{"role": "user", "content": prompt}],
                                           "temperature": 0.0, "max_tokens": 4096,
                                           "enable_thinking": False})
                resp.raise_for_status()
                payload = resp.json()["choices"][0]["message"]["content"].strip()
                if payload:
                    break
            except Exception:
                time.sleep(5)
        rec = {"qid": qid, "qtype": s["question_type"],
               "payload": payload[:20000], "gold": s["answer"],
               "payload_chars": len(payload), "hits": rr["hits"], "need": rr["need"]}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        n = 0
        for _ in ex.map(work, list(retr.values())):
            n += 1
            if n % 50 == 0:
                print(f"{n} ({time.time()-t0:.0f}s)", flush=True)
    fout.close()
    recs = [json.loads(l) for l in open(args.out, encoding="utf-8")]
    lens = [r["payload_chars"] for r in recs if r["payload"]]
    empty = sum(1 for r in recs if not r["payload"])
    if lens:
        print(f"payloads={len(recs)} empty={empty} chars med={sorted(lens)[len(lens)//2]}")
    print("TEACHER_V3_DONE", flush=True)


if __name__ == "__main__":
    main()
